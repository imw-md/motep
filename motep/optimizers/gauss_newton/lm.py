"""Levenberg-Marquardt over Gauss-Newton systems.

:class:`LMLoop` runs on any stream of :class:`System`, full or reduced.
:class:`GaussNewtonLM` runs it on the penalized system of a
:class:`~.problem.SeparableProblem`.

References
----------
.. [1] Levenberg, Quart. Appl. Math. 2, 164 (1944).
.. [2] Marquardt, J. SIAM 11, 431 (1963).
.. [3] Nielsen, IMM-REP-1999-05, DTU (1999).

"""

import logging
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, fields
from typing import Any, NamedTuple, Self

import numpy as np
import numpy.typing as npt
from numpy.linalg import LinAlgError
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import OptimizeResult

from motep.optimizers.gauss_newton.problem import (
    DataSystem,
    Normalizer,
    SeparableProblem,
)

logger = logging.getLogger(__name__)

_EPS = 1e-12

#: LM-damping ceiling.
_LAM_MAX = 1e300

_Vec = npt.NDArray[np.float64]


class System(NamedTuple):
    """Gauss-Newton system in step space; ``expand`` maps a step to ``Δx``."""

    value: float
    grad: _Vec
    hess: npt.NDArray[np.float64]
    expand: Callable[[_Vec], _Vec]


#: Builds the :class:`System` at a parameter vector.
Build = Callable[[_Vec], System]

#: Returns the trial point to accept, possibly moved, and its objective value.
Score = Callable[[_Vec], tuple[_Vec, float]]


@dataclass
class LMOptions:
    """Options of the Levenberg-Marquardt loop."""

    maxiter: int = 100
    maxfun: int | None = None
    gtol: float = 1e-8
    xtol: float = 0.0
    tau: float = 1e-3
    ftol: float = 1e-3
    ftol_window: int = 100

    def __post_init__(self) -> None:
        """Coerce integer fields and default ``maxfun`` from ``maxiter``."""
        self.maxiter = int(self.maxiter)
        self.ftol_window = int(self.ftol_window)
        if self.maxfun is None:
            self.maxfun = 10 * self.maxiter

    @classmethod
    def from_kwargs(cls, kwargs: dict[str, Any]) -> Self:
        """Build from a dict, rejecting unknown keys.

        Raises
        ------
        TypeError
            If ``kwargs`` contains a key that is not an option field.

        """
        allowed = {f.name for f in fields(cls)}
        unknown = kwargs.keys() - allowed
        if unknown:
            msg = (
                f"unknown option(s) for {cls.__name__}: {sorted(unknown)}; "
                f"allowed: {sorted(allowed)}"
            )
            raise TypeError(msg)
        return cls(**kwargs)


class PhaseTimer:
    """Wall time and call count per phase of a run."""

    #: ``(phase, log label)`` pairs.
    PHASES = (
        ("system", "Gauss-Newton systems (jac)"),
        ("project", "linear refits (linear jac)"),
        ("reduce", "Schur eliminations"),
        ("loss", "loss evaluations (fwd)"),
        ("solve", "damped step solves"),
    )

    seconds: dict[str, float]
    counts: dict[str, int]

    def __init__(self) -> None:
        """Start with all phases at zero."""
        self.reset()

    def reset(self) -> None:
        """Set all phases to zero."""
        self.seconds = {phase: 0.0 for phase, _ in self.PHASES}
        self.counts = {phase: 0 for phase, _ in self.PHASES}

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """Time the block under ``name`` and count one call."""
        t = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[name] += time.perf_counter() - t
            self.counts[name] += 1

    def log(self, wall: float) -> None:
        """Log each phase that ran and its share of ``wall``."""
        denom = wall if wall > 0.0 else 1.0
        for phase, label in self.PHASES:
            secs, count = self.seconds[phase], self.counts[phase]
            if count:
                pct = 100.0 * secs / denom
                logger.info(
                    "    %-27s %5d  %9.3g s  (%4.1f%%)",
                    label,
                    count,
                    secs,
                    pct,
                )


class LMLoop:
    """Nielsen Levenberg-Marquardt descent over a stream of :class:`System`.

    ``score`` evaluates, and may move, each trial point; ``start`` does the same
    for the initial point. ``callback`` receives ``OptimizeResult(x, fun)`` at the
    start and after each accepted step. ``timer`` is reset on each :meth:`run`.
    """

    #: Accepted-iteration count of the last :meth:`run`.
    nit: int = 0

    #: Name shown in the run summary.
    name: str = "LM"

    def __init__(
        self,
        opts: LMOptions,
        score: Score,
        *,
        start: Callable[[_Vec], _Vec] | None = None,
        callback: Callable[[OptimizeResult], None] | None = None,
        timer: PhaseTimer | None = None,
    ) -> None:
        """Store the options and callbacks."""
        self.opts = opts
        self.timer = timer if timer is not None else PhaseTimer()
        self._score = score
        self._start = start if start is not None else lambda x: x
        self._callback = callback if callback is not None else lambda _: None

    def run(self, x: _Vec, build: Build) -> _Vec:
        """Descend from ``x`` over the systems from ``build``.

        Returns
        -------
        npt.NDArray[np.float64]
            The last accepted parameter vector.

        """
        self.timer.reset()
        t_wall = time.perf_counter()
        x = self._start(x)
        sys = build(x)
        lam = self.opts.tau
        nu = 2.0
        self._callback(OptimizeResult(x=x, fun=sys.value))
        losses = deque([sys.value], maxlen=self.opts.ftol_window + 1)

        nit = 0  # accepted iterations
        nfev = 1  # objective evaluations
        while nit < self.opts.maxiter and nfev < self.opts.maxfun:
            if sys.grad.size and np.max(np.abs(sys.grad)) < self.opts.gtol:
                logger.info("LM converged: |grad|_inf < gtol")
                break
            trial = self._trial(x, sys, lam)
            if trial is None:
                grown = self._grow_or_stop(lam, nu)
                if grown is None:
                    break
                lam, nu = grown
                continue
            x_new, rho, small_step = trial
            nfev += 1
            if rho > 0.0:
                x = x_new
                sys = build(x)
                lam *= max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)
                nu = 2.0
                nit += 1
                self._callback(OptimizeResult(x=x, fun=sys.value))
                losses.append(sys.value)
                if small_step:
                    logger.info("LM converged: step < xtol")
                    break
                if self._ftol_stop(losses):
                    break
            elif small_step:  # rejected tiny step: at the roundoff floor
                logger.info("LM converged: step < xtol (no further decrease)")
                break
            else:
                grown = self._grow_or_stop(lam, nu)
                if grown is None:
                    break
                lam, nu = grown
        else:
            self._log_exhausted(nit, nfev)

        self._log_summary(nit, nfev, time.perf_counter() - t_wall)
        return x

    def _grow_or_stop(self, lam: float, nu: float) -> tuple[float, float] | None:
        """Grow the damping, or log and stop once it saturates.

        Returns
        -------
        tuple[float, float] | None
            The grown ``(lam, nu)``, or ``None`` when saturated.

        """
        grown = self._grow_damping(lam, nu)
        if grown is None:
            logger.info("LM stopped: damping saturated (no progress)")
        return grown

    def _trial(
        self,
        x: _Vec,
        sys: System,
        lam: float,
    ) -> tuple[_Vec, float, bool] | None:
        """Solve and score the damped step at ``lam``; ``None`` if the solve fails."""
        with self.timer.phase("solve"):
            step = self._solve_step(sys.hess, sys.grad, lam)
        if step is None:
            return None
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            predicted = -(sys.grad @ step + 0.5 * step @ sys.hess @ step)
        x_new, loss_new = self._score(x + sys.expand(step))
        dx = x_new - x
        actual = sys.value - loss_new
        # The predicted reduction underflows for tiny steps; use the actual sign.
        if predicted > 0.0:
            rho = actual / predicted
        else:
            rho = np.inf if actual > 0.0 else -np.inf
        small_step = np.linalg.norm(dx) < self.opts.xtol * (np.linalg.norm(x) + _EPS)
        return x_new, rho, small_step

    @staticmethod
    def _solve_step(
        hess: npt.NDArray[np.float64],
        grad: _Vec,
        lam: float,
    ) -> _Vec | None:
        """Solve the damped step by Cholesky; ``None`` on repeated failure."""
        diag = np.diag(hess).copy()
        diag[diag < _EPS] = 1.0
        scale = lam
        for _ in range(30):
            damped = hess + np.diag(scale * diag)
            try:
                factor = cho_factor(damped, lower=True, check_finite=False)
            except LinAlgError:
                scale *= 10.0
                continue
            return cho_solve(factor, -grad, check_finite=False)
        return None

    @staticmethod
    def _grow_damping(lam: float, nu: float) -> tuple[float, float] | None:
        """Grow the LM damping; ``None`` if it would overflow."""
        if not lam < _LAM_MAX / nu:  # also catches non-finite lam/nu
            return None
        return lam * nu, nu * 2.0

    def _ftol_stop(self, losses: deque[float]) -> bool:
        """Whether the relative decrease over the window is below ``ftol``."""
        opts = self.opts
        if opts.ftol <= 0.0 or len(losses) <= opts.ftol_window:
            return False
        rel = (losses[0] - losses[-1]) / (abs(losses[-1]) + _EPS)
        if rel < opts.ftol:
            logger.info(
                "LM converged: ftol (rel. decrease %.2g < %g over %d steps)",
                rel,
                opts.ftol,
                opts.ftol_window,
            )
            return True
        return False

    def _log_exhausted(self, nit: int, nfev: int) -> None:
        """Log which iteration budget ended the run."""
        if nit >= self.opts.maxiter:
            logger.info("LM reached maxiter (%d accepted iterations)", nit)
        else:
            logger.info("LM reached maxfun (%d objective evaluations)", nfev)

    def _log_summary(self, nit: int, nfev: int, wall: float) -> None:
        """Store ``nit`` and log the run summary."""
        self.nit = nit
        logger.info(
            "%s: %d iterations, %d trial steps, %.3g s",
            self.name,
            nit,
            nfev - 1,
            wall,
        )
        self.timer.log(wall)


class GaussNewtonLM:
    """Levenberg-Marquardt on the full penalized Gauss-Newton system of a problem.

    Minimizes ``value(x) + Σ pw·x² + extra(x)``, where ``pw`` is the problem's
    ``ridge`` plus any ridge the solver adds.
    """

    #: Options dataclass of the solver.
    Options: type[LMOptions] = LMOptions

    #: Options of the current run.
    opts: LMOptions

    #: Diagonal ridge weights of the current run.
    _pw: _Vec

    #: Normalizer of ``N``, or ``None``.
    normalizer: Normalizer | None = None

    #: Accepted-iteration count of the last :meth:`run`.
    nit: int = 0

    def __init__(self, problem: SeparableProblem) -> None:
        """Wrap ``problem`` with default options."""
        self.problem = problem
        self.timer = PhaseTimer()
        self.setup(self.Options())

    def setup(self, opts: LMOptions, normalizer: Normalizer | None = None) -> None:
        """Set the options and normalizer and reset the ridge weights."""
        self.opts = opts
        self.normalizer = normalizer
        self._pw = np.array(self.problem.ridge, dtype=float)

    def run(
        self,
        x: _Vec,
        *,
        callback: Callable[[OptimizeResult], None] | None = None,
    ) -> _Vec:
        """Run the LM loop from ``x``.

        Returns
        -------
        npt.NDArray[np.float64]
            The last accepted parameter vector.

        """
        loop = LMLoop(
            self.opts,
            self._score,
            start=self._start,
            callback=callback,
            timer=self.timer,
        )
        loop.name = type(self).__name__
        x = loop.run(x, self.build)
        self.nit = loop.nit
        return x

    def build(self, x: _Vec) -> System:
        """Build the full-space system.

        With a normalizer, ``N`` steps are restricted to its tangent space.
        """
        value, grad, hess = self._penalized(x)
        if self.normalizer is None:
            return System(value, grad, hess, lambda step: step)
        n_lin = self.problem.n_lin
        proj = self.normalizer.tangent_projector(x)
        lift = np.zeros((x.size, n_lin + proj.shape[1]))
        lift[:n_lin, :n_lin] = np.eye(n_lin)
        lift[n_lin:, n_lin:] = proj
        return System(value, lift.T @ grad, lift.T @ hess @ lift, lambda s: lift @ s)

    def objective(self, x: _Vec) -> float:
        """Return the penalized objective at ``x``."""
        pen_value, _ = self.problem.extra_penalty(x)
        return self.problem.value(x) + float(self._pw @ (x * x)) + pen_value

    def _start(self, x: _Vec) -> _Vec:
        """Return the starting point, normalized."""
        return self._normalize(x)

    def _normalize(self, x: _Vec) -> _Vec:
        """Apply the normalizer, if any."""
        if self.normalizer is None:
            return x
        return self.normalizer.normalize(x)

    def _trial(self, x: _Vec) -> _Vec:
        """Return the point to score for the trial ``x``."""
        return self._normalize(x)

    def _score(self, x_new: _Vec) -> tuple[_Vec, float]:
        """Return the trial point and its objective."""
        x_new = self._trial(x_new)
        with self.timer.phase("loss"):
            return x_new, self.objective(x_new)

    def _system(
        self,
        x: _Vec,
        *,
        linear: bool = False,
        phase: str = "system",
    ) -> DataSystem:
        """Return the problem's data system, timed under ``phase``."""
        with self.timer.phase(phase):
            return self.problem.system(x, linear_only=linear)

    def _penalized(self, x: _Vec) -> tuple[float, _Vec, npt.NDArray[np.float64]]:
        """Return the penalized ``(value, grad, hess)`` at ``x``."""
        data = self._system(x)
        return self._apply_penalty(x, data.hess, data.grad, data.value)

    def _apply_penalty(
        self,
        x: _Vec,
        hess: npt.NDArray[np.float64],
        grad: _Vec,
        loss_value: float,
    ) -> tuple[float, _Vec, npt.NDArray[np.float64]]:
        """Add the ridge and extra penalties to a data system.

        The extra penalties add no curvature. ``grad`` and ``hess`` may cover only
        the leading block; the value always includes every penalty.
        """
        n = grad.size
        pen_value, pen_grad = self.problem.extra_penalty(x)
        value = loss_value + float(self._pw @ (x * x)) + pen_value
        grad = grad + 2.0 * self._pw[:n] * x[:n] + pen_grad[:n]
        hess = hess.copy()
        hess[np.diag_indices_from(hess)] += 2.0 * self._pw[:n]
        return value, grad, hess
