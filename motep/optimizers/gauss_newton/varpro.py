"""Levenberg-Marquardt with the linear block eliminated.

The linear block ``L`` of a :class:`~.problem.SeparableProblem` is eliminated by
a Schur complement, and the LM loop damps only the nonlinear block ``N``.
:class:`VarPro` solves for the optimal ``L`` at each trial.
"""

import logging
from abc import abstractmethod
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from motep.optimizers.gauss_newton.lm import _EPS, GaussNewtonLM, LMOptions, System
from motep.optimizers.gauss_newton.problem import Normalizer

logger = logging.getLogger(__name__)


@dataclass
class ReducedLMOptions(LMOptions):
    """LM options plus the linear-elimination options."""

    #: Relative cutoff of the ``H_LL`` pseudo-inverse.
    rcond: float = 1e-14
    #: Ridge added to the diagonal of the reduced Hessian.
    radial_ridge: float = 0.0
    #: Ridge on the problem's ``ridge_columns``, relative to the largest
    #: eigenvalue of the Jacobi-scaled ``H_LL`` at the start; ``0`` disables.
    linear_ridge: float = 1e-12

    def __post_init__(self) -> None:
        """Check that a nonzero ``linear_ridge`` is above the ``rcond`` cutoff.

        Raises
        ------
        ValueError
            If ``0 < linear_ridge < 10·rcond``.

        """
        super().__post_init__()
        if 0.0 < self.linear_ridge < 10.0 * self.rcond:
            msg = (
                f"linear_ridge={self.linear_ridge:g} is below 10·rcond="
                f"{10.0 * self.rcond:g} and would be truncated; raise it, "
                "lower rcond, or set linear_ridge=0"
            )
            raise ValueError(msg)


class ReducedLM(GaussNewtonLM):
    """LM over ``N`` with ``L`` eliminated.

    Each step solves ``H_eff = H_NN - H_NL H_LL⁻¹ H_LN`` with
    ``g_eff = g_N - H_NL H_LL⁻¹ g_L``, and moves ``L`` by
    ``-H_LL⁻¹ (g_L + H_LN step)``. Subclasses set ``L`` at trial points in
    :meth:`_refit_linear`.
    """

    Options: type[LMOptions] = ReducedLMOptions
    opts: ReducedLMOptions

    _n_lin: int

    #: Orthonormal ``(n_lin, k)`` null-space basis of ``H_LL``, or ``None``.
    _null: npt.NDArray[np.float64] | None
    _null_known: bool

    #: Whether the ``linear_ridge`` weights are in ``_pw``.
    _ridge_set: bool

    def setup(
        self,
        opts: LMOptions,
        normalizer: Normalizer | None = None,
    ) -> None:
        """Set the options and normalizer and reset the run state."""
        super().setup(opts, normalizer)
        self._n_lin = self.problem.n_lin
        self._null, self._null_known = None, False
        self._ridge_set = False

    def _start(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Normalize ``x``, set the linear ridge, and refit ``L``."""
        x = self._normalize(x)
        if self._n_lin and self.opts.linear_ridge and not self._ridge_set:
            self._set_linear_ridge(x)
        return self._refit_linear(x)

    @abstractmethod
    def _refit_linear(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Return ``x`` with ``L`` set for scoring."""

    def build(self, x: npt.NDArray[np.float64]) -> System:
        """Build the reduced system in ``N``.

        With a normalizer, steps are restricted to its tangent space.
        """
        value, grad, hess = self._penalized_system(x)
        n_lin = self._n_lin
        with self.timer.phase("reduce"):
            h_eff, g_eff, mat_h_ln, vec_g_l = self._reduce(hess, grad)
            proj = None
            if self.normalizer is not None:
                proj = self.normalizer.tangent_projector(x)
                g_eff = proj.T @ g_eff
                h_eff = proj.T @ h_eff @ proj

        def expand(step: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
            if proj is not None:
                step = proj @ step
            dx = np.zeros_like(x)
            dx[n_lin:] = step
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                dx[:n_lin] = self._min_norm(x[:n_lin], -(vec_g_l + mat_h_ln @ step))
            return dx

        return System(value, g_eff, h_eff, expand)

    def _reduce(
        self,
        hess: npt.NDArray[np.float64],
        grad: npt.NDArray[np.float64],
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ]:
        """Return ``(h_eff, g_eff, H_LL⁺ H_LN, H_LL⁺ g_L)``."""
        lin, non = slice(0, self._n_lin), slice(self._n_lin, hess.shape[0])
        h_nl = hess[non, lin]
        rhs = np.column_stack((hess[lin, non], grad[lin]))
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            mat_w = self._solve_linear(hess[lin, lin], rhs)
            mat_h_ln, vec_g_l = mat_w[:, :-1], mat_w[:, -1]
            h_eff = hess[non, non] - h_nl @ mat_h_ln
            g_eff = grad[non] - h_nl @ vec_g_l
        if self.opts.radial_ridge:
            h_eff[np.diag_indices_from(h_eff)] += self.opts.radial_ridge
        return h_eff, g_eff, mat_h_ln, vec_g_l

    def _solve_linear(
        self,
        h_ll: npt.NDArray[np.float64],
        rhs: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Apply ``H_LL⁺``, truncated at ``rcond`` after Jacobi scaling, to ``rhs``."""
        if h_ll.size == 0:
            return rhs
        d = np.sqrt(np.clip(np.diag(h_ll), _EPS, None))
        scaled = h_ll / np.outer(d, d)
        pinv = np.linalg.pinv(scaled, self.opts.rcond, hermitian=True)
        return ((pinv @ (rhs.T / d).T).T / d).T

    def _trial(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Normalize ``x`` and refit ``L``."""
        return self._refit_linear(self._normalize(x))

    def _set_linear_ridge(self, x: npt.NDArray[np.float64]) -> None:
        """Add the ``linear_ridge`` weights on ``ridge_columns`` to ``_pw``.

        With ``D = diag(H_LL)`` at ``x``, the weights ``linear_ridge·λ_max·D/2``
        add ``linear_ridge·λ_max·I`` to ``D^-½ H_LL D^-½``, where ``λ_max`` is its
        largest eigenvalue. They stay fixed for the run.
        """
        if self.normalizer is None and x.size > self._n_lin:
            logger.warning(
                "linear_ridge without a normalizer: N can rescale to shrink "
                "the ridged coefficients at no cost to the data",
            )
        cols = self.problem.ridge_columns()
        h_ll = self._system(x, linear=True, phase="project").hess
        diag = np.diag(h_ll)
        d = np.sqrt(np.clip(diag, _EPS, None))
        lam_max = float(np.linalg.eigvalsh(h_ll / np.outer(d, d))[-1])
        strength = self.opts.linear_ridge * lam_max
        self._pw[cols] += 0.5 * strength * diag[cols]
        self._ridge_set = True
        logger.info(
            "linear ridge: %.3g x lambda_max %.4g of the Jacobi-scaled H_LL",
            self.opts.linear_ridge,
            lam_max,
        )

    def _penalized_system(
        self,
        x: npt.NDArray[np.float64],
        *,
        linear: bool = False,
        phase: str = "system",
    ) -> tuple[float, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Return the penalized ``(value, grad, hess)`` at ``x``.

        ``linear`` restricts ``grad`` and ``hess`` to ``L``. The first call of a
        run also finds the ``H_LL`` null space.
        """
        data = self._system(x, linear=linear, phase=phase)
        value, grad, hess = self._apply_penalty(x, data.hess, data.grad, data.value)
        if not self._null_known:
            self._null, self._null_known = self._offset_null_basis(hess), True
        return value, grad, hess

    def _min_norm(
        self,
        x_l: npt.NDArray[np.float64],
        d_l: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Remove the null-space component of ``x_l + d_l`` from ``d_l``."""
        if self._null is None:
            return d_l
        return d_l - self._null @ (self._null.T @ (x_l + d_l))

    def _offset_null_basis(
        self,
        hess: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64] | None:
        """Return the null space of the ``offset_columns`` block of ``H_LL``.

        Eigenvalues of the Jacobi-scaled block below ``rcond`` times the largest
        count as zero. Returns ``None`` if there are none.
        """
        idx = self.problem.offset_columns()
        if idx.size == 0:
            return None
        block = hess[np.ix_(idx, idx)]
        d = np.sqrt(np.clip(np.diag(block), _EPS, None))
        w, v = np.linalg.eigh(block / np.outer(d, d))
        dead = w <= self.opts.rcond * max(float(w[-1]), 0.0)
        if not np.any(dead):
            return None
        basis, _ = np.linalg.qr(v[:, dead] / d[:, None])
        null = np.zeros((self._n_lin, basis.shape[1]))
        null[idx] = basis
        return null


class VarPro(ReducedLM):
    """Variable projection: each trial uses the optimal ``L`` for its ``N``.

    References
    ----------
    .. [1] Golub & Pereyra, SIAM J. Numer. Anal. 10, 413 (1973).

    """

    def _refit_linear(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Set ``L`` to its optimum for the ``N`` of ``x``.

        One Newton step on the data misfit plus ridge, which is quadratic in
        ``L``. The extra penalties are left out.
        """
        n_lin = self._n_lin
        if n_lin == 0:
            return x
        _, grad, h_ll = self._penalized_system(x, linear=True, phase="project")
        g_l = grad - self.problem.extra_penalty(x)[1][:n_lin]
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            d_l = self._min_norm(
                x[:n_lin],
                -self._solve_linear(h_ll, g_l),
            )
        x_new = x.copy()
        x_new[:n_lin] += d_l
        return x_new
