"""Optimizers that fit MTPs with the Gauss-Newton solvers.

Each optimizer runs its solver on rank 0, over a
:class:`~.motep_problem.MotepProblem` of itself.
"""

import logging
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from motep.loss import LossFunctionBase
from motep.optimizers.base import ParallelOptimizerBase
from motep.optimizers.gauss_newton.lm import GaussNewtonLM, LMOptions
from motep.optimizers.gauss_newton.motep_problem import MotepProblem
from motep.optimizers.gauss_newton.varpro import (
    ReducedLMOptions,
    VarPro,
)
from motep.optimizers.radial_normalization import RadialDataNormalizer
from motep.optimizers.regularization import RegularizedObjective
from motep.optimizers.scipy import Callback

logger = logging.getLogger(__name__)


@dataclass
class MotepLMOptions(LMOptions):
    """:class:`LMOptions` plus ``radial_data_normalization``."""

    #: Hold all radial functions at one common RMS over the training pairs.
    radial_data_normalization: bool = True


@dataclass
class MotepReducedLMOptions(ReducedLMOptions, MotepLMOptions):
    """:class:`ReducedLMOptions` plus ``radial_data_normalization``."""


class LMOptimizer(RegularizedObjective, ParallelOptimizerBase):
    """Levenberg-Marquardt optimizer."""

    #: Solver class and its options dataclass.
    _Solver: type[GaussNewtonLM] = GaussNewtonLM
    _Options: type[MotepLMOptions] = MotepLMOptions

    #: The solver, over a :class:`MotepProblem` of this optimizer.
    solver: GaussNewtonLM

    def __init__(self, loss: LossFunctionBase, **kwargs: object) -> None:
        """Create the optimizer and its solver."""
        super().__init__(loss, **kwargs)
        self.solver = self._Solver(MotepProblem(self))

    @property
    def optimized_default(self) -> list[str]:
        return ["species_coeffs", "moment_coeffs", "radial_coeffs"]

    @property
    def optimized_allowed(self) -> list[str]:
        return ["species_coeffs", "moment_coeffs", "radial_coeffs"]

    def _optimize(self, **kwargs: object) -> npt.NDArray[np.float64]:
        """Set up the solver from ``kwargs`` and run it."""
        self._setup(kwargs)
        x = np.array(self.loss.mtp_data.parameters, dtype=float)
        self.callback = Callback(self.loss)
        return self.solver.run(x, callback=self.callback)

    def _setup(self, kwargs: dict[str, object]) -> None:
        """Parse the options and set up the solver and normalizer."""
        opts = self._Options.from_kwargs(kwargs)
        normalizer = self._make_normalizer() if opts.radial_data_normalization else None
        self.solver.setup(opts, normalizer)

    def _make_normalizer(self) -> RadialDataNormalizer | None:
        """Return the radial normalizer, or ``None`` if its blocks are fixed."""
        if not {"moment_coeffs", "radial_coeffs"} <= set(self.optimized):
            logger.info(
                "radial_data_normalization off: needs moment_coeffs and "
                "radial_coeffs optimized",
            )
            return None
        return RadialDataNormalizer(
            self.loss.images,
            self.loss.mtp_data,
            self._radial_block_slice(),
        )


class VarProOptimizer(LMOptimizer):
    """Optimizer using :class:`VarPro`."""

    _Solver = VarPro
    _Options = MotepReducedLMOptions
