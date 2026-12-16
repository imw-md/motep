"""Module for `Randomizer` and `Perturber`."""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from scipy.optimize._optimize import OptimizeResult

from motep.optimizers.base import ParallelOptimizerBase
from motep.optimizers.scipy import Callback


class _RandomizerBase(ParallelOptimizerBase):
    """Reset parameters in a single move for multi-start / basin escape.

    One parameter move per optimized block, reporting the loss before and
    after.  Subclasses define how each block is redrawn in :meth:`_optimize`
    and feed that rule to :meth:`_run`.
    """

    @property
    def optimized_default(self) -> list[str]:
        return ["species_coeffs", "radial_coeffs", "moment_coeffs"]

    @property
    def optimized_allowed(self) -> list[str]:
        return ["species_coeffs", "radial_coeffs", "moment_coeffs"]

    def _run(
        self,
        draw: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
    ) -> npt.NDArray[np.float64]:
        """Apply ``draw`` to every optimized block and report loss before/after.

        Returns
        -------
        npt.NDArray[np.float64]
            The new parameter vector.

        """
        mtp_data = self.loss.mtp_data
        callback = self.callback = Callback(self.loss)

        params = mtp_data.parameters
        callback(OptimizeResult(x=params, fun=self.rank0_loss(params)))

        for key in self.optimized:
            current = np.asarray(getattr(mtp_data, key), dtype=float)
            setattr(mtp_data, key, draw(current))

        params = mtp_data.parameters
        callback(OptimizeResult(x=params, fun=self.rank0_loss(params)))
        return params


class Randomizer(_RandomizerBase):
    """Re-randomize each optimized block from ``uniform(lb, ub)``."""

    def _optimize(
        self,
        *,
        lb: float = -5.0,
        ub: float = 5.0,
        seed: int | None = None,
    ) -> npt.NDArray[np.float64]:
        rng = np.random.default_rng(seed)
        return self._run(lambda current: rng.uniform(lb, ub, size=current.shape))


class Perturber(_RandomizerBase):
    """Add Gaussian noise of size ``scale`` times each block's RMS magnitude."""

    def _optimize(
        self,
        *,
        scale: float = 0.1,
        seed: int | None = None,
    ) -> npt.NDArray[np.float64]:
        rng = np.random.default_rng(seed)

        def draw(current: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
            ref = float(np.sqrt(np.mean(current * current))) or 1.0
            return current + scale * ref * rng.standard_normal(current.shape)

        return self._run(draw)
