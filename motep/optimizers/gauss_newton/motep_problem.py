"""MTP fitting as a :class:`~.problem.SeparableProblem`."""

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from motep.optimizers.gauss_newton.problem import DataSystem, SeparableProblem

if TYPE_CHECKING:
    from motep.optimizers.base import ParallelOptimizerBase


class MotepProblem(SeparableProblem):
    """MTP fit with ``L`` = ``moment_coeffs`` and ``species_coeffs``.

    Evaluates through ``host``, an optimizer that also mixes in
    :class:`~motep.optimizers.regularization.RegularizedObjective`.
    """

    def __init__(self, host: "ParallelOptimizerBase") -> None:
        """Wrap ``host``."""
        self._host = host

    @property
    def n_lin(self) -> int:
        """Size of ``L``."""
        return self._host.loss.linear_block_size()

    @property
    def ridge(self) -> npt.NDArray[np.float64]:
        """Onsite ridge weights, zero outside ``species_coeffs``."""
        return self._host._penalty_weights()  # noqa: SLF001

    def value(self, x: npt.NDArray[np.float64]) -> float:
        """Return the loss at ``x``."""
        return self._host.rank0_loss(x)

    def system(
        self,
        x: npt.NDArray[np.float64],
        *,
        linear_only: bool = False,
    ) -> DataSystem:
        """Return the normal equations of the loss at ``x``."""
        hess, grad, value = self._host.rank0_system(x, linear=linear_only)
        return DataSystem(value, grad, hess)

    def extra_penalty(
        self,
        x: npt.NDArray[np.float64],
    ) -> tuple[float, npt.NDArray[np.float64]]:
        """Return the model penalties of the host optimizer."""
        return self._host._extra_penalty(x)  # noqa: SLF001

    def offset_columns(self) -> npt.NDArray[np.intp]:
        """Return the order-0 ``species_coeffs`` columns (energy offsets)."""
        md = self._host.loss.mtp_data
        sl = md.parameter_slices().get("species_coeffs")
        if sl is None:
            return np.empty(0, dtype=np.intp)
        sc = md.species_coeffs
        obs = sc.shape[1] if sc.ndim > 1 else 1
        return sl.start + obs * np.arange(sc.shape[0])

    def ridge_columns(self) -> npt.NDArray[np.intp]:
        """Return the ``moment_coeffs`` columns."""
        sl = self._host.loss.mtp_data.parameter_slices().get("moment_coeffs")
        if sl is None:
            return np.empty(0, dtype=np.intp)
        return np.arange(sl.start, sl.stop)
