"""Regularization shared by the non-linear optimizers."""

import numpy as np

from motep.loss import LossFunctionBase


class RegularizedObjective:
    """Diagonal ridge and model penalties of a non-linear optimizer.

    Mixed into :class:`~motep.optimizers.base.ParallelOptimizerBase` subclasses;
    relies on their ``loss``.
    """

    loss: LossFunctionBase

    def _penalty_weights(self) -> np.ndarray:
        """Diagonal ridge weights aligned with ``mtp_data.parameters``; zeros."""
        return np.zeros(self.loss.mtp_data.number_of_parameters_optimized)

    def _radial_block_slice(self) -> tuple[int, int] | None:
        """``(start, stop)`` of the radial block, or ``None`` if not optimized."""
        sl = self.loss.mtp_data.parameter_slices().get("radial_coeffs")
        return None if sl is None else (sl.start, sl.stop)

    def _extra_penalty(self, parameters: np.ndarray) -> tuple[float, np.ndarray]:
        """Model penalties beyond the ridge, as ``(value, grad)``; none here."""
        return 0.0, np.zeros_like(parameters)
