"""Rescale an MTP's radial and moment coefficients while preserving the energy."""

import operator
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import brute, minimize_scalar

from motep.optimizers.base import ParallelOptimizerBase

_EPS = 1e-12  #: Relative RMS norm cutoff for radial-function blocks
_U_BOUND = 20.0  #: Search range for ``u = ln t``, ``scaling *= t``
_U_GRID = 161  #: Grid points for brute sweep over ``u``


def fold_contractions(
    mtp_data: object,
    basic_values: np.ndarray,
    combine: Callable[[float, float], float],
) -> np.ndarray:
    """Fold per-basic-moment values up the contraction tree to scalar moments.

    Each basic moment seeds ``basic_values``; a contracted moment combines its
    two factors with ``combine`` (``operator.mul`` for multiplicative scale
    factors, ``operator.add`` for additive degrees). ``alpha_index_times`` is
    in dependency order, so a single forward pass suffices.

    Returns
    -------
    np.ndarray
        The folded value per scalar moment, indexed by
        ``alpha_moment_mapping`` (shape ``(alpha_scalar_moments,)``).

    """
    values = np.empty(mtp_data.alpha_moments_count)
    values[: len(mtp_data.alpha_index_basic)] = basic_values
    for i1, i2, _mult, i3 in mtp_data.alpha_index_times:
        values[i3] = combine(values[i1], values[i2])
    return values[mtp_data.alpha_moment_mapping]


class RescaleOptimizer(ParallelOptimizerBase):
    """Rescale an MTP's coefficients without changing the energy.

    Normalizes each radial-function block ``radial_coeffs[:, :, mu, ...]`` over
    all species pairs to unit RMS norm, absorbing the per-``mu`` factors into
    ``moment_coeffs`` so the energy, forces, stress, and magnetic-moment
    gradients are unchanged. When ``scaling`` is optimized (the default), it is
    additionally chosen to even out the ``moment_coeffs`` magnitudes — also
    energy-preserving — for better conditioning of subsequent optimizers.
    """

    @property
    def optimized_default(self) -> list[str]:
        return ["scaling", "moment_coeffs", "radial_coeffs"]

    @property
    def optimized_allowed(self) -> list[str]:
        return ["scaling", "moment_coeffs", "radial_coeffs"]

    @property
    def optimized_always(self) -> list[str]:
        return ["moment_coeffs", "radial_coeffs"]

    def _optimize(self, **kwargs: dict[str, Any]) -> npt.NDArray[np.float64]:
        mtp_data = self.loss.mtp_data
        scales = self._rescale_radial(mtp_data)
        self._absorb_into_moment_coeffs(mtp_data, scales)
        if "scaling" in self.optimized:
            self._condition_via_scaling(mtp_data)
        return mtp_data.parameters

    @staticmethod
    def _rescale_radial(mtp_data: object) -> np.ndarray:
        """Scale each ``mu`` block to unit RMS norm; return the ``s_mu`` factors."""
        rc = mtp_data.radial_coeffs
        spc, _, rfc = rc.shape[:3]
        flat = rc.reshape(spc, spc, rfc, -1)
        scales = np.ones(rfc)
        floor = _EPS * np.linalg.norm(flat) / spc
        for mu in range(rfc):
            block = flat[:, :, mu, :]
            # RMS over the spc**2 per-pair functions = ‖block‖_F / spc.
            rms = np.linalg.norm(block) / spc
            if rms > floor:
                block /= rms
                scales[mu] = rms
        mtp_data.radial_coeffs = flat.reshape(rc.shape)
        return scales

    @classmethod
    def _absorb_into_moment_coeffs(cls, mtp_data: object, scales: np.ndarray) -> None:
        """Compensate ``moment_coeffs`` so the energy is invariant.

        After ``c[:, :, mu, :] /= s_mu`` each basic moment with index ``mu`` is
        scaled by ``1/s_mu``; a contracted scalar moment is scaled by the product
        of its leaves' factors. Dividing each ``moment_coeffs[k]`` by the matching
        product restores ``E = sum_k mc_k * B_k``.
        """
        mus = mtp_data.alpha_index_basic[:, 0]
        factor = fold_contractions(mtp_data, 1.0 / scales[mus], operator.mul)
        mtp_data.moment_coeffs /= factor

    @classmethod
    def _scalar_moment_degrees(cls, mtp_data: object) -> np.ndarray:
        """Degree ``d_k`` (number of basic-moment factors) of each scalar moment.

        ``scaling`` enters each basic moment linearly, so a scalar invariant of
        degree ``d_k`` scales as ``scaling**d_k``. Basic moments have degree 1;
        a contracted moment's degree is the sum of its factors' degrees.

        Returns
        -------
        np.ndarray
            Degree of each scalar moment, shape ``(alpha_scalar_moments,)``.

        """
        n_basic = len(mtp_data.alpha_index_basic)
        return fold_contractions(mtp_data, np.ones(n_basic), operator.add)

    @classmethod
    def _condition_via_scaling(cls, mtp_data: object) -> None:
        """Pick ``scaling`` to best-condition ``moment_coeffs`` (energy-invariant).

        Minimizes the spread proxy ``rms(|mc|)/median(|mc|)`` by:
            - a grid sweep over ``u = ln t``
            - followed by a bounded polish,
        when degrees vary and enough coefficients are non-zero.
        """
        degrees = cls._scalar_moment_degrees(mtp_data)
        mc = mtp_data.moment_coeffs
        nz = mc != 0.0  # noqa: RUF069
        min_coeffs = 2  # need at least two non-zero coeffs to define a spread
        if degrees.max() - degrees.min() <= 0.0 or nz.sum() < min_coeffs:
            return

        abs_mc = np.abs(mc[nz])
        deg = degrees[nz]

        def proxy(u: float) -> float:
            v = abs_mc * np.exp(-deg * u)  # |mc_k| / t**d_k with u = ln t
            median = np.median(v)
            if median <= 0.0:
                return np.inf
            return np.sqrt(np.mean(v * v)) / median

        u_coarse = brute(
            lambda z: proxy(float(np.asarray(z).ravel()[0])),
            ranges=[(-_U_BOUND, _U_BOUND)],
            Ns=_U_GRID,
            finish=None,
        )
        u_grid = float(np.atleast_1d(u_coarse)[0])
        cell = 2.0 * _U_BOUND / (_U_GRID - 1)
        refined = minimize_scalar(
            proxy,
            bounds=(max(-_U_BOUND, u_grid - cell), min(_U_BOUND, u_grid + cell)),
            method="bounded",
        )
        u = float(refined.x) if proxy(float(refined.x)) < proxy(u_grid) else u_grid
        t = float(np.exp(u))
        mtp_data.scaling *= t
        mtp_data.moment_coeffs = mc / t**degrees
