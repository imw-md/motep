"""Normalization of the radial functions on the training data.

Scaling radial function ``μ`` by ``a_μ`` and dividing each ``moment_coeffs[k]``
by the product of its basic moments' factors leaves the energy unchanged.
:class:`RadialDataNormalizer` removes that freedom by holding every radial
function at one common RMS over the training neighbor pairs.
"""

from operator import mul

import numpy as np
import numpy.typing as npt
from ase import Atoms
from ase.neighborlist import neighbor_list
from numpy.polynomial.chebyshev import chebvander

from motep.optimizers.rescale import fold_contractions
from motep.potentials.mmtp.base import _ensure_collinear_magmoms
from motep.potentials.mmtp.data import MAG_BASIS_TYPE_MAP, MagMTPData
from motep.potentials.mtp.data import MTPData, get_types

_EPS = 1e-12


def _chebyshev(
    x: np.ndarray,
    size: int,
    lo: float | np.ndarray,
    hi: float | np.ndarray,
) -> np.ndarray:
    """``T_0 .. T_{size-1}`` on ``[lo, hi]``, shape ``(x.size, size)``."""
    return chebvander((2.0 * x - (lo + hi)) / (hi - lo), size - 1)


def _magnetic_factors(
    m_i: np.ndarray,
    m_j: np.ndarray,
    t_i: np.ndarray,
    t_j: np.ndarray,
    mtp_data: MagMTPData,
) -> np.ndarray:
    """Magnetic factors ``(pairs, mbs²)`` in the ``radial_coeffs`` slot order."""
    mb = mtp_data.magnetic_basis
    hi = np.broadcast_to(np.asarray(mb.max, dtype=float), (mtp_data.species_count,))
    mbs = int(mb.size)
    packed = MAG_BASIS_TYPE_MAP[mb.type] == MAG_BASIS_TYPE_MAP["ChebyshevEven"]
    n_terms = 2 * mbs - 1 if packed else mbs
    b_i = _chebyshev(m_i, n_terms, -hi[t_i], hi[t_i])
    b_j = _chebyshev(m_j, n_terms, -hi[t_j], hi[t_j])
    if not packed:
        return np.einsum("na,nb->nab", b_i, b_j).reshape(m_i.size, -1)
    pairs = [(i1, o - i1) for o in range(0, n_terms, 2) for i1 in range(o + 1)]
    return np.stack([b_i[:, i1] * b_j[:, i2] for i1, i2 in pairs], axis=1)


def pair_basis(
    atoms: Atoms,
    mtp_data: MTPData,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Radial basis at every neighbor pair of ``atoms`` within the cutoff.

    Rows are the ``radial_coeffs`` basis ``φ`` (Chebyshev times smoothing, times
    the magnetic factors for :class:`MagMTPData`). Time-reversal-averaged
    magnetic types get each pair twice, at ``+m`` and ``-m``, as the engine
    evaluates it.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(phi, center_types, neighbor_types)``, ``phi`` of shape ``(pairs, nrb)``.

    """
    rb = mtp_data.radial_basis
    r_max = float(rb.max)
    i, j, r = neighbor_list("ijd", atoms, r_max)
    types = get_types(atoms, mtp_data.effective_species())
    t_i, t_j = types[i], types[j]
    smooth = mtp_data.scaling * (r_max - r) ** 2
    phi = _chebyshev(r, int(rb.size), float(rb.min), r_max) * smooth[:, None]
    if not isinstance(mtp_data, MagMTPData):
        return phi, t_i, t_j
    mags = _ensure_collinear_magmoms(atoms)
    signs = [1.0, -1.0] if mtp_data.time_reversal_average else [1.0]
    blocks = [
        np.einsum(
            "nr,nm->nrm",
            phi,
            _magnetic_factors(s * mags[i], s * mags[j], t_i, t_j, mtp_data),
        ).reshape(r.size, -1)
        for s in signs
    ]
    n_rep = len(signs)
    return np.concatenate(blocks), np.tile(t_i, n_rep), np.tile(t_j, n_rep)


def radial_basis_gram(
    images: list[Atoms],
    mtp_data: MTPData,
) -> tuple[np.ndarray, int]:
    """Per-species-pair Gram ``Σ φφᵀ`` of the radial basis over the pairs in ``images``.

    ``c_abμᵀ G_ab c_abμ`` summed over species pairs and divided by the pair
    count is the mean square of the radial function ``μ`` over those pairs.

    Returns
    -------
    tuple[np.ndarray, int]
        ``(gram, n_pairs)``, ``gram`` of shape ``(spc, spc, nrb, nrb)``.

    """
    spc = mtp_data.species_count
    nrb = int(np.prod(mtp_data.radial_coeffs.shape[3:]))
    gram = np.zeros((spc, spc, nrb, nrb))
    n_pairs = 0
    for atoms in images:
        phi, ti, tj = pair_basis(atoms, mtp_data)
        n_pairs += phi.shape[0]
        for a in range(spc):
            for b in range(spc):
                rows = phi[(ti == a) & (tj == b)]
                gram[a, b] += rows.T @ rows
    return gram, n_pairs


class RadialDataNormalizer:
    """Holds every radial function at one common RMS over the training pairs.

    The target RMS is the start's quadratic mean, so the coefficients (and
    absolute tolerances such as ``gtol``) keep their scale.
    """

    def __init__(
        self,
        images: list[Atoms],
        mtp_data: MTPData,
        radial_slice: tuple[int, int],
    ) -> None:
        """Build the Gram of the radial basis over the neighbor pairs in ``images``."""
        self.mtp_data = mtp_data
        self.start, self.stop = radial_slice
        self.gram, self.n_pairs = radial_basis_gram(images, mtp_data)
        #: Common RMS, set by the first :meth:`normalize`.
        self.target_rms: float | None = None

    def _radial(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        md = self.mtp_data
        spc = md.species_count
        return x[self.start : self.stop].reshape(spc, spc, md.radial_funcs_count, -1)

    def rms(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Per-function RMS over the training pairs, pooled over species pairs."""
        arr = self._radial(x)
        with np.errstate(over="ignore", invalid="ignore"):
            sq = np.einsum("abmk,abkl,abml->m", arr, self.gram, arr)
        return np.sqrt(np.maximum(sq, 0.0) / max(self.n_pairs, 1))

    def normalize(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Copy of ``x`` with every radial function rescaled to :attr:`target_rms`.

        ``moment_coeffs`` (leading ``x``) absorb the inverse product of their
        basic moments' factors, so the energy is unchanged. A function that
        vanishes (or is not finite) on the training pairs is left as is.
        """
        md = self.mtp_data
        rms = self.rms(x)
        live = np.isfinite(rms) & (rms > _EPS)
        if self.target_rms is None:
            self.target_rms = (
                float(np.sqrt(np.mean(rms[live] ** 2))) if live.any() else 1.0
            )
        scales = np.where(live, rms / self.target_rms, 1.0)
        factor = fold_contractions(md, 1.0 / scales[md.alpha_index_basic[:, 0]], mul)
        x = x.copy()
        x[self.start : self.stop] = (self._radial(x) / scales[:, None]).ravel()
        x[: md.alpha_scalar_moments] /= factor
        return x

    def tangent_projector(
        self,
        x: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Projector ``I - V Wᵀ`` of radial steps that keep every RMS fixed.

        Column ``μ`` of ``V`` is the scaling direction of radial function ``μ``,
        which :meth:`normalize` undoes; ``W`` holds the normals ``G c_μ``, scaled so
        that ``Wᵀ V = I``. A projected step keeps every RMS fixed to first order.
        """
        arr = self._radial(x)
        rfc = arr.shape[2]
        normal = np.einsum("abkl,abml->abmk", self.gram, arr)
        sq = np.einsum("abmk,abmk->m", arr, normal)
        live = np.isfinite(sq) & (sq > _EPS)
        mask = np.zeros((rfc, *arr.shape))
        for mu in np.flatnonzero(live):
            mask[mu, :, :, mu, :] = 1.0
        v = (mask * arr).reshape(rfc, -1).T
        w = (mask * normal).reshape(rfc, -1).T / np.where(live, sq, 1.0)
        return np.eye(self.stop - self.start) - v @ w.T
