"""Radial basis functions based on Chebyshev polynomials.

Two magnetic basis modes are supported, selected at runtime via the
``mag_basis_type`` integer parameter (derived from ``MagMTPData.magnetic_basis.type``):

    0  BChebyshev / Chebyshev  — all mbs² pairs, no TRS filtering (original)
    2  BChebyshevEven           — same-parity-packed: even total-order pairs only
"""

import numba as nb
import numpy as np
import numpy.typing as npt

from motep.potentials.mtp.numba.chebyshev import chebyshev


@nb.njit(
    nb.types.Tuple(
        (
            nb.float64[:, :],
            nb.float64[:, :],
            nb.float64[:, :],
            nb.float64[:, :],
        ),
    )(
        nb.float64[:],
        nb.float64[:],
        nb.int32,
        nb.int32,
        nb.int32,
        nb.float64,
        nb.float64,
        nb.float64,
        nb.float64,
        nb.int32,
        nb.int32[:],
        nb.float64[:],
        nb.float64[:],
    ),
    cache=True,
)
def calc_radial_and_mag_basis(
    r_abs: npt.NDArray[np.float64],
    ms: npt.NDArray[np.float64],
    mag_basis_type: int,
    radial_basis_size: int,
    magnetic_basis_size: int,
    scaling: float,
    min_dist: float,
    max_dist: float,
    mi: float,
    itype: int,
    jtypes: npt.NDArray[np.int32],
    min_mag: npt.NDArray[np.float64],
    max_mag: npt.NDArray[np.float64],
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """Calculate combined radial+magnetic basis values and their derivatives.

    The active mode is selected by ``mag_basis_type``:
      0  BChebyshev / Chebyshev  — all mbs² pairs, no TRS filtering
      2  BChebyshevEven           — same-parity-packed (even total-order pairs)
    """
    rbs = radial_basis_size
    mbs = magnetic_basis_size
    nrb = rbs * mbs * mbs
    basis = np.zeros((nrb, r_abs.size))
    dbdrs = np.zeros((nrb, r_abs.size))
    dbdmis = np.zeros((nrb, r_abs.size))
    dbdmjs = np.zeros((nrb, r_abs.size))

    for j in range(r_abs.size):
        if r_abs[j] < max_dist:

            smooth_value = scaling * (max_dist - r_abs[j]) ** 2
            smooth_deriv = -2.0 * scaling * (max_dist - r_abs[j])
            br, dr = chebyshev(r_abs[j], rbs, min_dist, max_dist)

            if mag_basis_type == 0:
                # --- BChebyshev: all mbs² pairs, no TRS filtering ---
                bm1, dm1 = chebyshev(mi, mbs, min_mag[itype], max_mag[itype])
                bm2, dm2 = chebyshev(ms[j], mbs, min_mag[jtypes[j]], max_mag[jtypes[j]])
                for irb in range(rbs):
                    for i1 in range(mbs):
                        for i2 in range(mbs):
                            val = br[irb] * bm1[i1] * bm2[i2]
                            der = dr[irb] * bm1[i1] * bm2[i2]
                            ind = irb * mbs * mbs + i1 * mbs + i2
                            basis[ind, j] = val * smooth_value
                            dbdrs[ind, j] = der * smooth_value + val * smooth_deriv
                            dbdmis[ind, j] = br[irb] * dm1[i1] * bm2[i2] * smooth_value
                            dbdmjs[ind, j] = br[irb] * bm1[i1] * dm2[i2] * smooth_value

            elif mag_basis_type == 2:
                # --- BChebyshevEven: same-parity-packed ---
                # Extend Chebyshev to order 2*(mbs-1) and keep same-parity pairs.
                # Anti-diagonal enumeration (total order ascending, then i1 ascending)
                # yields exactly mbs² same-parity pairs filling all parameter slots.
                max_order = 2 * (mbs - 1)
                bm1, dm1 = chebyshev(mi, max_order + 1, min_mag[itype], max_mag[itype])
                bm2, dm2 = chebyshev(
                    ms[j], max_order + 1, min_mag[jtypes[j]], max_mag[jtypes[j]]
                )
                for irb in range(rbs):
                    slot = 0
                    for order in range(0, max_order + 1, 2):
                        for i1 in range(order + 1):
                            i2 = order - i1
                            val = br[irb] * bm1[i1] * bm2[i2]
                            der = dr[irb] * bm1[i1] * bm2[i2]
                            ind = irb * mbs * mbs + slot
                            basis[ind, j] = val * smooth_value
                            dbdrs[ind, j] = der * smooth_value + val * smooth_deriv
                            dbdmis[ind, j] = br[irb] * dm1[i1] * bm2[i2] * smooth_value
                            dbdmjs[ind, j] = br[irb] * bm1[i1] * dm2[i2] * smooth_value
                            slot += 1

    return basis, dbdrs, dbdmis, dbdmjs


@nb.njit(
    nb.types.Tuple((nb.float64[:], nb.float64[:]))(
        nb.float64,
        nb.int32,
        nb.float64,
        nb.float64,
    ),
    cache=True,
)
def calc_onsite_basis(
    mi: float,
    onsite_basis_size: int,
    min_mag: float,
    max_mag: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Even Chebyshev on-site basis for a single magnetic moment.

    Evaluates T_0, T_2, ..., T_{2*(obs-1)} at m_i and returns
    ``(phi[obs], dphi[obs])``.  With obs=1 this reduces to phi=[1],
    dphi=[0], recovering the legacy scalar energy offset exactly.
    """
    obs = onsite_basis_size
    phi = np.empty(obs)
    dphi = np.empty(obs)
    if obs == 1:
        phi[0] = 1.0
        dphi[0] = 0.0
        return phi, dphi
    max_order = 2 * (obs - 1)
    bm, dm = chebyshev(mi, max_order + 1, min_mag, max_mag)
    for k in range(obs):
        phi[k] = bm[2 * k]
        dphi[k] = dm[2 * k]
    return phi, dphi
