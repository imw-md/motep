"""MTP written using numba."""

import types

import numba as nb
import numpy as np
import numpy.typing as npt
from ase import Atoms

from motep.potentials.mmtp.base import MagEngineBase
from motep.potentials.mtp.data import get_types
from motep.potentials.mtp.numba.chebyshev import sum_radial_terms
from motep.potentials.mtp.numba.engine import (
    _calc_forces_from_gradient,
    _calc_r_unit,
    _nb_linalg_norm,
)
from motep.potentials.mtp.numba.moment import (
    calc_moments_train,
    store_radial_basis,
    update_mbd_dbdeps,
    update_mbd_dbdris,
    update_mbd_dgdcs,
    update_mbd_dsdcs,
    update_mbd_dvdcs,
    update_mbd_vatoms,
)

from .chebyshev import calc_onsite_basis, calc_radial_and_mag_basis
from .moment import (
    calc_mag_moments_run,
    calc_mag_moments_train,
    store_mag_radial_basis,
    update_mbd_dbdmis,
    update_mbd_dgmdcs,
)


class NumbaMagMTPEngine(MagEngineBase):
    """MTP Engine based on Numba."""

    def _calculate_raw(
        self,
        atoms: Atoms,
        magmoms: np.ndarray,
        *,
        jac: bool,
        mgrad: bool,
        radial: bool = True,  # noqa: ARG002
    ) -> tuple:
        """Single-pass E/F/stress/mgrad; possible +/-m symmetrization in base class."""
        if not jac:
            return self._calc_mag_run(atoms, magmoms)
        if mgrad:
            return self._calc_mag_train_mgrad(atoms, magmoms)
        return self._calc_mag_train(atoms, magmoms)

    def _prepare_inputs(
        self, atoms: Atoms, *, jac: bool, mgrad: bool
    ) -> types.SimpleNamespace:
        """Build the per-call inputs shared by the three magnetic modes.

        Cleans the basis-data buffers and collects the neighbour data, the
        per-species magnetic/on-site bounds, the integer basis selector, and
        the reshaped radial coefficients used by every ``_calc_mag_*`` kernel.
        """
        mtp_data = self.mtp_data
        sc = mtp_data.species_count

        self.mbd.clean(jac=jac, mgrad=mgrad)
        self.rbd.clean(jac=jac, mgrad=mgrad)

        js = self._neighbors
        itypes = get_types(atoms, mtp_data.species)

        return types.SimpleNamespace(
            js=js,
            rs=self._get_interatomic_vectors(atoms),
            itypes=itypes,
            jtypes=itypes[js],
            mag_basis_type=self._mag_basis_type_int(mtp_data.magnetic_basis.type),
            mag_min=np.full(sc, mtp_data.magnetic_basis.min, dtype=np.float64),
            mag_max=np.full(sc, mtp_data.magnetic_basis.max, dtype=np.float64),
            ons_min=np.full(sc, mtp_data.onsite_basis.min, dtype=np.float64),
            ons_max=np.full(sc, mtp_data.onsite_basis.max, dtype=np.float64),
            rc=mtp_data.radial_coeffs.reshape(sc, sc, mtp_data.radial_funcs_count, -1),
        )

    def _calc_mag_run(self, atoms: Atoms, magmoms: np.ndarray) -> tuple:
        mtp_data = self.mtp_data
        p = self._prepare_inputs(atoms, jac=False, mgrad=False)

        energies, lgrads, mgrad_i, mgrad_j, onsite_mgrad = _calc_mag_run(
            p.js,
            p.rs,
            magmoms,
            p.itypes,
            p.jtypes,
            mtp_data.scaling,
            p.mag_basis_type,
            p.mag_min,
            p.mag_max,
            mtp_data.magnetic_basis.size,
            p.ons_min,
            p.ons_max,
            mtp_data.onsite_basis.size,
            mtp_data.radial_basis.min,
            mtp_data.radial_basis.max,
            mtp_data.radial_basis.size,
            mtp_data.alpha_moments_count,
            mtp_data.alpha_index_basic,
            mtp_data.alpha_index_times,
            mtp_data.alpha_moment_mapping,
            p.rc,
            mtp_data.species_coeffs,
            mtp_data.moment_coeffs,
            self.mbd.vatoms,
            self.mbd.onsite_phi,
        )

        forces = _calc_forces_from_gradient(lgrads, p.js)
        stress = np.einsum("ijk, ijl -> lk", p.rs, lgrads)
        mgrad = _calc_mgrad_from_gradient(mgrad_i, mgrad_j, p.js) + onsite_mgrad

        return energies, forces, stress, mgrad

    def _calc_mag_train(self, atoms: Atoms, magmoms: np.ndarray) -> tuple:
        mtp_data = self.mtp_data
        p = self._prepare_inputs(atoms, jac=True, mgrad=False)

        energies = _calc_mag_train(
            p.js,
            p.rs,
            magmoms,
            p.itypes,
            p.jtypes,
            mtp_data.scaling,
            p.mag_basis_type,
            p.mag_min,
            p.mag_max,
            mtp_data.magnetic_basis.size,
            p.ons_min,
            p.ons_max,
            mtp_data.onsite_basis.size,
            mtp_data.radial_basis.min,
            mtp_data.radial_basis.max,
            mtp_data.radial_basis.size,
            mtp_data.alpha_moments_count,
            mtp_data.alpha_index_basic,
            mtp_data.alpha_index_times,
            mtp_data.alpha_moment_mapping,
            p.rc,
            mtp_data.species_coeffs,
            mtp_data.moment_coeffs,
            self.rbd.values,
            self.rbd.dqdris,
            self.rbd.dqdeps,
            self.mbd.vatoms,
            self.mbd.dbdris,
            self.mbd.dbdeps,
            self.mbd.dvdcs,
            self.mbd.dgdcs,
            self.mbd.dsdcs,
            self.mbd.onsite_phi,
        )

        moment_coeffs = mtp_data.moment_coeffs

        forces = -np.tensordot(moment_coeffs, self.mbd.dbdris, axes=(0, 0))
        stress = np.tensordot(moment_coeffs, self.mbd.dbdeps, axes=(0, 0))

        return energies, forces, stress, None

    def _calc_mag_train_mgrad(self, atoms: Atoms, magmoms: np.ndarray) -> tuple:
        mtp_data = self.mtp_data
        p = self._prepare_inputs(atoms, jac=True, mgrad=True)

        energies, onsite_mgrad = _calc_mag_train_mgrad(
            p.js,
            p.rs,
            magmoms,
            p.itypes,
            p.jtypes,
            mtp_data.scaling,
            p.mag_basis_type,
            p.mag_min,
            p.mag_max,
            mtp_data.magnetic_basis.size,
            p.ons_min,
            p.ons_max,
            mtp_data.onsite_basis.size,
            mtp_data.radial_basis.min,
            mtp_data.radial_basis.max,
            mtp_data.radial_basis.size,
            mtp_data.alpha_moments_count,
            mtp_data.alpha_index_basic,
            mtp_data.alpha_index_times,
            mtp_data.alpha_moment_mapping,
            p.rc,
            mtp_data.species_coeffs,
            mtp_data.moment_coeffs,
            self.rbd.values,
            self.rbd.dqdris,
            self.rbd.dqdmis,
            self.rbd.dqdeps,
            self.mbd.vatoms,
            self.mbd.dbdris,
            self.mbd.dbdmis,
            self.mbd.dbdeps,
            self.mbd.dvdcs,
            self.mbd.dgdcs,
            self.mbd.dgmdcs,
            self.mbd.dsdcs,
            self.mbd.onsite_phi,
            self.mbd.onsite_dphi,
        )

        moment_coeffs = mtp_data.moment_coeffs

        forces = -np.tensordot(moment_coeffs, self.mbd.dbdris, axes=(0, 0))
        mgrad = np.tensordot(moment_coeffs, self.mbd.dbdmis, axes=(0, 0)) + onsite_mgrad
        stress = np.tensordot(moment_coeffs, self.mbd.dbdeps, axes=(0, 0))

        return energies, forces, stress, mgrad


@nb.njit(
    nb.float64[:](
        nb.float64[:, :],
        nb.float64[:, :],
        nb.int32[:, :],
    ),
)
def _calc_mgrad_from_gradient(
    grad_i: np.ndarray,
    grad_j: np.ndarray,
    js: np.ndarray,
) -> np.ndarray:
    nis, njs = js.shape
    mag_grad = np.zeros(nis)
    for i in range(nis):
        for i_j in range(njs):
            j = js[i, i_j]
            mag_grad[i] += grad_i[i, i_j]
            mag_grad[j] += grad_j[i, i_j]
    return mag_grad


@nb.njit(
    nb.types.Tuple(
        (
            nb.float64[:],
            nb.float64[:, :, :],
            nb.float64[:, :],
            nb.float64[:, :],
            nb.float64[:],
        ),
    )(
        nb.int32[:, :],
        nb.float64[:, :, :],
        nb.float64[:],
        nb.int32[:],
        nb.int32[:, :],
        nb.float64,
        nb.int32,
        nb.float64[:],
        nb.float64[:],
        nb.int32,
        nb.float64[:],
        nb.float64[:],
        nb.int32,
        nb.float64,
        nb.float64,
        nb.int32,
        nb.int32,
        nb.int32[:, :],
        nb.int32[:, :],
        nb.int32[:],
        nb.float64[:, :, :, :],
        nb.float64[:, :],
        nb.float64[:],
        nb.float64[:, :],
        nb.float64[:, :],
    ),
    # parallel=True,
    cache=True,
)
def _calc_mag_run(
    js: npt.NDArray[np.int32],
    rs: npt.NDArray[np.float64],
    magnetic_moments: npt.NDArray[np.float64],
    itypes: npt.NDArray[np.int32],
    all_jtypes: npt.NDArray[np.int32],
    scaling: np.float64,
    mag_basis_type: np.int32,
    min_mag: npt.NDArray[np.float64],
    max_mag: npt.NDArray[np.float64],
    mag_basis_size: np.int32,
    min_onsite: npt.NDArray[np.float64],
    max_onsite: npt.NDArray[np.float64],
    onsite_basis_size: np.int32,
    min_dist: np.float64,
    max_dist: np.float64,
    rad_basis_size: np.int32,
    alpha_moments_count: np.int32,
    alpha_index_basic: npt.NDArray[np.int32],
    alpha_index_times: npt.NDArray[np.int32],
    alpha_moment_mapping: npt.NDArray[np.int32],
    radial_coeffs: npt.NDArray[np.float64],
    species_coeffs: npt.NDArray[np.float64],
    moment_coeffs: npt.NDArray[np.float64],
    mbd_vatoms: npt.NDArray[np.float64],
    onsite_phi: npt.NDArray[np.float64],
):
    energies = np.zeros(itypes.size)
    onsite_mgrad = np.zeros(itypes.size)
    gradient = np.zeros((itypes.size, all_jtypes.shape[1], 3))
    grad_mag_i = np.zeros((itypes.size, all_jtypes.shape[1]))
    grad_mag_j = np.zeros((itypes.size, all_jtypes.shape[1]))
    mb_vals = np.empty((itypes.size, alpha_moment_mapping.size))
    for i in nb.prange(itypes.size):
        phi, dphi = calc_onsite_basis(
            magnetic_moments[i],
            onsite_basis_size,
            min_onsite[itypes[i]],
            max_onsite[itypes[i]],
        )
        for k in range(onsite_basis_size):
            energies[i] += species_coeffs[itypes[i], k] * phi[k]
            onsite_mgrad[i] += species_coeffs[itypes[i], k] * dphi[k]
        onsite_phi[i] = phi
        js_i = js[i, :]
        rs_i = rs[i, :, :]
        ms = magnetic_moments[js_i]
        jtypes_i = all_jtypes[i, :]
        r_abs = _nb_linalg_norm(rs_i)
        r_unit = _calc_r_unit(rs_i, r_abs)
        rb_vals, drb_drs, drb_dmis, drb_dmjs = calc_radial_and_mag_basis(
            r_abs,
            ms,
            mag_basis_type,
            rad_basis_size,
            mag_basis_size,
            scaling,
            min_dist,
            max_dist,
            magnetic_moments[i],
            itypes[i],
            jtypes_i,
            min_mag,
            max_mag,
        )
        rfuncs = sum_radial_terms(itypes[i], jtypes_i, rb_vals, radial_coeffs)
        drf_drs = sum_radial_terms(itypes[i], jtypes_i, drb_drs, radial_coeffs)
        drf_dmis = sum_radial_terms(itypes[i], jtypes_i, drb_dmis, radial_coeffs)
        drf_dmjs = sum_radial_terms(itypes[i], jtypes_i, drb_dmjs, radial_coeffs)
        mb_values = calc_mag_moments_run(
            r_unit,
            r_abs,
            rfuncs,
            drf_drs,
            drf_dmis,
            drf_dmjs,
            alpha_moments_count,
            alpha_moment_mapping,
            alpha_index_basic,
            alpha_index_times,
            moment_coeffs,
            gradient[i, :, :],
            grad_mag_i[i, :],
            grad_mag_j[i, :],
        )

        mb_vals[i] = mb_values

        for basis_i, coeff in enumerate(moment_coeffs):
            energies[i] += coeff * mb_values[basis_i]

    for i in range(itypes.size):
        update_mbd_vatoms(i, mbd_vatoms, mb_vals[i])

    return energies, gradient, grad_mag_i, grad_mag_j, onsite_mgrad


@nb.njit(
    nb.float64[:](
        nb.int32[:, :],
        nb.float64[:, :, :],
        nb.float64[:],
        nb.int32[:],
        nb.int32[:, :],
        nb.float64,
        nb.int32,
        nb.float64[:],
        nb.float64[:],
        nb.int32,
        nb.float64[:],
        nb.float64[:],
        nb.int32,
        nb.float64,
        nb.float64,
        nb.int32,
        nb.int32,
        nb.int32[:, :],
        nb.int32[:, :],
        nb.int32[:],
        nb.float64[:, :, :, :],
        nb.float64[:, :],
        nb.float64[:],
        nb.float64[:, :, :],
        nb.float64[:, :, :, :, :],
        nb.float64[:, :, :, :, :],
        nb.float64[:, :],
        nb.float64[:, :, :],
        nb.float64[:, :, :],
        nb.float64[:, :, :, :, :],  # mbd_dvdcs
        nb.float64[:, :, :, :, :, :],
        nb.float64[:, :, :, :, :, :],
        nb.float64[:, :],
    ),
    # parallel=True,
    cache=True,
)
def _calc_mag_train(
    js: npt.NDArray[np.int32],
    rs: npt.NDArray[np.float64],
    magnetic_moments: npt.NDArray[np.float64],
    itypes: npt.NDArray[np.int32],
    jtypes: npt.NDArray[np.int32],
    scaling: np.float64,
    mag_basis_type: np.int32,
    min_mag: npt.NDArray[np.float64],
    max_mag: npt.NDArray[np.float64],
    mag_basis_size: np.int32,
    min_onsite: npt.NDArray[np.float64],
    max_onsite: npt.NDArray[np.float64],
    onsite_basis_size: np.int32,
    min_dist: np.float64,
    max_dist: np.float64,
    rad_basis_size: np.int32,
    alpha_moments_count: np.int32,
    alpha_index_basic: npt.NDArray[np.int32],
    alpha_index_times: npt.NDArray[np.int32],
    alpha_moment_mapping: npt.NDArray[np.int32],
    radial_coeffs: npt.NDArray[np.float64],
    species_coeffs: npt.NDArray[np.float64],
    moment_coeffs: npt.NDArray[np.float64],
    rbd_values: npt.NDArray[np.float64],
    rbd_dqdris: npt.NDArray[np.float64],
    rbd_dqdeps: npt.NDArray[np.float64],
    mbd_vatoms: npt.NDArray[np.float64],
    mbd_dbdris: npt.NDArray[np.float64],
    mbd_dbdeps: npt.NDArray[np.float64],
    mbd_dvdcs: npt.NDArray[np.float64],
    mbd_dgdcs: npt.NDArray[np.float64],
    mbd_dsdcs: npt.NDArray[np.float64],
    onsite_phi: npt.NDArray[np.float64],
):
    _, species_count, rfs, rbs = radial_coeffs.shape
    nis, njs, _ = rs.shape
    rb_vals = np.empty((nis, radial_coeffs.shape[3], njs))
    drb_drs = np.empty((nis, radial_coeffs.shape[3], njs))
    mb_vals = np.empty((nis, alpha_moment_mapping.size))
    mb_jac_rs = np.empty((nis, alpha_moment_mapping.size, njs, 3))
    dvdcs_l = np.empty((nis, species_count, rfs, rbs))
    dgdcs_l = np.empty((nis, species_count, rfs, rbs, njs, 3))

    energies = np.zeros(nis)
    for i in nb.prange(itypes.size):
        phi, _dphi = calc_onsite_basis(
            magnetic_moments[i],
            onsite_basis_size,
            min_onsite[itypes[i]],
            max_onsite[itypes[i]],
        )
        for k in range(onsite_basis_size):
            energies[i] += species_coeffs[itypes[i], k] * phi[k]
        js_i = js[i, :]
        rs_i = rs[i, :, :]
        ms = magnetic_moments[js_i]
        jtypes_i = jtypes[i, :]
        r_abs = _nb_linalg_norm(rs_i)
        r_unit = _calc_r_unit(rs_i, r_abs)
        rb_vals_i, drb_drs_i, drb_dmis_i, drb_dmjs_i = calc_radial_and_mag_basis(
            r_abs,
            ms,
            mag_basis_type,
            rad_basis_size,
            mag_basis_size,
            scaling,
            min_dist,
            max_dist,
            magnetic_moments[i],
            itypes[i],
            jtypes_i,
            min_mag,
            max_mag,
        )
        mb_vals_i, mb_jac_rs_i, dvdcs, dgdcs = calc_moments_train(
            itypes[i],
            jtypes_i,
            r_abs,
            r_unit,
            rb_vals_i,
            drb_drs_i,
            radial_coeffs,
            alpha_moments_count,
            alpha_moment_mapping,
            alpha_index_basic,
            alpha_index_times,
            moment_coeffs,
        )

        for basis_i, coeff in enumerate(moment_coeffs):
            energies[i] += coeff * mb_vals_i[basis_i]

        onsite_phi[i] = phi
        rb_vals[i] = rb_vals_i
        drb_drs[i] = drb_drs_i
        mb_vals[i] = mb_vals_i
        mb_jac_rs[i] = mb_jac_rs_i
        dvdcs_l[i] = dvdcs
        dgdcs_l[i] = dgdcs

    for i in range(itypes.size):
        js_i = js[i, :]
        rs_i = rs[i, :, :]
        jtypes_i = jtypes[i, :]
        r_abs = _nb_linalg_norm(rs_i)
        r_unit = _calc_r_unit(rs_i, r_abs)
        store_radial_basis(
            i,
            itypes[i],
            js_i,
            jtypes_i,
            rs_i,
            r_unit,
            rb_vals[i],
            drb_drs[i],
            rbd_values,
            rbd_dqdris,
            rbd_dqdeps,
        )
        update_mbd_vatoms(i, mbd_vatoms, mb_vals[i])
        update_mbd_dbdris(i, js_i, mbd_dbdris, mb_jac_rs[i])
        update_mbd_dbdeps(js_i, rs_i, mbd_dbdeps, mb_jac_rs[i])
        update_mbd_dvdcs(i, itypes[i], mbd_dvdcs, dvdcs_l[i])
        update_mbd_dgdcs(i, itypes[i], js_i, mbd_dgdcs, dgdcs_l[i])
        update_mbd_dsdcs(itypes[i], js_i, rs_i, mbd_dsdcs, dgdcs_l[i])

    return energies


@nb.njit(
    nb.types.Tuple((nb.float64[:], nb.float64[:]))(
        nb.int32[:, :],
        nb.float64[:, :, :],
        nb.float64[:],
        nb.int32[:],
        nb.int32[:, :],
        nb.float64,
        nb.int32,
        nb.float64[:],
        nb.float64[:],
        nb.int32,
        nb.float64[:],
        nb.float64[:],
        nb.int32,
        nb.float64,
        nb.float64,
        nb.int32,
        nb.int32,
        nb.int32[:, :],
        nb.int32[:, :],
        nb.int32[:],
        nb.float64[:, :, :, :],
        nb.float64[:, :],
        nb.float64[:],
        nb.float64[:, :, :],
        nb.float64[:, :, :, :, :],
        nb.float64[:, :, :, :],
        nb.float64[:, :, :, :, :],
        nb.float64[:, :],
        nb.float64[:, :, :],
        nb.float64[:, :],
        nb.float64[:, :, :],
        nb.float64[:, :, :, :, :],  # mbd_dvdcs
        nb.float64[:, :, :, :, :, :],
        nb.float64[:, :, :, :, :],
        nb.float64[:, :, :, :, :, :],
        nb.float64[:, :],
        nb.float64[:, :],
    ),
    # parallel=True,
    cache=True,
)
def _calc_mag_train_mgrad(
    js: npt.NDArray[np.int32],
    rs: npt.NDArray[np.float64],
    magnetic_moments: npt.NDArray[np.float64],
    itypes: npt.NDArray[np.int32],
    jtypes: npt.NDArray[np.int32],
    scaling: np.float64,
    mag_basis_type: np.int32,
    min_mag: npt.NDArray[np.float64],
    max_mag: npt.NDArray[np.float64],
    mag_basis_size: np.int32,
    min_onsite: npt.NDArray[np.float64],
    max_onsite: npt.NDArray[np.float64],
    onsite_basis_size: np.int32,
    min_dist: np.float64,
    max_dist: np.float64,
    rad_basis_size: np.int32,
    alpha_moments_count: np.int32,
    alpha_index_basic: npt.NDArray[np.int32],
    alpha_index_times: npt.NDArray[np.int32],
    alpha_moment_mapping: npt.NDArray[np.int32],
    radial_coeffs: npt.NDArray[np.float64],
    species_coeffs: npt.NDArray[np.float64],
    moment_coeffs: npt.NDArray[np.float64],
    rbd_values: npt.NDArray[np.float64],
    rbd_dqdris: npt.NDArray[np.float64],
    rbd_dqdmis: npt.NDArray[np.float64],
    rbd_dqdeps: npt.NDArray[np.float64],
    mbd_vatoms: npt.NDArray[np.float64],
    mbd_dbdris: npt.NDArray[np.float64],
    mbd_dbdmis: npt.NDArray[np.float64],
    mbd_dbdeps: npt.NDArray[np.float64],
    mbd_dvdcs: npt.NDArray[np.float64],
    mbd_dgdcs: npt.NDArray[np.float64],
    mbd_dgmdcs: npt.NDArray[np.float64],
    mbd_dsdcs: npt.NDArray[np.float64],
    onsite_phi: npt.NDArray[np.float64],
    onsite_dphi: npt.NDArray[np.float64],
):
    _, species_count, rfs, rbs = radial_coeffs.shape
    nis, njs, _ = rs.shape
    rb_vals = np.empty((nis, radial_coeffs.shape[3], njs))
    drb_drs = np.empty((nis, radial_coeffs.shape[3], njs))
    drb_dmis = np.empty((nis, radial_coeffs.shape[3], njs))
    drb_dmjs = np.empty((nis, radial_coeffs.shape[3], njs))
    mb_vals = np.empty((nis, alpha_moment_mapping.size))
    mb_jac_rs = np.empty((nis, alpha_moment_mapping.size, njs, 3))
    mb_jac_mis = np.empty((nis, alpha_moment_mapping.size, njs))
    mb_jac_mjs = np.empty((nis, alpha_moment_mapping.size, njs))
    dvdcs_l = np.empty((nis, species_count, rfs, rbs))
    dgdcs_l = np.empty((nis, species_count, rfs, rbs, njs, 3))
    dgmidcs = np.empty((nis, species_count, rfs, rbs, njs))
    dgmjdcs = np.empty((nis, species_count, rfs, rbs, njs))

    energies = np.zeros(nis)
    onsite_mgrad = np.zeros(nis)
    for i in nb.prange(itypes.size):
        phi, dphi = calc_onsite_basis(
            magnetic_moments[i],
            onsite_basis_size,
            min_onsite[itypes[i]],
            max_onsite[itypes[i]],
        )
        for k in range(onsite_basis_size):
            energies[i] += species_coeffs[itypes[i], k] * phi[k]
            onsite_mgrad[i] += species_coeffs[itypes[i], k] * dphi[k]
        js_i = js[i, :]
        rs_i = rs[i, :, :]
        ms = magnetic_moments[js_i]
        jtypes_i = jtypes[i, :]
        r_abs = _nb_linalg_norm(rs_i)
        r_unit = _calc_r_unit(rs_i, r_abs)
        rb_vals_i, drb_drs_i, drb_dmis_i, drb_dmjs_i = calc_radial_and_mag_basis(
            r_abs,
            ms,
            mag_basis_type,
            rad_basis_size,
            mag_basis_size,
            scaling,
            min_dist,
            max_dist,
            magnetic_moments[i],
            itypes[i],
            jtypes_i,
            min_mag,
            max_mag,
        )
        (
            mb_vals_i,
            mb_jac_rs_i,
            mb_jac_mis_i,
            mb_jac_mjs_i,
            dvdcs,
            dgdcs,
            dgmidcs_i,
            dgmjdcs_i,
        ) = calc_mag_moments_train(
            itypes[i],
            jtypes_i,
            r_abs,
            r_unit,
            rb_vals_i,
            drb_drs_i,
            drb_dmis_i,
            drb_dmjs_i,
            radial_coeffs,
            alpha_moments_count,
            alpha_moment_mapping,
            alpha_index_basic,
            alpha_index_times,
            moment_coeffs,
        )

        for basis_i, coeff in enumerate(moment_coeffs):
            energies[i] += coeff * mb_vals_i[basis_i]

        onsite_phi[i] = phi
        onsite_dphi[i] = dphi
        rb_vals[i] = rb_vals_i
        drb_drs[i] = drb_drs_i
        drb_dmis[i] = drb_dmis_i
        drb_dmjs[i] = drb_dmjs_i
        mb_vals[i] = mb_vals_i
        mb_jac_rs[i] = mb_jac_rs_i
        mb_jac_mis[i] = mb_jac_mis_i
        mb_jac_mjs[i] = mb_jac_mjs_i
        dvdcs_l[i] = dvdcs
        dgdcs_l[i] = dgdcs
        dgmidcs[i] = dgmidcs_i
        dgmjdcs[i] = dgmjdcs_i

    for i in range(itypes.size):
        js_i = js[i, :]
        rs_i = rs[i, :, :]
        jtypes_i = jtypes[i, :]
        r_abs = _nb_linalg_norm(rs_i)
        r_unit = _calc_r_unit(rs_i, r_abs)
        store_mag_radial_basis(
            i,
            itypes[i],
            js_i,
            jtypes_i,
            rs_i,
            r_unit,
            rb_vals[i],
            drb_drs[i],
            drb_dmis[i],
            drb_dmjs[i],
            rbd_values,
            rbd_dqdris,
            rbd_dqdmis,
            rbd_dqdeps,
        )
        update_mbd_vatoms(i, mbd_vatoms, mb_vals[i])
        update_mbd_dbdris(i, js_i, mbd_dbdris, mb_jac_rs[i])
        update_mbd_dbdmis(i, js_i, mbd_dbdmis, mb_jac_mis[i], mb_jac_mjs[i])
        update_mbd_dbdeps(js_i, rs_i, mbd_dbdeps, mb_jac_rs[i])
        update_mbd_dvdcs(i, itypes[i], mbd_dvdcs, dvdcs_l[i])
        update_mbd_dgdcs(i, itypes[i], js_i, mbd_dgdcs, dgdcs_l[i])
        update_mbd_dgmdcs(i, itypes[i], js_i, mbd_dgmdcs, dgmidcs[i], dgmjdcs[i])
        update_mbd_dsdcs(itypes[i], js_i, rs_i, mbd_dsdcs, dgdcs_l[i])

    return energies, onsite_mgrad
