"""Magnetic MTP Engine using C extension."""

import types

import numpy as np
from ase import Atoms

from motep.potentials.mmtp.base import MagEngineBase
from motep.potentials.mtp.data import get_types

try:
    from . import _mmtp_cext
except ImportError as e:
    msg = (
        "C extension module '_mmtp_cext' not found. "
        "Please build the extension with: pip install -e ."
    )
    raise ImportError(msg) from e


class CExtMagMTPEngine(MagEngineBase):
    """Magnetic MTP Engine based on C extension.

    This engine provides similar functionality to the numba-based engine
    but uses compiled C code for better performance in some scenarios.
    """

    linear_jac = True

    def _calculate_raw(
        self,
        atoms: Atoms,
        magmoms: np.ndarray,
        *,
        jac: bool,
        mgrad: bool,
        radial: bool = True,
    ) -> tuple:
        """Single-pass E/F/stress/mgrad; possible +/-m symmetrization in base class."""
        if not jac:
            return self._calc_mag_run(atoms, magmoms)
        if mgrad:
            return self._calc_mag_train_mgrad(atoms, magmoms, radial=radial)
        return self._calc_mag_train(atoms, magmoms, radial=radial)

    def _prepare_inputs(
        self,
        atoms: Atoms,
        *,
        jac: bool,
        mgrad: bool,
        radial: bool = True,
    ) -> types.SimpleNamespace:
        """Build the per-call inputs shared by the three magnetic modes.

        Cleans the basis-data buffers and collects the neighbour data passed
        to every ``_mmtp_cext.calc_mag_*`` kernel.
        """
        self.mbd.clean(jac=jac, mgrad=mgrad, radial=radial)
        if radial:
            self.rbd.clean(jac=jac, mgrad=mgrad)

        js = self._neighbors
        itypes = get_types(atoms, self.mtp_data.species)

        return types.SimpleNamespace(
            js=js,
            rs=self._get_interatomic_vectors(atoms),
            itypes=itypes,
            jtypes=itypes[js],
        )

    def _calc_mag_run(self, atoms: Atoms, magmoms: np.ndarray) -> tuple:
        """Calculate energies, forces, stress, and magnetic gradients for run mode."""
        mtp_data = self.mtp_data
        p = self._prepare_inputs(atoms, jac=False, mgrad=False)

        energies, gradient, grad_mag_i, grad_mag_j, onsite_mgrad = _mmtp_cext.calc_mag_run(
            p.js,
            p.rs,
            magmoms,
            p.itypes,
            p.jtypes,
            mtp_data,
            self.mbd,
        )

        forces = _mmtp_cext.calc_forces_from_gradient(gradient, p.js)
        mgrad = _mmtp_cext.calc_mgrad_from_gradient(grad_mag_i, grad_mag_j, p.js)
        mgrad += onsite_mgrad
        stress = np.einsum("ijk, ijl -> lk", p.rs, gradient)

        return energies, forces, stress, mgrad

    def _calc_mag_train(
        self,
        atoms: Atoms,
        magmoms: np.ndarray,
        *,
        radial: bool = True,
    ) -> tuple:
        """Calculate energies, forces, and stress for training mode."""
        mtp_data = self.mtp_data
        p = self._prepare_inputs(atoms, jac=True, mgrad=False, radial=radial)

        energies = _mmtp_cext.calc_mag_train(
            p.js,
            p.rs,
            magmoms,
            p.itypes,
            p.jtypes,
            mtp_data,
            self.rbd,
            self.mbd,
            radial=radial,
        )

        moment_coeffs = mtp_data.moment_coeffs

        forces = -np.tensordot(moment_coeffs, self.mbd.dbdris, axes=(0, 0))
        stress = np.tensordot(moment_coeffs, self.mbd.dbdeps, axes=(0, 0))

        return energies, forces, stress, None

    def _calc_mag_train_mgrad(
        self,
        atoms: Atoms,
        magmoms: np.ndarray,
        *,
        radial: bool = True,
    ) -> tuple:
        """Calculate energies, forces, stress, and magnetic gradients for train_mgrad mode."""
        mtp_data = self.mtp_data
        p = self._prepare_inputs(atoms, jac=True, mgrad=True, radial=radial)

        energies, onsite_mgrad = _mmtp_cext.calc_mag_train_mgrad(
            p.js,
            p.rs,
            magmoms,
            p.itypes,
            p.jtypes,
            mtp_data,
            self.rbd,
            self.mbd,
            radial=radial,
        )

        moment_coeffs = mtp_data.moment_coeffs

        forces = -np.tensordot(moment_coeffs, self.mbd.dbdris, axes=(0, 0))
        stress = np.tensordot(moment_coeffs, self.mbd.dbdeps, axes=(0, 0))
        mgrad = np.tensordot(moment_coeffs, self.mbd.dbdmis, axes=(0, 0)) + onsite_mgrad

        return energies, forces, stress, mgrad
