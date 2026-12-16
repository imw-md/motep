"""MTP Engine using C extension."""

import numpy as np
from ase import Atoms

from motep.potentials.mtp.base import EngineBase
from motep.potentials.mtp.data import get_types

try:
    from motep.potentials.mtp.cext import _mtp_cext
except ImportError as e:
    msg = (
        "C extension module '_mtp_cext' not found. "
        "Please build the extension with: pip install -e ."
    )
    raise ImportError(msg) from e


class CExtMTPEngine(EngineBase):
    """MTP Engine based on C extension.

    This engine provides similar functionality to the numba-based engine
    but uses compiled C code for better performance in some scenarios.
    """

    linear_jac = True

    def __init__(self, *args: tuple, **kwargs: dict) -> None:
        """Initialize the engine."""
        super().__init__(*args, **kwargs)

    def _calculate(
        self,
        atoms: Atoms,
        *,
        jac: bool,
        radial: bool = True,
    ) -> tuple[np.ndarray, ...]:
        return self._calc_train(atoms, radial=radial) if jac else self._calc_run(atoms)

    def _calc_run(self, atoms: Atoms) -> tuple[np.ndarray, ...]:
        """Calculate energies, forces, and stress for run mode.

        Returns
        -------
        tuple[np.ndarray, ...]

        """
        mtp_data = self.mtp_data

        all_js = self._neighbors
        all_r_ijs = self._get_interatomic_vectors(atoms)

        itypes = get_types(atoms, mtp_data.species)
        all_jtypes = itypes[all_js]

        self.mbd.clean(jac=False)
        self.rbd.clean(jac=False)

        energies, gradient = _mtp_cext.calc_run(
            all_js,
            all_r_ijs,
            itypes,
            all_jtypes,
            mtp_data,
            self.mbd,  # output
        )

        forces = _mtp_cext.calc_forces_from_gradient(gradient, all_js)
        stress = np.einsum("ijk, ijl -> lk", all_r_ijs, gradient)

        return energies, forces, stress

    def _calc_train(
        self, atoms: Atoms, *, radial: bool = True
    ) -> tuple[np.ndarray, ...]:
        """Calculate energies, forces, and stress for training mode.

        ``radial=False`` skips ``rbd`` and the radial-coefficient Jacobians.

        Returns
        -------
        tuple[np.ndarray, ...]

        """
        mtp_data = self.mtp_data

        js = self._neighbors
        rs = self._get_interatomic_vectors(atoms)

        itypes = get_types(atoms, mtp_data.species)
        jtypes = itypes[js]

        if radial:
            self.rbd.clean()
        self.mbd.clean(radial=radial)

        energies = _mtp_cext.calc_train(
            js,
            rs,
            itypes,
            jtypes,
            mtp_data,
            self.rbd,  # output
            self.mbd,  # output
            radial=radial,
        )

        moment_coeffs = mtp_data.moment_coeffs

        forces = -np.tensordot(moment_coeffs, self.mbd.dbdris, axes=(0, 0))
        stress = np.tensordot(moment_coeffs, self.mbd.dbdeps, axes=(0, 0))

        return energies, forces, stress
