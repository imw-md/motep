"""Tests for the onsite energy in the magnetic engines."""

import pathlib

import numpy as np
import pytest
from ase import Atoms

from motep.calculator import MTP
from motep.io.mlip.mtp import read_mtp
from motep.potentials.mmtp.data import MagMTPData


def _onsite_data(data_path: pathlib.Path) -> MagMTPData:
    data = read_mtp(data_path / "original/mag/04_onsite.mmtp")
    data.species = [26]
    return data


def _fe2(magmoms: list[float], distance: float) -> Atoms:
    atoms = Atoms("Fe2", positions=[[0, 0, 0], [distance, 0, 0]], cell=[60, 8, 8])
    atoms.pbc = True
    atoms.set_initial_magnetic_moments(magmoms)
    return atoms


@pytest.mark.parametrize("engine", ["numba", "cext"])
@pytest.mark.parametrize("mode", ["run", "train_mgrad"])
def test_mgrad_of_atoms_without_neighbors(
    engine: str,
    mode: str,
    data_path: pathlib.Path,
) -> None:
    """Atoms without neighbors keep the onsite part of the magnetic gradient."""
    data = _onsite_data(data_path)

    def energy_and_mgrad(magmoms: list[float]) -> tuple[float, np.ndarray]:
        atoms = _fe2(magmoms, 30.0)
        atoms.calc = MTP(data, engine=engine, mode=mode, relax_magmoms=False)
        return atoms.get_potential_energy(), atoms.calc.results["mgrad"]

    energy, mgrad = energy_and_mgrad([1.0, 2.0])
    h = 1e-6
    fd = [(energy_and_mgrad([1.0 + h, 2.0])[0] - energy) / h]
    fd.append((energy_and_mgrad([1.0, 2.0 + h])[0] - energy) / h)
    np.testing.assert_allclose(mgrad, fd, rtol=1e-4)


@pytest.mark.parametrize("engine", ["numba", "cext"])
@pytest.mark.parametrize("mode", ["run", "train"])
def test_energy_jacobians_include_onsite_columns(
    engine: str,
    mode: str,
    data_path: pathlib.Path,
) -> None:
    """``jac_energy`` and ``jac_energies`` reproduce the energy with onsite columns."""
    data = _onsite_data(data_path)
    data.optimized = ["species_coeffs", "moment_coeffs"]
    atoms = _fe2([1.0, 2.0], 2.4)
    atoms.calc = MTP(data, engine=engine, mode=mode, relax_magmoms=False)
    energies = atoms.get_potential_energies()
    if mode == "train":
        atoms.calc.compute_jacobian(atoms)
    params = data.parameters
    jac = atoms.calc.engine.jac_energy(atoms).parameters
    jacs = atoms.calc.engine.jac_energies(atoms).parameters
    np.testing.assert_allclose(jac @ params, energies.sum())
    np.testing.assert_allclose(jacs.T @ params, energies)
