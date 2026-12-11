"""Tests for :class:`motep.train.trainer.Trainer` helpers."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator

from motep.potentials.mmtp.data import MagMTPData
from motep.potentials.mtp.data import BasisData, MTPData
from motep.train.trainer import Trainer


def _mag_data() -> MagMTPData:
    data = MagMTPData(magnetic_basis=BasisData(max=5.0))
    data.species = [26, 28]
    return data


def _fe_ni(magmoms: np.ndarray, *, as_result: bool = True) -> Atoms:
    atoms = Atoms("FeNiFe", positions=[[0, 0, 0], [2, 0, 0], [4, 0, 0]])
    if as_result:
        atoms.calc = SinglePointCalculator(atoms, magmoms=magmoms)
    else:
        atoms.set_initial_magnetic_moments(magmoms)
        atoms.calc = SinglePointCalculator(atoms, energy=0.0)
    return atoms


@pytest.mark.parametrize(
    "magmoms",
    [
        np.array([-2.0, 1.0, 1.5]),
        np.array([[0.0, 0.0, -2.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.5]]),
    ],
)
@pytest.mark.parametrize("as_result", [True, False])
def test_update_maxmagmom(magmoms: np.ndarray, *, as_result: bool) -> None:
    """``max`` becomes 1.01 times the largest moment magnitude."""
    data = _mag_data()
    Trainer(data, seed=0).update_maxmagmom([_fe_ni(magmoms, as_result=as_result)])
    np.testing.assert_allclose(data.magnetic_basis.max, 1.01 * 2.0)


def test_update_maxmagmom_per_species() -> None:
    """A per-species ``max`` is set per species; species without moments keep theirs."""
    data = _mag_data()
    data.magnetic_basis.max = np.array([5.0, 4.0])
    trainer = Trainer(data, seed=0)
    trainer.update_maxmagmom([_fe_ni(np.array([-2.0, 1.0, 1.5]))])
    np.testing.assert_allclose(data.magnetic_basis.max, [1.01 * 2.0, 1.01 * 1.0])
    trainer.update_maxmagmom([_fe_ni(np.array([-2.0, 0.0, 1.5]))])
    np.testing.assert_allclose(data.magnetic_basis.max, [1.01 * 2.0, 1.01 * 1.0])


def test_update_maxmagmom_without_species() -> None:
    """Without ``species``, atomic numbers are read as type indices."""
    data = MagMTPData(magnetic_basis=BasisData(max=5.0))
    data.species_count = 2
    atoms = Atoms(numbers=[0, 1, 0], positions=[[0, 0, 0], [2, 0, 0], [4, 0, 0]])
    atoms.calc = SinglePointCalculator(atoms, magmoms=np.array([-2.0, 1.0, 1.5]))
    Trainer(data, seed=0).update_maxmagmom([atoms])
    np.testing.assert_allclose(data.magnetic_basis.max, 1.01 * 2.0)


def test_update_mindist_counts_periodic_images() -> None:
    """A one-atom periodic cell uses the distance to its own images."""
    data = MTPData(radial_basis=BasisData(min=1.0, max=5.0))
    atoms = bulk("Cu", "fcc", a=3.6)
    Trainer(data, seed=0).update_mindist([atoms])
    np.testing.assert_allclose(data.radial_basis.min, 0.99 * 3.6 / np.sqrt(2.0))


def test_update_mindist_keeps_bound_without_neighbors() -> None:
    """Without neighbors within the cutoff, ``min`` is unchanged."""
    data = MTPData(radial_basis=BasisData(min=1.0, max=5.0))
    atoms = Atoms("Cu2", positions=[[0, 0, 0], [10, 0, 0]])
    Trainer(data, seed=0).update_mindist([atoms])
    np.testing.assert_allclose(data.radial_basis.min, 1.0)
