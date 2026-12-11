"""Tests for :class:`motep.train.trainer.Trainer` helpers."""

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from motep.potentials.mmtp.data import MagMTPData
from motep.potentials.mtp.data import BasisData
from motep.train.trainer import Trainer


def _fe_ni(magmoms: list[float]) -> Atoms:
    atoms = Atoms("FeNiFe", positions=[[0, 0, 0], [2, 0, 0], [4, 0, 0]])
    atoms.calc = SinglePointCalculator(atoms, magmoms=np.array(magmoms))
    return atoms


def _mag_data() -> MagMTPData:
    data = MagMTPData(magnetic_basis=BasisData(max=5.0))
    data.species = [26, 28]
    return data


def test_update_maxmagmom_scalar_takes_global_maximum() -> None:
    """A scalar ``max`` becomes 1.01 times the largest moment magnitude."""
    data = _mag_data()
    Trainer(data, seed=0).update_maxmagmom([_fe_ni([-2.0, 1.0, 1.5])])
    assert np.ndim(data.magnetic_basis.max) == 0
    np.testing.assert_allclose(data.magnetic_basis.max, 1.01 * 2.0)


def test_update_maxmagmom_per_species_keeps_unseen() -> None:
    """A per-species ``max`` is updated only for species in the images."""
    data = _mag_data()
    data.magnetic_basis.max = np.array([5.0, 5.0])
    atoms = Atoms("Fe2", positions=[[0, 0, 0], [2, 0, 0]])
    atoms.calc = SinglePointCalculator(atoms, magmoms=np.array([1.0, -3.0]))
    Trainer(data, seed=0).update_maxmagmom([atoms])
    np.testing.assert_allclose(data.magnetic_basis.max, [1.01 * 3.0, 5.0])
