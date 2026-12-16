"""Tests for the ASE calculator."""

import logging
import pathlib
import shutil

import numpy as np
import pytest

from motep.calculator import MTP
from motep.io.mlip.cfg import read_cfg
from motep.io.mlip.mtp import read_mtp


def test_calculator(data_path: pathlib.Path) -> None:
    """Test the ASE calculator."""
    molecule = 291
    level = 10
    path = data_path / f"fitting/molecules/{molecule}/{level:02d}"
    mtp_parameters = read_mtp(path / "pot.mtp")
    calc = MTP(mtp_parameters, engine="numpy")
    atoms = read_cfg(path / "out.cfg", index=0)
    energy_ref = atoms.get_potential_energy()
    forces_ref = atoms.get_forces()
    atoms.calc = calc
    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()
    np.testing.assert_allclose(energy, energy_ref)
    np.testing.assert_allclose(forces, forces_ref, rtol=0.0, atol=1e-6)
    with pytest.raises(NotImplementedError):
        atoms.get_stress()


@pytest.mark.parametrize("engine", ["numpy", "numba", "jax"])
def test_potential_energies(engine: str, data_path: pathlib.Path) -> None:
    """Test if the site-energies are computed."""
    molecule = 291
    level = 10
    path = data_path / f"fitting/molecules/{molecule}/{level:02d}"
    mtp_parameters = read_mtp(path / "pot.mtp")
    atoms = read_cfg(path / "out.cfg", index=0)
    atoms.calc = MTP(mtp_parameters, engine=engine)
    assert atoms.get_potential_energies().sum() == atoms.get_potential_energy()


def _modify_min_dist(path: pathlib.Path, min_dist: float) -> None:
    with path.open("r", encoding="utf-8") as fd:
        oldlines = fd.readlines()
    newlines = []
    for line in oldlines:
        if "min_dist" in line:
            newlines.append(f"\tmin_dist = {min_dist}\n")
        else:
            newlines.append(line)
    with path.open("w", encoding="utf-8") as fd:
        fd.write("".join(newlines))


def test_min_dist(data_path: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """Test if the treatment within `min_dist` is consistent with `mlippy`."""
    mlippy = pytest.importorskip("mlippy")
    molecule = 291
    level = 10
    path = data_path / f"fitting/molecules/{molecule}/{level:02d}"

    shutil.copy2(path / "pot.mtp", tmp_path / "pot.mtp")

    # larger than the C-H bond length
    _modify_min_dist(tmp_path / "pot.mtp", 1.5)

    atoms = read_cfg(path / "out.cfg", index=0)

    atoms.calc = MTP(read_mtp(tmp_path / "pot.mtp"), engine="numpy")
    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()

    pot = mlippy.mtp(str(tmp_path / "pot.mtp"))
    for _ in range(2):
        pot.add_atomic_type(_)

    atoms.calc = mlippy.MLIP_Calculator(pot, {})
    energy_ref = atoms.get_potential_energy()
    forces_ref = atoms.get_forces()

    np.testing.assert_allclose(energy, energy_ref)
    np.testing.assert_allclose(forces, forces_ref, rtol=0.0, atol=1e-6)


class _CalcCounter:
    """Wrap ``engine._calculate`` to count how often the basis is rebuilt."""

    def __init__(self, engine: object) -> None:
        self.n = 0
        self._orig = engine._calculate
        engine._calculate = self._wrapped

    def _wrapped(self, *args: object, **kwargs: object) -> object:
        self.n += 1
        return self._orig(*args, **kwargs)


def test_guard_skips_recompute_when_coefficients_unchanged(
    data_path: pathlib.Path,
) -> None:
    """Re-setting identical coefficients must not rebuild the basis."""
    path = data_path / "fitting/molecules/291/10"
    mtp_data = read_mtp(path / "pot.mtp")
    atoms = read_cfg(path / "out.cfg", index=0)
    atoms.calc = MTP(mtp_data, engine="numpy")
    counter = _CalcCounter(atoms.calc.engine)

    energy = atoms.get_potential_energy()
    assert counter.n == 1

    # Same coefficients, same geometry -> cached, no rebuild.
    atoms.calc.update_parameters(mtp_data)
    assert atoms.get_potential_energy() == energy
    assert counter.n == 1

    # Changing only `optimized` keeps the coefficients -> still cached.
    mtp_data.optimized = ["moment_coeffs"]
    atoms.calc.update_parameters(mtp_data)
    assert atoms.get_potential_energy() == energy
    assert counter.n == 1

    # Changing a coefficient must rebuild and change the result.
    mtp_data.moment_coeffs += mtp_data.moment_coeffs + 0.1
    atoms.calc.update_parameters(mtp_data)
    assert atoms.get_potential_energy() != energy
    assert counter.n == 2


def test_guard_recomputes_on_radial_basis_change(data_path: pathlib.Path) -> None:
    """Changing the radial basis (read live) must invalidate the cache."""
    path = data_path / "fitting/molecules/291/10"
    mtp_data = read_mtp(path / "pot.mtp")
    atoms = read_cfg(path / "out.cfg", index=0)
    atoms.calc = MTP(mtp_data, engine="numpy")
    counter = _CalcCounter(atoms.calc.engine)

    energy = atoms.get_potential_energy()
    assert counter.n == 1

    # Same coefficients but a different cutoff -> must rebuild and change.
    mtp_data.radial_basis.max = mtp_data.radial_basis.max - 0.3
    atoms.calc.update_parameters(mtp_data)
    assert atoms.get_potential_energy() != energy
    assert counter.n == 2


def test_warning_if_neighbors_are_below_min_dist(
    data_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Log a warning if a nearest-neighbor distance is smaller than `min_dist`."""
    path = data_path / "fitting/molecules/291/10"

    atoms = read_cfg(path / "out.cfg", index=0)
    energy_ref = atoms.get_potential_energy()

    mtp_data = read_mtp(path / "pot.mtp")
    mtp_data.radial_basis.min = 1.5
    atoms.calc = MTP(mtp_data)
    with caplog.at_level(logging.WARNING):
        energy = atoms.get_potential_energy()

    assert "smaller than min_dist" in caplog.text
    assert not np.isclose(energy, energy_ref)


def test_warning_below_min_dist_only_for_new_shortest(
    data_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Warn again only when a neighbor comes closer than any warned before."""
    path = data_path / "fitting/molecules/291/10"
    atoms = read_cfg(path / "out.cfg", index=0)
    mtp_data = read_mtp(path / "pot.mtp")
    mtp_data.radial_basis.min = 1.5
    atoms.calc = MTP(mtp_data)
    with caplog.at_level(logging.WARNING):
        atoms.get_potential_energy()
        atoms.positions *= 1.01
        atoms.get_potential_energy()
        assert caplog.text.count("smaller than min_dist") == 1
        atoms.positions *= 0.9
        atoms.get_potential_energy()
        assert caplog.text.count("smaller than min_dist") == 2
