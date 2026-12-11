"""Tests for upconverter.py."""

import copy
from pathlib import Path

import numpy as np
import pytest

from motep.io.mlip.cfg import read_cfg
from motep.io.mlip.mtp import read_mmtp, read_mtp
from motep.potentials.mmtp.data import SymmetricBasisData
from motep.potentials.mtp.numba.engine import NumbaMTPEngine
from motep.upconvert.upconverter import upconvert

try:
    from motep.potentials.mmtp.numba.engine import NumbaMagMTPEngine

    _numba_available = True
except ImportError:
    NumbaMagMTPEngine = None  # type: ignore[assignment,misc]
    _numba_available = False

_levels = [[i, j] for i in range(2, 22, 2) for j in range(i, 22, 2)]
_mag_levels = [[i, j] for i in range(2, 24, 2) for j in range(i, 24, 2)]


@pytest.mark.parametrize(("src_level", "dst_level"), _levels)
def test_upconvert(src_level: int, dst_level: int, data_path: Path) -> None:
    """Test `upconvert`."""
    src_path = data_path / f"fitting/crystals/cubic/{src_level:02d}"
    dst_path = data_path / f"fitting/crystals/cubic/{dst_level:02d}"
    src_dat = read_mtp(src_path / "pot.mtp")
    dst_dat = read_mtp(dst_path / "pot.mtp")
    upconvert(src_dat, dst_dat)
    src_mtp = NumbaMTPEngine(src_dat, mode="run")
    dst_mtp = NumbaMTPEngine(dst_dat, mode="run")
    atoms = read_cfg(src_path / "out.cfg")
    src_energy = src_mtp.efs(atoms)["energy"]
    dst_energy = dst_mtp.efs(atoms)["energy"]
    assert dst_energy == pytest.approx(src_energy)


@pytest.mark.skipif(not _numba_available, reason="numba not available")
@pytest.mark.parametrize("basis_type", ["BChebyshev", "BChebyshevEven", "ChebyshevEven"])
def test_upconvert_mag_growing_mbs(basis_type: str, data_path: Path) -> None:
    """Energy is preserved when only mbs grows (mbs=2 -> mbs=3)."""
    mag_path = data_path / "original/mag"
    src_dat = read_mmtp(mag_path / "02.mmtp")
    src_dat.magnetic_basis = SymmetricBasisData(
        type=basis_type, max=src_dat.magnetic_basis.max, size=np.int32(2)
    )

    dst_dat = copy.deepcopy(src_dat)
    dst_dat.magnetic_basis = SymmetricBasisData(
        type=basis_type, max=src_dat.magnetic_basis.max, size=np.int32(3)
    )
    spc = src_dat.species_count
    rfc = src_dat.radial_funcs_count
    rbs = src_dat.radial_basis.size
    dst_dat.radial_coeffs = np.zeros((spc, spc, rfc, rbs, 3, 3))

    upconvert(src_dat, dst_dat)

    src_mtp = NumbaMagMTPEngine(src_dat, mode="run")
    dst_mtp = NumbaMagMTPEngine(dst_dat, mode="run")
    atoms = read_cfg(mag_path / "mag.cfg", index=-1)
    assert dst_mtp.efs(atoms)["energy"] == pytest.approx(
        src_mtp.efs(atoms)["energy"]
    )


@pytest.mark.skipif(not _numba_available, reason="numba not available")
@pytest.mark.parametrize(("src_level", "dst_level"), _mag_levels)
def test_upconvert_mag(src_level: int, dst_level: int, data_path: Path) -> None:
    """Test `upconvert` for magnetic MTPs."""
    mag_path = data_path / "original/mag"
    src_dat = read_mmtp(mag_path / f"{src_level:02d}.mmtp")
    dst_dat = read_mmtp(mag_path / f"{dst_level:02d}.mmtp")
    upconvert(src_dat, dst_dat)
    src_mtp = NumbaMagMTPEngine(src_dat, mode="run")
    dst_mtp = NumbaMagMTPEngine(dst_dat, mode="run")
    atoms = read_cfg(mag_path / "mag.cfg", index=-1)
    src_energy = src_mtp.efs(atoms)["energy"]
    dst_energy = dst_mtp.efs(atoms)["energy"]
    assert dst_energy == pytest.approx(src_energy)


@pytest.mark.skipif(not _numba_available, reason="numba not available")
def test_upconvert_grows_onsite_basis(data_path: Path) -> None:
    """An onsite expansion is kept when the template has a size-one onsite basis."""
    mag_path = data_path / "original/mag"
    src_dat = read_mmtp(mag_path / "04_onsite.mmtp")
    dst_dat = read_mmtp(mag_path / "06.mmtp")
    upconvert(src_dat, dst_dat)
    assert dst_dat.onsite_basis.size == src_dat.onsite_basis.size
    atoms = read_cfg(mag_path / "mag.cfg", index=-1)
    src_energy = NumbaMagMTPEngine(src_dat, mode="run").efs(atoms)["energy"]
    dst_energy = NumbaMagMTPEngine(dst_dat, mode="run").efs(atoms)["energy"]
    assert dst_energy == pytest.approx(src_energy)


def test_upconvert_keeps_onsite_range_of_template(data_path: Path) -> None:
    """A source without onsite expansion leaves the template's onsite range."""
    mag_path = data_path / "original/mag"
    dst_dat = read_mmtp(mag_path / "06_onsite.mmtp")
    expected = dst_dat.onsite_basis.max
    upconvert(read_mmtp(mag_path / "04.mmtp"), dst_dat)
    np.testing.assert_array_equal(dst_dat.onsite_basis.max, expected)


def test_upconvert_extends_per_species_bounds(data_path: Path) -> None:
    """Per-species bounds get an entry for each added species, from the template."""
    mag_path = data_path / "original/mag"
    src_dat = read_mmtp(mag_path / "02.mmtp")
    src_dat.magnetic_basis.max = np.array([3.0])
    dst_dat = read_mmtp(mag_path / "02.mmtp")
    dst_dat.species_count = 2
    upconvert(src_dat, dst_dat)
    np.testing.assert_array_equal(dst_dat.magnetic_basis.max, [3.0, 3.5])
