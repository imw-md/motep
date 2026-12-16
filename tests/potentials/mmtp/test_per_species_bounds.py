"""Tests for per-species magnetic basis bounds."""

import pathlib

import numpy as np
import pytest
from ase import Atoms

from motep.io.mlip.cfg import read_cfg
from motep.io.mlip.mtp import read_mmtp, read_mtp, write_mtp
from motep.potentials.mmtp.base import MagEngineBase
from motep.potentials.mmtp.cext.engine import CExtMagMTPEngine
from motep.potentials.mmtp.data import MagMTPData
from motep.potentials.mmtp.numba.engine import NumbaMagMTPEngine

engines = pytest.mark.parametrize(
    "engine_class",
    [CExtMagMTPEngine, NumbaMagMTPEngine],
    ids=["cext", "numba"],
)


def _run(engine: MagEngineBase, atoms: Atoms, mode: str) -> dict:
    if mode == "run":
        return engine.efs(atoms)
    return engine.jac(atoms, mgrad=mode == "train_mgrad")


def _multi_species(
    data_path: pathlib.Path,
    n_missing: int = 0,
) -> tuple[MagMTPData, Atoms]:
    """Multi-species potential with a different magnetic ``max`` per species."""
    path = data_path / "fitting/crystals/multi/02"
    mtp_data = MagMTPData.from_base(read_mtp(path / "pot.mtp"))
    mtp_data.magnetic_basis.type = "BChebyshev"
    mtp_data.magnetic_basis.size = 2
    mtp_data.magnetic_basis.max = np.linspace(
        3.5,
        4.0,
        mtp_data.species_count - n_missing,
    )
    mtp_data.radial_coeffs = None
    mtp_data.initialize(np.random.default_rng(0))
    atoms = read_cfg(path / "out.cfg", index=-1)
    atoms.set_initial_magnetic_moments(np.zeros(len(atoms)))
    return mtp_data, atoms


@pytest.mark.parametrize("level", [2, 4])
@pytest.mark.parametrize("mode", ["run", "train", "train_mgrad"])
@pytest.mark.parametrize("use_onsite", [False, True])
@engines
def test_uniform_array_bounds_match_scalar(
    level: int,
    mode: str,
    use_onsite: bool,
    engine_class: type[MagEngineBase],
    data_path: pathlib.Path,
) -> None:
    """Bounds repeated per species give the same results as scalar bounds."""
    path = data_path / "original/mag"
    mtp_path = path / f"{level:02d}{'_onsite' if use_onsite else ''}.mmtp"
    scalar = read_mmtp(mtp_path)
    array = read_mmtp(mtp_path)
    spc = array.species_count
    array.magnetic_basis.max = np.full(spc, array.magnetic_basis.max)
    if array.onsite_basis.size > 1:
        array.onsite_basis.max = np.full(spc, array.onsite_basis.max)

    atoms = read_cfg(path / "mag.cfg", index=-1)
    atoms.set_initial_magnetic_moments(atoms.get_magnetic_moments())
    ref = _run(engine_class(scalar, mode=mode), atoms, mode)
    res = _run(engine_class(array, mode=mode), atoms, mode)

    assert res.keys() == ref.keys()
    for key, value in ref.items():
        np.testing.assert_allclose(res[key], value, rtol=1e-12, atol=1e-14, err_msg=key)


@pytest.mark.parametrize("mode", ["run", "train", "train_mgrad"])
@engines
def test_different_bounds_per_species(
    engine_class: type[MagEngineBase],
    mode: str,
    data_path: pathlib.Path,
) -> None:
    """Engines run with a different magnetic ``max`` per species."""
    mtp_data, atoms = _multi_species(data_path)
    result = _run(engine_class(mtp_data, mode=mode), atoms, mode)
    assert np.isfinite(result["energy"])


@engines
def test_bounds_of_wrong_length_are_rejected(
    engine_class: type[MagEngineBase],
    data_path: pathlib.Path,
) -> None:
    """Per-species bounds must have one entry per species."""
    mtp_data, atoms = _multi_species(data_path, n_missing=1)
    with pytest.raises(ValueError):  # noqa: PT011
        engine_class(mtp_data, mode="run").efs(atoms)


@engines
def test_relax_magnetic_moments_with_per_species_bounds(
    engine_class: type[MagEngineBase],
    data_path: pathlib.Path,
) -> None:
    """Moment relaxation accepts a per-species magnetic ``max``."""
    mtp_data, atoms = _multi_species(data_path)
    result = engine_class(mtp_data, mode="run").relax_magnetic_moments(atoms)
    assert len(result["magmoms"]) == len(atoms)


def test_per_species_bounds_roundtrip(
    data_path: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """Per-species magnetic and onsite bounds survive writing and reading."""
    mtp_data, _ = _multi_species(data_path)
    mtp_data.onsite_basis.size = 3
    mtp_data.onsite_basis.max = mtp_data.magnetic_basis.max + 1.0
    mtp_data.species_coeffs = np.zeros((mtp_data.species_count, 3))
    write_mtp(tmp_path / "pot.mmtp", mtp_data)
    back = read_mmtp(tmp_path / "pot.mmtp")
    np.testing.assert_allclose(back.magnetic_basis.max, mtp_data.magnetic_basis.max)
    np.testing.assert_allclose(back.onsite_basis.max, mtp_data.onsite_basis.max)
