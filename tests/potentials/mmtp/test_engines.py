"""Tests for Magnetic MTP (MMTP) implementations.

Tests to ensure that cext and numba implementations produce consistent results
for energies, forces, stress, and magnetic gradients.
"""

import logging
import pathlib

import numpy as np
import pytest

from motep.io.mlip.cfg import read_cfg
from motep.io.mlip.mtp import read_mmtp
from motep.potentials.mmtp.base import MagEngineBase
from motep.potentials.mmtp.cext.engine import CExtMagMTPEngine

try:
    from motep.potentials.mmtp.numba.engine import NumbaMagMTPEngine

    _numba_available = True
except ImportError:
    NumbaMagMTPEngine = None  # type: ignore[assignment,misc]
    _numba_available = False

def _evaluate(engine: MagEngineBase, atoms, magmoms=None) -> dict:
    if "train" in engine.mode:
        return engine.jac(atoms, magmoms, mgrad=engine.mode == "train_mgrad")
    return engine.efs(atoms, magmoms)


_numba_mag_param = pytest.param(
    NumbaMagMTPEngine,
    marks=pytest.mark.skipif(not _numba_available, reason="numba not available"),
)


@pytest.fixture
def mag_engine_and_atoms(data_path: pathlib.Path):
    if not _numba_available:
        pytest.skip("numba not available")
    path = data_path / "original/mag"
    mtp_path = path / "02.mmtp"
    if not mtp_path.exists():
        pytest.skip(f"Data file {mtp_path} not found")
    mtp_data = read_mmtp(mtp_path)
    engine = NumbaMagMTPEngine(mtp_data)
    atoms = read_cfg(path / "mag.cfg", index=-1)
    atoms.set_initial_magnetic_moments(atoms.get_magnetic_moments())
    return engine, atoms


class TestCollinearMagmoms:
    def test_2d_all_zero_columns_accepted(self, mag_engine_and_atoms) -> None:
        engine, atoms = mag_engine_and_atoms
        magmoms_2d = np.zeros((len(atoms), 3))
        result = _evaluate(engine, atoms, magmoms=magmoms_2d)
        assert "energy" in result

    def test_2d_noncollinear_raises(self, mag_engine_and_atoms) -> None:
        engine, atoms = mag_engine_and_atoms
        magmoms_2d = np.zeros((len(atoms), 3))
        magmoms_2d[:, 0] = 1.0
        magmoms_2d[:, 2] = 1.0
        with pytest.raises(ValueError, match="Non-collinear"):
            _evaluate(engine, atoms, magmoms=magmoms_2d)


def test_warning_if_magmoms_outside_magnetic_basis(
    data_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Warn once per new extreme, counted anew after the magnetic basis changes."""
    path = data_path / "original/mag"
    mtp_data = read_mmtp(path / "02.mmtp")
    engine = CExtMagMTPEngine(mtp_data)
    atoms = read_cfg(path / "mag.cfg", index=-1)
    hi = float(np.max(mtp_data.magnetic_basis.max))
    magmoms = np.zeros(len(atoms))
    with caplog.at_level(logging.WARNING):
        engine.efs(atoms, magmoms)
        assert "outside the magnetic basis" not in caplog.text
        magmoms[0] = 1.5 * hi
        engine.efs(atoms, magmoms)
        engine.efs(atoms, magmoms)
        assert caplog.text.count("outside the magnetic basis") == 1
        magmoms[0] = 2.0 * hi
        engine.efs(atoms, magmoms)
        assert caplog.text.count("outside the magnetic basis") == 2
        engine.mtp_data.magnetic_basis.max = 1.8 * hi
        engine.efs(atoms, magmoms)
        assert caplog.text.count("outside the magnetic basis") == 3


@pytest.mark.parametrize("alias", ["Chebyshev", "RBAnyMagn"])
@pytest.mark.parametrize("engine_class", [CExtMagMTPEngine, _numba_mag_param])
def test_basis_type_aliases(
    alias: str,
    engine_class: type[MagEngineBase],
    data_path: pathlib.Path,
) -> None:
    """Other names of the ``BChebyshev`` basis give the same energy."""
    path = data_path / "original/mag"
    atoms = read_cfg(path / "mag.cfg", index=-1)
    mtp_data = read_mmtp(path / "04.mmtp")
    mtp_data.magnetic_basis.type = "BChebyshev"
    ref = engine_class(mtp_data).efs(atoms)["energy"]
    mtp_data.magnetic_basis.type = alias
    assert engine_class(mtp_data).efs(atoms)["energy"] == pytest.approx(ref, rel=1e-14)


@pytest.mark.parametrize("level", [2, 4, 6, 8, 10])
@pytest.mark.parametrize("mode", ["run", "train", "train_mgrad"])
@pytest.mark.parametrize("basis_type", ["BChebyshev", "BChebyshevEven"])
@pytest.mark.parametrize("engine_class", [CExtMagMTPEngine])
@pytest.mark.parametrize("use_onsite", [False, True])
def test_mmtp_energies_forces_stress(
    level: int,
    mode: str,
    basis_type: str,
    engine_class: type[MagEngineBase],
    use_onsite: bool,
    data_path: pathlib.Path,
) -> None:
    """Test that cext and numba implementations produce identical energies, forces, and stress.

    This test loads a magnetic MTP model at the specified level and compares
    the results from the C extension and Numba implementations.
    """
    path = data_path / "original/mag"
    suffix = "_onsite" if use_onsite else ""
    mtp_path = path / f"{level:02d}{suffix}.mmtp"
    if not mtp_path.exists():
        pytest.skip(f"Data file {mtp_path} not found")

    mtp_data = read_mmtp(mtp_path)
    mtp_data.magnetic_basis.type = basis_type

    # Create engines with both implementations
    engine = engine_class(mtp_data, mode=mode)

    if not _numba_available:
        pytest.skip("numba not available")

    ref_engine = NumbaMagMTPEngine(mtp_data, mode=mode)

    atoms = read_cfg(path / "mag.cfg", index=-1)
    atoms.set_initial_magnetic_moments(atoms.get_magnetic_moments())

    # Calculate with both engines
    result = _evaluate(engine, atoms)
    ref_result = _evaluate(ref_engine, atoms)

    # Compare energies
    np.testing.assert_allclose(
        result["energy"],
        ref_result["energy"],
        rtol=1e-10,
        atol=1e-12,
        err_msg=f"Energies differ at level {level}, mode {mode}, engine {engine_class}",
    )

    # Compare forces
    np.testing.assert_allclose(
        result["forces"],
        ref_result["forces"],
        rtol=1e-10,
        atol=1e-12,
        err_msg=f"Forces differ at level {level}, mode {mode}, engine {engine_class}",
    )

    # Compare stress
    np.testing.assert_allclose(
        result["stress"],
        ref_result["stress"],
        rtol=1e-10,
        atol=1e-12,
        err_msg=f"Stress differs at level {level}, mode {mode}, engine {engine_class}",
    )

    # Plain ``train`` mode does not compute ``mgrad``.
    if mode == "train":
        assert "mgrad" not in result
        assert "mgrad" not in ref_result
    else:
        np.testing.assert_allclose(
            result["mgrad"],
            ref_result["mgrad"],
            rtol=1e-10,
            atol=1e-12,
            err_msg=f"Mgrad differs at level {level}, mode {mode}, engine {engine_class}",
        )


@pytest.mark.parametrize("level", [2, 4, 6, 8, 10])
@pytest.mark.parametrize("mode", ["run", "train_mgrad"])
@pytest.mark.parametrize("engine_class", [CExtMagMTPEngine, _numba_mag_param])
@pytest.mark.parametrize("basis_type", ["BChebyshev", "BChebyshevEven"])
@pytest.mark.parametrize("use_onsite", [False, True])
def test_mgrad(
    engine_class: type[MagEngineBase],
    level: int,
    mode: str,
    basis_type: str,
    use_onsite: bool,
    data_path: pathlib.Path,
) -> None:
    """Test if magnetic gradients are consistent with finite-difference values."""
    path = data_path / "original/mag"
    suffix = "_onsite" if use_onsite else ""
    mtp_path = path / f"{level:02d}{suffix}.mmtp"
    if not mtp_path.exists():
        pytest.skip(f"Data file {mtp_path} not found")

    mtp_data = read_mmtp(mtp_path)
    mtp_data.magnetic_basis.type = basis_type

    engine = engine_class(mtp_data, mode=mode)

    atoms_ref = read_cfg(path / "mag.cfg", index=-1)
    atoms_ref.set_initial_magnetic_moments(atoms_ref.get_magnetic_moments())

    mag_grad_ref = _evaluate(engine, atoms_ref)["mgrad"]

    dx = 1e-6

    atoms = atoms_ref.copy()
    atoms.arrays["initial_magmoms"][0] += dx
    ep = _evaluate(engine, atoms)["energy"]

    atoms = atoms_ref.copy()
    atoms.arrays["initial_magmoms"][0] -= dx
    em = _evaluate(engine, atoms)["energy"]

    t = +1.0 * (ep - em) / (2.0 * dx)

    assert mag_grad_ref[0] == pytest.approx(t, abs=1e-4)


@pytest.mark.parametrize("level", [2, 4, 6, 8, 10])
@pytest.mark.parametrize("engine_class", [CExtMagMTPEngine, _numba_mag_param])
@pytest.mark.parametrize("basis_type", ["BChebyshev", "BChebyshevEven"])
@pytest.mark.parametrize("use_onsite", [False, True])
def test_forces(
    engine_class: type[MagEngineBase],
    level: int,
    basis_type: str,
    use_onsite: bool,
    data_path: pathlib.Path,
) -> None:
    """Test if MMTP forces are consistent with finite-difference values."""
    path = data_path / "original/mag"
    suffix = "_onsite" if use_onsite else ""
    mtp_path = path / f"{level:02d}{suffix}.mmtp"
    if not mtp_path.exists():
        pytest.skip(f"Data file {mtp_path} not found")

    mtp_data = read_mmtp(mtp_path)
    mtp_data.magnetic_basis.type = basis_type

    engine = engine_class(mtp_data)

    atoms_ref = read_cfg(path / "mag.cfg", index=-1)
    atoms_ref.set_initial_magnetic_moments(atoms_ref.get_magnetic_moments())

    forces_ref = _evaluate(engine, atoms_ref)["forces"]

    dx = 1e-6

    atoms = atoms_ref.copy()
    atoms.positions[0, 0] += dx
    ep = _evaluate(engine, atoms)["energy"]

    atoms = atoms_ref.copy()
    atoms.positions[0, 0] -= dx
    em = _evaluate(engine, atoms)["energy"]

    f = -1.0 * (ep - em) / (2.0 * dx)

    assert forces_ref[0, 0] == pytest.approx(f, abs=1e-4)


@pytest.mark.parametrize("level", [2, 4, 6, 8, 10])
@pytest.mark.parametrize("engine_class", [CExtMagMTPEngine, _numba_mag_param])
@pytest.mark.parametrize("basis_type", ["BChebyshev", "BChebyshevEven"])
@pytest.mark.parametrize("use_onsite", [False, True])
def test_stress(
    engine_class: type[MagEngineBase],
    level: int,
    basis_type: str,
    use_onsite: bool,
    data_path: pathlib.Path,
) -> None:
    """Test if MMTP stresses are consistent with finite-difference values."""
    path = data_path / "original/mag"
    suffix = "_onsite" if use_onsite else ""
    mtp_path = path / f"{level:02d}{suffix}.mmtp"
    if not mtp_path.exists():
        pytest.skip(f"Data file {mtp_path} not found")

    mtp_data = read_mmtp(mtp_path)
    mtp_data.magnetic_basis.type = basis_type

    mtp = engine_class(mtp_data)

    atoms_ref = read_cfg(path / "mag.cfg", index=-1)
    magmoms = atoms_ref.get_magnetic_moments().copy()
    atoms_ref.set_initial_magnetic_moments(magmoms)

    stress_ref = _evaluate(mtp, atoms_ref)["stress"]

    stress = np.zeros((3, 3), dtype=float)
    eps = 1e-6
    cell = atoms_ref.cell.copy()
    volume = atoms_ref.get_volume()
    for i in range(3):
        x = np.eye(3)
        x[i, i] = 1.0 + eps
        atoms = atoms_ref.copy()
        atoms.set_cell(cell @ x, scale_atoms=True)
        atoms.set_initial_magnetic_moments(magmoms)
        eplus = _evaluate(mtp, atoms)["energy"]

        x[i, i] = 1.0 - eps
        atoms = atoms_ref.copy()
        atoms.set_cell(cell @ x, scale_atoms=True)
        atoms.set_initial_magnetic_moments(magmoms)
        eminus = _evaluate(mtp, atoms)["energy"]

        stress[i, i] = (eplus - eminus) / (2.0 * eps * volume)
        x[i, i] = 1.0

        j = i - 2
        x[i, j] = x[j, i] = +0.5 * eps
        atoms = atoms_ref.copy()
        atoms.set_cell(cell @ x, scale_atoms=True)
        atoms.set_initial_magnetic_moments(magmoms)
        eplus = _evaluate(mtp, atoms)["energy"]

        x[i, j] = x[j, i] = -0.5 * eps
        atoms = atoms_ref.copy()
        atoms.set_cell(cell @ x, scale_atoms=True)
        atoms.set_initial_magnetic_moments(magmoms)
        eminus = _evaluate(mtp, atoms)["energy"]

        stress[i, j] = stress[j, i] = (eplus - eminus) / (2 * eps * volume)

    stress = stress.ravel()[[0, 4, 8, 5, 2, 1]]
    np.testing.assert_allclose(stress, stress_ref, rtol=0.0, atol=1e-4)


@pytest.mark.parametrize("level", [2, 4, 6, 8, 10])
@pytest.mark.parametrize("mode", ["run", "train", "train_mgrad"])
def test_basis_data(
    mode: str,
    level: int,
    data_path: pathlib.Path,
) -> None:
    """Test that CExtMagMTPEngine basis data matches NumbaMagMTPEngine (reference)."""
    if not _numba_available:
        pytest.skip("numba not available")
    path = data_path / "original/mag"
    mtp_path = path / f"{level:02d}.mmtp"
    if not mtp_path.exists():
        pytest.skip(f"Data file {mtp_path} not found")

    mtp_data = read_mmtp(mtp_path)

    ref = NumbaMagMTPEngine(mtp_data, mode=mode)
    mtp = CExtMagMTPEngine(mtp_data, mode=mode)

    atoms = read_cfg(path / "mag.cfg", index=-1)
    atoms.set_initial_magnetic_moments(atoms.get_magnetic_moments())

    _evaluate(ref, atoms)
    _evaluate(mtp, atoms)

    mbd = mtp.mbd
    mbd_ref = ref.mbd
    np.testing.assert_allclose(mbd.vatoms, mbd_ref.vatoms, rtol=0.0, atol=1e-6)

    if "train" in mode:
        np.testing.assert_allclose(mbd.dbdris, mbd_ref.dbdris, rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(mbd.dbdeps, mbd_ref.dbdeps, rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(mbd.dedcs, mbd_ref.dedcs, rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(mbd.dgdcs, mbd_ref.dgdcs, rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(mbd.dsdcs, mbd_ref.dsdcs, rtol=0.0, atol=1e-6)

        rbd = mtp.rbd
        rbd_ref = ref.rbd
        np.testing.assert_allclose(rbd.values, rbd_ref.values, rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(rbd.dqdris, rbd_ref.dqdris, rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(rbd.dqdeps, rbd_ref.dqdeps, rtol=0.0, atol=1e-6)

    if mode == "train_mgrad":
        np.testing.assert_allclose(mbd.dbdmis, mbd_ref.dbdmis, rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(mbd.dgmdcs, mbd_ref.dgmdcs, rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(rbd.dqdmis, rbd_ref.dqdmis, rtol=0.0, atol=1e-6)
