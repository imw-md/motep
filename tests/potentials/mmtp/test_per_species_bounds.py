"""Tests for per-species BasisData min/max in MMTP.

Tests cover:
- BasisData with per-species arrays (construction, validation, helpers)
- I/O roundtrip for per-species array bounds
- Engine equivalence: scalar bounds vs uniform per-species arrays must give
  identical results for both CExt and Numba backends.
"""

import copy
import pathlib

import numpy as np
import pytest

from motep.io.mlip.mtp import read_mmtp, write_mtp
from motep.potentials.mmtp.cext.engine import CExtMagMTPEngine
from motep.potentials.mmtp.data import MagMTPData, SymmetricBasisData
from motep.potentials.mmtp.numba.engine import NumbaMagMTPEngine
from motep.potentials.mtp.data import BasisData

# ---------------------------------------------------------------------------
# BasisData per-species tests
# ---------------------------------------------------------------------------


class TestBasisDataPerSpecies:
    """Tests for BasisData with per-species array min/max."""

    def test_scalar_min_max(self) -> None:
        bd = BasisData(type="BChebyshev", min=-3.5, max=3.5, size=2)
        assert bd.min == pytest.approx(-3.5)
        assert bd.max == pytest.approx(3.5)
        assert not isinstance(bd.min, np.ndarray)

    def test_array_min_max(self) -> None:
        bd = BasisData(
            type="BChebyshev",
            min=np.array([-3.5, -2.0]),
            max=np.array([3.5, 4.0]),
            size=2,
        )
        assert isinstance(bd.min, np.ndarray)
        assert isinstance(bd.max, np.ndarray)

    def test_array_min_ge_max_raises(self) -> None:
        with pytest.raises(ValueError, match="min"):
            BasisData(
                type="BChebyshev",
                min=np.array([-3.5, 5.0]),
                max=np.array([3.5, 4.0]),
                size=2,
            )

    def test_array_equal_min_max_raises(self) -> None:
        with pytest.raises(ValueError, match="min"):
            BasisData(
                type="BChebyshev",
                min=np.array([-3.5, 4.0]),
                max=np.array([3.5, 4.0]),
                size=2,
            )

    def test_array_valid_does_not_raise(self) -> None:
        BasisData(
            type="BChebyshev",
            min=np.array([-3.5, -2.0, -1.0]),
            max=np.array([3.5, 4.0, 5.0]),
            size=2,
        )


# ---------------------------------------------------------------------------
# MagMTPData with per-species bounds
# ---------------------------------------------------------------------------


class TestMagMTPDataPerSpecies:
    """Tests for MagMTPData construction with per-species array bounds."""

    def test_construction_with_array_bounds(self) -> None:
        data = MagMTPData(
            species_count=2,
            radial_funcs_count=1,
            radial_basis=BasisData(type="RBChebyshev", min=2.0, max=5.0, size=8),
            magnetic_basis=BasisData(
                type="BChebyshev",
                min=np.array([-3.5, -2.0]),
                max=np.array([3.5, 4.0]),
                size=2,
            ),
            onsite_basis=BasisData(
                type="BChebyshevEven",
                min=np.array([-3.5, -2.0]),
                max=np.array([3.5, 4.0]),
                size=3,
            ),
            alpha_scalar_moments=1,
        )
        assert isinstance(data.magnetic_basis.min, np.ndarray)
        assert isinstance(data.onsite_basis.min, np.ndarray)
        assert isinstance(data.magnetic_basis.max, np.ndarray)
        assert isinstance(data.onsite_basis.max, np.ndarray)

    def test_initialize_with_array_bounds(self) -> None:
        data = MagMTPData(
            species_count=2,
            radial_funcs_count=1,
            radial_basis=BasisData(type="RBChebyshev", min=2.0, max=5.0, size=8),
            magnetic_basis=BasisData(
                type="BChebyshev",
                min=np.array([-3.5, -2.0]),
                max=np.array([3.5, 4.0]),
                size=2,
            ),
            alpha_scalar_moments=1,
        )
        rng = np.random.default_rng(42)
        data.initialize(rng)
        assert data.radial_coeffs is not None


# ---------------------------------------------------------------------------
# I/O roundtrip
# ---------------------------------------------------------------------------


class TestIOPerSpeciesBounds:
    """Test reading/writing mmtp files with per-species array bounds."""

    def test_roundtrip_scalar(
        self, data_path: pathlib.Path, tmp_path: pathlib.Path
    ) -> None:
        """Scalar bounds survive a write/read roundtrip."""
        mtp_path = data_path / "original/mag/02_onsite.mmtp"
        if not mtp_path.exists():
            pytest.skip(f"Data file {mtp_path} not found")
        data_ref = read_mmtp(mtp_path)
        write_mtp(tmp_path / "out.mmtp", data_ref)
        data = read_mmtp(tmp_path / "out.mmtp")

        assert data.magnetic_basis.min == pytest.approx(data_ref.magnetic_basis.min)
        assert data.magnetic_basis.max == pytest.approx(data_ref.magnetic_basis.max)
        assert data.onsite_basis.min == pytest.approx(data_ref.onsite_basis.min)
        assert data.onsite_basis.max == pytest.approx(data_ref.onsite_basis.max)

    def test_roundtrip_per_species(self, tmp_path: pathlib.Path) -> None:
        """Per-species array bounds survive a write/read roundtrip."""
        data_ref = MagMTPData(
            version="1.1.0",
            potential_name="MTP1m",
            species_count=2,
            radial_funcs_count=1,
            radial_basis=BasisData(type="RBChebyshev", min=2.0, max=5.5, size=8),
            magnetic_basis=SymmetricBasisData(
                type="BChebyshev",
                max=np.array([3.5, 4.0]),
                size=2,
            ),
            onsite_basis=SymmetricBasisData(
                type="BChebyshevEven",
                max=np.array([4.0, 5.0]),
                size=3,
            ),
            alpha_scalar_moments=1,
        )
        rng = np.random.default_rng(42)
        data_ref.initialize(rng)

        write_mtp(tmp_path / "ps.mmtp", data_ref)
        data = read_mmtp(tmp_path / "ps.mmtp")

        assert isinstance(data.magnetic_basis.min, np.ndarray)
        np.testing.assert_allclose(data.magnetic_basis.min, data_ref.magnetic_basis.min)
        np.testing.assert_allclose(data.magnetic_basis.max, data_ref.magnetic_basis.max)
        assert isinstance(data.onsite_basis.min, np.ndarray)
        np.testing.assert_allclose(data.onsite_basis.min, data_ref.onsite_basis.min)
        np.testing.assert_allclose(data.onsite_basis.max, data_ref.onsite_basis.max)

    def test_written_file_contains_braces(self, tmp_path: pathlib.Path) -> None:
        """Per-species bounds are written as ``{v1, v2}`` format."""
        data = MagMTPData(
            version="1.1.0",
            potential_name="MTP1m",
            species_count=2,
            radial_funcs_count=1,
            radial_basis=BasisData(type="RBChebyshev", min=2.0, max=5.5, size=8),
            magnetic_basis=BasisData(
                type="BChebyshev",
                min=np.array([-3.5, -2.0]),
                max=np.array([3.5, 4.0]),
                size=2,
            ),
            alpha_scalar_moments=1,
        )
        rng = np.random.default_rng(0)
        data.initialize(rng)

        out = tmp_path / "braces.mmtp"
        write_mtp(out, data)
        content = out.read_text()
        # The magnetic basis min should be written as an array with braces
        assert "{" in content.split("magnetic_basis_type")[1].split("size")[0]


# ---------------------------------------------------------------------------
# Engine equivalence: scalar vs uniform per-species arrays
# ---------------------------------------------------------------------------


def _run(engine, atoms, mode: str) -> dict:
    if mode == "run":
        return engine.efs(atoms)
    if mode == "train":
        return engine.jac(atoms)
    return engine.jac(atoms, mgrad=True)  # "train_mgrad"


@pytest.mark.parametrize("level", [2, 4])
@pytest.mark.parametrize("mode", ["run", "train", "train_mgrad"])
@pytest.mark.parametrize("use_onsite", [False, True])
@pytest.mark.parametrize(
    "engine_class",
    [CExtMagMTPEngine, NumbaMagMTPEngine],
    ids=["cext", "numba"],
)
def test_scalar_vs_uniform_array_equivalence(
    level: int,
    mode: str,
    use_onsite: bool,
    engine_class,
    data_path: pathlib.Path,
) -> None:
    """Uniform per-species arrays must produce identical results to scalar bounds.

    Loads an existing mmtp file (scalar bounds), computes results, then converts
    the magnetic/onsite basis to uniform arrays and checks the results match.
    """
    path = data_path / "original/mag"
    suffix = "_onsite" if use_onsite else ""
    mtp_path = path / f"{level:02d}{suffix}.mmtp"
    if not mtp_path.exists():
        pytest.skip(f"Data file {mtp_path} not found")

    # --- scalar bounds ---
    mtp_data_scalar = read_mmtp(mtp_path)
    try:
        engine_scalar = engine_class(mtp_data_scalar, mode=mode)
    except NotImplementedError as e:
        pytest.skip(str(e))

    from motep.io.mlip.cfg import read_cfg

    atoms = read_cfg(path / "mag.cfg", index=-1)
    atoms.set_initial_magnetic_moments(atoms.get_magnetic_moments())

    result_scalar = _run(engine_scalar, atoms, mode)

    # --- uniform per-species arrays ---
    mtp_data_array = copy.deepcopy(mtp_data_scalar)
    sc = mtp_data_array.species_count

    mag_max_scalar = float(mtp_data_array.magnetic_basis.max)
    mtp_data_array.magnetic_basis.max = np.full(sc, mag_max_scalar, dtype=np.float64)

    if use_onsite and mtp_data_array.onsite_basis.size > 1:
        ons_max_scalar = float(mtp_data_array.onsite_basis.max)
        mtp_data_array.onsite_basis.max = np.full(sc, ons_max_scalar, dtype=np.float64)

    engine_array = engine_class(mtp_data_array, mode=mode)
    result_array = _run(engine_array, atoms, mode)

    # Results must be identical
    np.testing.assert_allclose(
        result_array["energy"],
        result_scalar["energy"],
        rtol=1e-12,
        atol=1e-14,
        err_msg=f"Energy differs for {engine_class.__name__} level={level} mode={mode}",
    )
    np.testing.assert_allclose(
        result_array["forces"],
        result_scalar["forces"],
        rtol=1e-12,
        atol=1e-14,
        err_msg=f"Forces differ for {engine_class.__name__} level={level} mode={mode}",
    )
    np.testing.assert_allclose(
        result_array["stress"],
        result_scalar["stress"],
        rtol=1e-12,
        atol=1e-14,
        err_msg=f"Stress differs for {engine_class.__name__} level={level} mode={mode}",
    )
    # Plain ``train`` mode has no ``mgrad`` target, so neither engine computes it.
    if mode == "train":
        assert "mgrad" not in result_array
        assert "mgrad" not in result_scalar
    else:
        np.testing.assert_allclose(
            result_array["mgrad"],
            result_scalar["mgrad"],
            rtol=1e-12,
            atol=1e-14,
            err_msg=f"Mgrad differs for {engine_class.__name__} level={level} mode={mode}",
        )


# ---------------------------------------------------------------------------
# Multi-species run with per-species array bounds from fitting data
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "engine_class",
    [CExtMagMTPEngine, NumbaMagMTPEngine],
    ids=["cext", "numba"],
)
@pytest.mark.parametrize("mode", ["run", "train", "train_mgrad"])
def test_multi_species_array_bounds_can_run(
    engine_class,
    mode: str,
    data_path: pathlib.Path,
) -> None:
    """Engine can run with per-species array bounds on a multi-species structure.

    Reads a standard MTP from fitting/crystals/multi/02, promotes it to
    MagMTPData with per-species array magnetic-basis bounds, initializes
    coefficients, and checks that calculate() completes without error.
    """
    mtp_path = data_path / "fitting/crystals/multi/02/pot.mtp"
    cfg_path = data_path / "fitting/crystals/multi/02/out.cfg"
    if not mtp_path.exists():
        pytest.skip(f"Data file {mtp_path} not found")

    from motep.io.mlip.cfg import read_cfg
    from motep.io.mlip.mtp import read_mtp

    base_data = read_mtp(mtp_path)
    mtp_data = MagMTPData.from_base(base_data)

    sc = mtp_data.species_count
    mtp_data.magnetic_basis.type = "BChebyshev"
    mtp_data.magnetic_basis.size = np.int32(2)
    mtp_data.magnetic_basis.max = np.linspace(3.5, 4.0, sc)

    mtp_data.radial_coeffs = None

    rng = np.random.default_rng(0)
    mtp_data.initialize(rng)

    engine = engine_class(mtp_data, mode=mode)

    atoms = read_cfg(cfg_path, index=-1)
    magmoms = np.zeros(len(atoms))
    atoms.set_initial_magnetic_moments(magmoms)

    result = _run(engine, atoms, mode)
    assert "energy" in result


@pytest.mark.parametrize(
    "engine_class",
    [CExtMagMTPEngine, NumbaMagMTPEngine],
    ids=["cext", "numba"],
)
def test_bounds_of_wrong_length_are_rejected(
    engine_class,
    data_path: pathlib.Path,
) -> None:
    """Per-species bounds must have one entry per species."""
    from motep.io.mlip.cfg import read_cfg
    from motep.io.mlip.mtp import read_mtp

    path = data_path / "fitting/crystals/multi/02"
    mtp_data = MagMTPData.from_base(read_mtp(path / "pot.mtp"))
    mtp_data.magnetic_basis.type = "BChebyshev"
    mtp_data.magnetic_basis.size = np.int32(2)
    mtp_data.magnetic_basis.max = np.full(mtp_data.species_count - 1, 3.5)
    mtp_data.radial_coeffs = None
    mtp_data.initialize(np.random.default_rng(0))
    atoms = read_cfg(path / "out.cfg", index=-1)
    atoms.set_initial_magnetic_moments(np.zeros(len(atoms)))
    with pytest.raises(ValueError):  # noqa: PT011
        engine_class(mtp_data, mode="run").efs(atoms)


# ---------------------------------------------------------------------------
# relax_magnetic_moments with per-species array bounds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "engine_class",
    [CExtMagMTPEngine, NumbaMagMTPEngine],
    ids=["cext", "numba"],
)
def test_relax_magnetic_moments_per_species_bounds(
    engine_class,
    data_path: pathlib.Path,
) -> None:
    """relax_magnetic_moments must not raise when magnetic_basis.max is a per-species array.

    Regression test for ValueError: could not broadcast input array from
    shape (n_species,) into shape (n_atoms,) in np.full() inside
    MagEngineBase.relax_magnetic_moments.
    """
    mtp_path = data_path / "fitting/crystals/multi/02/pot.mtp"
    cfg_path = data_path / "fitting/crystals/multi/02/out.cfg"
    if not mtp_path.exists():
        pytest.skip(f"Data file {mtp_path} not found")

    from motep.io.mlip.cfg import read_cfg
    from motep.io.mlip.mtp import read_mtp

    base_data = read_mtp(mtp_path)
    mtp_data = MagMTPData.from_base(base_data)

    sc = mtp_data.species_count
    mtp_data.magnetic_basis.type = "BChebyshev"
    mtp_data.magnetic_basis.size = np.int32(2)
    # Per-species bounds with different values per species for testing.
    mtp_data.magnetic_basis.max = np.linspace(3.5, 4.0, sc)

    mtp_data.radial_coeffs = None
    rng = np.random.default_rng(0)
    mtp_data.initialize(rng)

    engine = engine_class(mtp_data, mode="run")

    atoms = read_cfg(cfg_path, index=-1)
    atoms.set_initial_magnetic_moments(np.zeros(len(atoms)))

    result = engine.relax_magnetic_moments(atoms)
    assert "magmoms" in result
    assert len(result["magmoms"]) == len(atoms)
