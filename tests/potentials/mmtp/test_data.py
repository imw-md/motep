"""Unit tests for MagMTPData."""

import copy

import numpy as np
import pytest

from motep.potentials.mmtp.data import MagMTPData, SymmetricBasisData
from motep.potentials.mtp.data import BasisData, MTPData


def test_symmetric_basis_min_mirrors_max() -> None:
    """``min`` is ``-max``, for scalars, arrays and later assignments."""
    s = SymmetricBasisData(type="B", max=3.5, size=2)
    assert s.min == pytest.approx(-3.5)
    s.max = [2.0, 4.0]
    np.testing.assert_array_equal(s.min, [-2.0, -4.0])
    assert np.isnan(SymmetricBasisData(size=1).min)


def test_symmetric_basis_min_cannot_be_set() -> None:
    with pytest.raises(TypeError):
        SymmetricBasisData(min=-3.5, max=3.5, size=2)  # type: ignore[call-arg]
    s = SymmetricBasisData(type="B", max=3.5, size=2)
    with pytest.raises(AttributeError):
        s.min = -5.0  # type: ignore[misc]


@pytest.mark.parametrize(
    ("onsite", "max_", "type_"),
    [
        (SymmetricBasisData(size=2), 4.0, "BChebyshevEven"),
        (SymmetricBasisData(size=1), np.nan, "BChebyshevEven"),
        (SymmetricBasisData(type="BChebyshev", max=2.0, size=2), 2.0, "BChebyshev"),
    ],
)
def test_onsite_basis_defaults(
    onsite: SymmetricBasisData,
    max_: float,
    type_: str,
) -> None:
    """An unset onsite ``max`` follows the magnetic basis when ``size > 1``.

    An unset onsite type is ``BChebyshevEven``. Explicit values are kept.
    """
    magnetic = SymmetricBasisData(type="BChebyshev", max=4.0, size=3)
    data = MagMTPData(magnetic_basis=magnetic, onsite_basis=onsite)
    np.testing.assert_equal(data.onsite_basis.max, max_)
    assert data.onsite_basis.type == type_


def _make_mag_mtp_data(
    species_count: int = 2,
    rfc: int = 4,
    rbs: int = 8,
    mbs: int = 2,
    asm: int = 10,
) -> MagMTPData:
    return MagMTPData(
        species_count=species_count,
        radial_funcs_count=rfc,
        radial_basis=BasisData(type="RBChebyshev", min=2.0, max=5.0, size=rbs),
        magnetic_basis=SymmetricBasisData(type="BChebyshev", max=3.5, size=mbs),
        alpha_scalar_moments=asm,
    )


class TestMagMTPDataInitialize:
    def test_shapes(self) -> None:
        spc, rfc, rbs, mbs, asm = 2, 4, 8, 2, 10
        data = _make_mag_mtp_data(spc, rfc, rbs, mbs, asm)
        rng = np.random.default_rng(0)
        data.initialize(rng)

        assert data.species_coeffs.shape == (spc, 1)
        assert data.moment_coeffs.shape == (asm,)
        assert data.radial_coeffs.shape == (spc, spc, rfc, rbs, mbs, mbs)

    def test_idempotent(self) -> None:
        """Calling initialize twice must not overwrite existing coefficients."""
        data = _make_mag_mtp_data()
        rng = np.random.default_rng(2)
        data.initialize(rng)
        sc_before = data.species_coeffs.copy()
        data.initialize(rng)
        np.testing.assert_array_equal(data.species_coeffs, sc_before)


def test_parameter_layout_covers_magnetic_radial_block() -> None:
    """Slices, bounds and parameters agree, and the setter round-trips."""
    data = _make_mag_mtp_data()
    data.initialize(np.random.default_rng(0))
    data.optimized = ["scaling", "moment_coeffs", "species_coeffs", "radial_coeffs"]
    params = data.parameters
    assert data.number_of_parameters_optimized == params.size
    assert len(data.get_bounds()) == params.size
    data.parameters = params + 1.0
    np.testing.assert_allclose(data.parameters, params + 1.0)


def test_basis_state_tracks_onsite_range() -> None:
    """Changing the onsite range changes the snapshot; a size-one basis is ignored."""
    rb = BasisData(type="RBChebyshev", min=2.0, max=5.0, size=8)
    mb = SymmetricBasisData(type="BChebyshev", max=np.float64(4.0), size=3)
    data = MagMTPData(
        radial_basis=rb,
        magnetic_basis=mb,
        onsite_basis=SymmetricBasisData(size=3),
    )
    before = data.basis_state()
    data.onsite_basis.max = np.float64(2.0)
    assert not MagMTPData.basis_state_equal(before, data.basis_state())
    single = MagMTPData(radial_basis=rb, magnetic_basis=mb)
    assert MagMTPData.basis_state_equal(single.basis_state(), single.basis_state())


class TestMagMTPDataFromBase:
    def test_returns_mag_mtp_data(self) -> None:
        base = MTPData(species_count=2, radial_funcs_count=4, alpha_scalar_moments=10)
        result = MagMTPData.from_base(base)
        assert isinstance(result, MagMTPData)

    def test_preserves_base_fields(self) -> None:
        base = MTPData(
            species_count=3,
            radial_funcs_count=6,
            alpha_scalar_moments=15,
            scaling=2.5,
        )
        result = MagMTPData.from_base(base)
        assert result.species_count == base.species_count
        assert result.radial_funcs_count == base.radial_funcs_count
        assert result.alpha_scalar_moments == base.alpha_scalar_moments
        assert result.scaling == base.scaling

    def test_has_magnetic_basis(self) -> None:
        base = MTPData()
        result = MagMTPData.from_base(base)
        assert isinstance(result.magnetic_basis, SymmetricBasisData)


class TestMagMTPDataParameters:
    def test_roundtrip(self) -> None:
        data = _make_mag_mtp_data()
        rng = np.random.default_rng(3)
        data.initialize(rng)
        params = data.parameters.copy()
        data2 = copy.deepcopy(data)
        data2.parameters = params
        np.testing.assert_array_equal(data2.parameters, params)

    def test_length_matches_number_of_parameters(self) -> None:
        data = _make_mag_mtp_data()
        rng = np.random.default_rng(4)
        data.initialize(rng)
        assert len(data.parameters) == data.number_of_parameters_optimized

    def test_number_of_parameters_formula(self) -> None:
        spc, rfc, rbs, mbs, asm = 2, 4, 8, 2, 10
        data = _make_mag_mtp_data(spc, rfc, rbs, mbs, asm)
        rng = np.random.default_rng(5)
        data.initialize(rng)
        nrb = rbs * mbs**2
        expected = asm + spc + spc * spc * rfc * nrb
        assert data.number_of_parameters_optimized == expected
