"""Tests for onsite-energy confinement bounds on ``species_coeffs``.

The highest-order even onsite Chebyshev coefficient ``c_{s, obs-1}`` of each
species is bounded below by ``0`` so that the onsite energy curves upward toward
the moment-domain edges. These tests cover the data-level bound helpers shared by
both the LLS solver and the bounds-consuming optimizers.
"""

import numpy as np

from motep.potentials.mmtp.data import MagMTPData, SymmetricBasisData
from motep.potentials.mtp.data import BasisData, MTPData


def _make_magdata(species_count: int, obs: int) -> MagMTPData:
    data = MagMTPData(
        species_count=species_count,
        radial_funcs_count=1,
        radial_basis=BasisData(type="RBChebyshev", min=2.0, max=5.0, size=8),
        magnetic_basis=SymmetricBasisData(type="BChebyshev", max=3.5, size=2),
        onsite_basis=SymmetricBasisData(type="BChebyshevEven", max=3.5, size=obs),
        alpha_scalar_moments=1,
    )
    data.species_coeffs = np.zeros((species_count, obs))
    return data


def test_magdata_lower_bounds_confines_highest_order() -> None:
    """Only the highest-order onsite coefficient per species is bounded at 0."""
    spc, obs = 3, 3
    data = _make_magdata(spc, obs)
    lower = data.species_coeffs_lower_bounds()
    assert lower.shape == (spc, obs)
    np.testing.assert_array_equal(lower[:, -1], np.zeros(spc))
    assert np.isneginf(lower[:, :-1]).all()


def test_magdata_lower_bounds_obs1_unconstrained() -> None:
    """With ``obs == 1`` the single coefficient is a plain offset (unbounded)."""
    data = _make_magdata(species_count=2, obs=1)
    lower = data.species_coeffs_lower_bounds()
    assert np.isneginf(lower).all()


def test_magdata_get_bounds_matches_flat_order() -> None:
    """``get_bounds`` places the 0 lower bound at flat index ``s*obs + obs-1``."""
    spc, obs = 2, 3
    data = _make_magdata(spc, obs)
    data.optimized = ["species_coeffs"]
    bounds = data.get_bounds()
    assert bounds.shape == (spc * obs, 2)
    confined = {s * obs + (obs - 1) for s in range(spc)}
    for i, (lo, hi) in enumerate(bounds):
        assert hi == np.inf
        assert lo == (0.0 if i in confined else -np.inf)


def test_base_mtpdata_species_unbounded() -> None:
    """Non-magnetic ``MTPData`` keeps ``species_coeffs`` fully unconstrained."""
    data = MTPData(
        species_count=2,
        radial_funcs_count=1,
        radial_basis=BasisData(type="RBChebyshev", min=2.0, max=5.0, size=8),
        alpha_scalar_moments=1,
    )
    data.species_coeffs = np.zeros(2)
    data.optimized = ["species_coeffs"]
    bounds = data.get_bounds()
    assert np.isneginf(bounds[:, 0]).all()
    assert np.isposinf(bounds[:, 1]).all()
