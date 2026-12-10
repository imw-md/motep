"""Tests for :class:`RescaleOptimizer` and unit-norm initialization."""

import pathlib

import numpy as np
import pytest

from motep.calculator import MTP
from motep.io.mlip.cfg import read_cfg
from motep.io.mlip.mtp import read_mtp
from motep.optimizers.rescale import RescaleOptimizer
from motep.potentials.mtp.data import BasisData, MTPData


def _per_mu_rms(radial_coeffs: np.ndarray) -> np.ndarray:
    """RMS norm over species pairs for each ``mu`` block."""
    spc, _, rfc = radial_coeffs.shape[:3]
    flat = radial_coeffs.reshape(spc, spc, rfc, -1)
    return np.array([np.linalg.norm(flat[:, :, mu, :]) / spc for mu in range(rfc)])


def _coeff_spread(coeffs: np.ndarray) -> float:
    """``rms/median`` spread of the non-zero coefficient magnitudes."""
    v = np.abs(coeffs[np.abs(coeffs) > 1e-12])
    return float(np.sqrt(np.mean(v**2)) / np.median(v))


def test_rescale_energy_invariant(data_path: pathlib.Path) -> None:
    """Rescaling radial functions leaves energy and forces unchanged (rfc=3)."""
    fitting = data_path / "fitting/molecules/14214/10"
    original = data_path / "original/molecules/14214"
    if not (fitting / "initial.mtp").exists():
        pytest.skip()
    mtp_data = read_mtp(fitting / "initial.mtp")
    atoms = read_cfg(original / "training.cfg", index=":")[0]

    rng = np.random.default_rng(0)
    mtp_data.initialize(rng)
    # Non-trivial, non-unit-norm radial functions so the rescale actually bites.
    mtp_data.radial_coeffs = rng.standard_normal(mtp_data.radial_coeffs.shape)
    mtp_data.moment_coeffs = rng.standard_normal(mtp_data.moment_coeffs.shape)

    atoms.calc = MTP(mtp_data, engine="numpy")
    e0 = atoms.get_potential_energy()
    f0 = atoms.get_forces()

    scales = RescaleOptimizer._rescale_radial(mtp_data)
    RescaleOptimizer._absorb_into_moment_coeffs(mtp_data, scales)

    atoms.calc = MTP(mtp_data, engine="numpy")
    e1 = atoms.get_potential_energy()
    f1 = atoms.get_forces()

    assert e1 == pytest.approx(e0, rel=1e-9, abs=1e-9)
    np.testing.assert_allclose(f1, f0, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(_per_mu_rms(mtp_data.radial_coeffs), 1.0, atol=1e-10)


def test_condition_via_scaling_invariant_and_improves(data_path: pathlib.Path) -> None:
    """Scaling-conditioning preserves energy and does not worsen coeff spread."""
    fitting = data_path / "fitting/molecules/14214/10"
    original = data_path / "original/molecules/14214"
    if not (fitting / "initial.mtp").exists():
        pytest.skip()
    mtp_data = read_mtp(fitting / "initial.mtp")
    atoms = read_cfg(original / "training.cfg", index=":")[0]

    rng = np.random.default_rng(2)
    mtp_data.initialize(rng)
    mtp_data.radial_coeffs = rng.standard_normal(mtp_data.radial_coeffs.shape)
    mtp_data.moment_coeffs = rng.standard_normal(mtp_data.moment_coeffs.shape)

    atoms.calc = MTP(mtp_data, engine="numpy")
    e0 = atoms.get_potential_energy()
    f0 = atoms.get_forces()
    spread0 = _coeff_spread(mtp_data.moment_coeffs)
    scaling0 = mtp_data.scaling

    RescaleOptimizer._condition_via_scaling(mtp_data)

    atoms.calc = MTP(mtp_data, engine="numpy")
    assert atoms.get_potential_energy() == pytest.approx(e0, rel=1e-9, abs=1e-9)
    np.testing.assert_allclose(atoms.get_forces(), f0, rtol=1e-8, atol=1e-8)

    # radial coeffs untouched (only scaling + moment_coeffs move).
    assert mtp_data.scaling != scaling0
    # rms/median spread is minimized, so it cannot increase past the t=1 value.
    assert _coeff_spread(mtp_data.moment_coeffs) <= spread0 * (1.0 + 1e-6)


def test_rescale_noop_when_already_unit() -> None:
    """A potential already at unit per-mu RMS is left untouched (scales ≈ 1)."""
    rng = np.random.default_rng(1)
    data = MTPData(
        species_count=2,
        radial_funcs_count=2,
        radial_basis=BasisData(type="RBChebyshev", min=2.0, max=5.0, size=3),
    )
    rc = rng.standard_normal((2, 2, 2, 3))
    # set each mu block to unit RMS up front
    flat = rc.reshape(2, 2, 2, -1)
    for mu in range(2):
        flat[:, :, mu, :] /= np.linalg.norm(flat[:, :, mu, :]) / 2
    data.radial_coeffs = flat.reshape(rc.shape)
    scales = RescaleOptimizer._rescale_radial(data)
    np.testing.assert_allclose(scales, 1.0, atol=1e-12)
