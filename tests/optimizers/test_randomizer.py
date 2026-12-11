"""Tests for the ``Randomizer`` (full re-draw vs relative perturbation)."""

import pathlib

import numpy as np
import pytest

from motep.io.mlip.cfg import read_cfg
from motep.io.mlip.mtp import read_mmtp
from motep.loss import LossFunction, LossSetting
from motep.optimizers import make_optimizer
from motep.parallel import world


def _make_mag_loss(data_path: pathlib.Path) -> tuple[LossFunction, object]:
    """Build a small magnetic ``LossFunction`` for the randomizer tests."""
    path = data_path / "original/mag"
    mtp_path = path / "04.mmtp"
    if not mtp_path.exists():
        pytest.skip(f"Data file {mtp_path} not found")
    mtp_data = read_mmtp(mtp_path)
    images = [read_cfg(path / "mag.cfg", index=-1)]
    for atoms in images:
        atoms.calc.results["mgrad"] = atoms.get_magnetic_moments() * 0.0
    loss = LossFunction(images, mtp_data=mtp_data, setting=LossSetting(), comm=world)
    return loss, mtp_data


def test_perturb_moves_only_selected_block(data_path: pathlib.Path) -> None:
    """``mode='perturb'`` kicks the selected block, leaving the others exact."""
    loss, mtp = _make_mag_loss(data_path)
    mtp.initialize(rng=np.random.default_rng(0))
    rad0, mom0, sp0 = (
        mtp.radial_coeffs.copy(),
        mtp.moment_coeffs.copy(),
        mtp.species_coeffs.copy(),
    )
    make_optimizer("perturb")(loss, optimized=["radial_coeffs"]).optimize(
        scale=0.1, seed=1
    )
    assert not np.allclose(rad0, mtp.radial_coeffs)
    np.testing.assert_array_equal(mom0, mtp.moment_coeffs)
    np.testing.assert_array_equal(sp0, mtp.species_coeffs)
    # The kick is ~scale relative to the block RMS.
    rel = np.linalg.norm(mtp.radial_coeffs - rad0) / np.linalg.norm(rad0)
    assert 0.03 < rel < 0.3


def test_randomize_respects_bounds(data_path: pathlib.Path) -> None:
    """``mode='randomize'`` redraws every block within ``[lb, ub]``."""
    loss, mtp = _make_mag_loss(data_path)
    mtp.initialize(rng=np.random.default_rng(0))
    make_optimizer("randomize")(loss).optimize(lb=-2.0, ub=2.0, seed=2)
    allp = np.concatenate(
        [mtp.moment_coeffs.ravel(), mtp.species_coeffs.ravel(), mtp.radial_coeffs.ravel()]
    )
    assert allp.min() >= -2.0
    assert allp.max() <= 2.0


def test_perturb_is_reproducible_with_seed(data_path: pathlib.Path) -> None:
    """A fixed ``seed`` makes the perturbation deterministic."""
    out = []
    for _ in range(2):
        loss, mtp = _make_mag_loss(data_path)
        mtp.initialize(rng=np.random.default_rng(0))
        make_optimizer("perturb")(loss, optimized=["radial_coeffs"]).optimize(
            scale=0.2, seed=7
        )
        out.append(mtp.radial_coeffs.copy())
    np.testing.assert_array_equal(out[0], out[1])


def test_unknown_kwarg_rejected(data_path: pathlib.Path) -> None:
    """Each mode has a strict signature; unknown options are rejected."""
    loss, _ = _make_mag_loss(data_path)
    # ``scale`` belongs to "perturb", not "randomize".
    with pytest.raises(TypeError):
        make_optimizer("randomize")(loss).optimize(scale=0.1)
