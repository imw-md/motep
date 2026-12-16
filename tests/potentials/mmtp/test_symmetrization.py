"""Tests for averaging magnetic MTPs over ``+m`` and ``-m``.

The averaging is shared by all magnetic engines, so only the cext engine is used.
"""

import pathlib

import numpy as np
import pytest

from motep.io.mlip.cfg import read_cfg
from motep.io.mlip.mtp import read_mmtp
from motep.potentials.mmtp.cext.engine import CExtMagMTPEngine
from motep.potentials.mmtp.data import MagMTPData


def _read_asymmetric(mtp_path: pathlib.Path) -> MagMTPData:
    """Read a potential and boost its odd magnetic pairs, so ``E(+m) != E(-m)``."""
    mtp_data = read_mmtp(mtp_path)
    mbs = mtp_data.radial_coeffs.shape[-1]
    odd = (np.add.outer(np.arange(mbs), np.arange(mbs)) % 2).astype(bool)
    mtp_data.radial_coeffs[..., odd] += 0.5
    return mtp_data


@pytest.mark.parametrize("level", [2, 4, 6])
def test_time_reversal_average_is_pm_average(
    level: int,
    data_path: pathlib.Path,
) -> None:
    """``time_reversal_average`` gives ``E = 1/2 (E(+m) + E(-m))``."""
    path = data_path / "original/mag"
    atoms = read_cfg(path / "mag.cfg", index=-1)
    magmoms = atoms.get_magnetic_moments()

    avg = CExtMagMTPEngine(_read_asymmetric(path / f"{level:02d}.mmtp"))
    single = _read_asymmetric(path / f"{level:02d}.mmtp")
    single.time_reversal_average = False
    res = avg.efs(atoms, magmoms=magmoms)
    res_p = CExtMagMTPEngine(single).efs(atoms, magmoms=magmoms)
    res_m = CExtMagMTPEngine(single).efs(atoms, magmoms=-magmoms)

    # d/dm E(-m) = -E'(-m), so mgrad takes a relative minus sign.
    for key, sign in [("energy", 1), ("forces", 1), ("stress", 1), ("mgrad", -1)]:
        expected = 0.5 * (res_p[key] + sign * res_m[key])
        np.testing.assert_allclose(res[key], expected, rtol=0, atol=1e-10, err_msg=key)
    assert not np.allclose(res["energy"], res_p["energy"])


@pytest.mark.parametrize("level", [2, 4, 6])
def test_time_reversal_average_run_train_consistency(
    level: int,
    data_path: pathlib.Path,
) -> None:
    """The ``train`` modes give the same averaged results as ``run``."""
    path = data_path / "original/mag"
    atoms = read_cfg(path / "mag.cfg", index=-1)
    magmoms = atoms.get_magnetic_moments()

    def run(mode: str) -> dict:
        engine = CExtMagMTPEngine(
            _read_asymmetric(path / f"{level:02d}.mmtp"), mode=mode
        )
        if mode == "run":
            return engine.efs(atoms, magmoms=magmoms)
        return engine.jac(atoms, magmoms=magmoms, mgrad=mode == "train_mgrad")

    ref = run("run")
    for mode in ("train", "train_mgrad"):
        res = run(mode)
        keys = ["energy", "forces", "stress"]
        if mode == "train_mgrad":
            keys.append("mgrad")
        for key in keys:
            np.testing.assert_allclose(
                res[key],
                ref[key],
                rtol=0,
                atol=1e-9,
                err_msg=f"{key} ({mode})",
            )
