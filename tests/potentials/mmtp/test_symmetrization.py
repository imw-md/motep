"""Tests for time-reversal symmetrization of magnetic MTP engines.

The symmetrization lives in ``TimeReversalSymmetryMixin`` (mixed into the shared
``MagEngineBase``), so it behaves identically for the cext and numba engines.
These tests therefore exercise only the cext engine.
"""

import pathlib

import numpy as np
import pytest

from motep.io.mlip.cfg import read_cfg
from motep.io.mlip.mtp import read_mmtp
from motep.potentials.mmtp.cext.engine import CExtMagMTPEngine


def _snapshot(result: dict) -> dict:
    """Copy arrays out of the engine's reused ``self.results`` dict.

    ``calculate`` returns the same dict every call, so the arrays must be
    copied before the next call overwrites them.
    """
    return {k: np.array(result[k], copy=True) for k in result}


def _inject_odd_content(mtp_data) -> None:
    """Boost odd-total-order magnetic pairs so ``E(+m) != E(-m)``.

    The synthetic fixtures are nearly time-reversal symmetric already, so
    without this the symmetrization would have nothing non-trivial to do.
    """
    rc = mtp_data.radial_coeffs  # (spc, spc, rfc, rbs, mbs, mbs)
    mbs = rc.shape[-1]
    for ii in range(mbs):
        for jj in range(mbs):
            if (ii + jj) % 2 == 1:
                rc[..., ii, jj] += 0.5


@pytest.mark.parametrize("level", [2, 4, 6])
def test_rbanymagn_is_energy_level_pm_average(
    level: int,
    data_path: pathlib.Path,
) -> None:
    """``RBAnyMagn`` must equal the +/-m energy-level symmetrization.

    Time-reversal symmetrization to the *site energy* (after the nonlinear
    moment contraction), i.e.  ``E = 1/2 (E(+m) + E(-m))`` evaluated with the
    full Chebyshev basis. This cannot be reproduced by a per-pair coefficient
    transform, so the engine evaluates at +m and -m and averages. Here we check
    the engine's RBAnyMagn result against that average computed by hand from the
    same coefficients read as plain ``BChebyshev``.
    """
    path = data_path / "original/mag"
    mtp_path = path / f"{level:02d}.mmtp"
    if not mtp_path.exists():
        pytest.skip(f"Data file {mtp_path} not found")

    atoms = read_cfg(path / "mag.cfg", index=-1)
    magmoms = atoms.get_magnetic_moments()

    # Engine result with the symmetrized basis type.
    sym_data = read_mmtp(mtp_path)
    _inject_odd_content(sym_data)
    sym_data.magnetic_basis.type = "RBAnyMagn"
    sym = _snapshot(CExtMagMTPEngine(sym_data).efs(atoms, magmoms=magmoms))

    # Manual +/-m average using the same coefficients as plain BChebyshev.
    bch_data = read_mmtp(mtp_path)
    _inject_odd_content(bch_data)
    bch_data.magnetic_basis.type = "BChebyshev"
    res_p = _snapshot(CExtMagMTPEngine(bch_data).efs(atoms, magmoms=magmoms))
    res_m = _snapshot(CExtMagMTPEngine(bch_data).efs(atoms, magmoms=-magmoms))

    np.testing.assert_allclose(
        sym["energy"], 0.5 * (res_p["energy"] + res_m["energy"]), rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(
        sym["forces"], 0.5 * (res_p["forces"] + res_m["forces"]), rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(
        sym["stress"], 0.5 * (res_p["stress"] + res_m["stress"]), rtol=0, atol=1e-10
    )
    # The magnetic gradient carries a relative sign: d/dm E(-m) = -E'(-m).
    np.testing.assert_allclose(
        sym["mgrad"], 0.5 * (res_p["mgrad"] - res_m["mgrad"]), rtol=0, atol=1e-10
    )
    # Symmetrization must actually change the answer (odd-pair contributions).
    assert not np.allclose(sym["energy"], res_p["energy"])


@pytest.mark.parametrize("level", [2, 4, 6])
def test_rbanymagn_run_train_consistency(
    level: int,
    data_path: pathlib.Path,
) -> None:
    """``RBAnyMagn`` must give identical E/F/stress/mgrad across modes.

    The ``train`` and ``train_mgrad`` engines symmetrize the parameter
    Jacobians as well, so their energy/forces/stress must match the ``run``
    engine (which is verified elsewhere against the +/-m average). The magnetic
    gradient is only produced by ``run`` and ``train_mgrad`` (plain ``train``
    has no ``mgrad`` target, so the kernel skips it); it is checked only for
    those modes. Odd-pair content is injected so a broken train-mode
    symmetrization would actually change the result and fail here.
    """
    path = data_path / "original/mag"
    mtp_path = path / f"{level:02d}.mmtp"
    if not mtp_path.exists():
        pytest.skip(f"Data file {mtp_path} not found")

    atoms = read_cfg(path / "mag.cfg", index=-1)
    magmoms = atoms.get_magnetic_moments()

    def _run(mode: str) -> dict:
        mtp_data = read_mmtp(mtp_path)
        _inject_odd_content(mtp_data)
        mtp_data.magnetic_basis.type = "RBAnyMagn"
        engine = CExtMagMTPEngine(mtp_data, mode=mode)
        if mode == "run":
            result = engine.efs(atoms, magmoms=magmoms)
        elif mode == "train":
            result = engine.jac(atoms, magmoms=magmoms)
        else:  # "train_mgrad"
            result = engine.jac(atoms, magmoms=magmoms, mgrad=True)
        return _snapshot(result)

    ref = _run("run")
    for mode in ("train", "train_mgrad"):
        res = _run(mode)
        keys = ("energy", "forces", "stress")
        if mode == "train_mgrad":
            keys += ("mgrad",)
        else:
            assert "mgrad" not in res
        for key in keys:
            np.testing.assert_allclose(
                res[key], ref[key], rtol=0, atol=1e-9, err_msg=f"{key} ({mode})"
            )
