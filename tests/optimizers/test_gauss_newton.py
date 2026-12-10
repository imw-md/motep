"""Tests for the Gauss-Newton normal equations and the LM optimizers."""

import pathlib

import numpy as np
import pytest

from motep.io.mlip.cfg import read_cfg
from motep.io.mlip.mtp import read_mmtp, read_mtp
from motep.loss import LossFunction, LossSetting
from motep.optimizers import make_optimizer
from motep.optimizers.gauss_newton import (
    LMOptimizer,
    ReducedLMOptions,
    VarPro,
)
from motep.optimizers.gauss_newton.lm import (
    LMLoop,
    LMOptions,
    System,
)
from motep.optimizers.gauss_newton.motep_problem import MotepProblem
from motep.optimizers.gauss_newton.problem import DataSystem
from motep.optimizers.radial_normalization import pair_basis
from motep.parallel import world


def _make_mag_loss(
    data_path: pathlib.Path,
    level: int,
    setting: LossSetting,
) -> tuple[LossFunction, object]:
    """Build a magnetic ``LossFunction`` with energy/forces/stress/mgrad targets."""
    path = data_path / "original/mag"
    mtp_path = path / f"{level:02d}.mmtp"
    if not mtp_path.exists():
        pytest.skip(f"Data file {mtp_path} not found")
    mtp_data = read_mmtp(mtp_path)
    images = [read_cfg(path / "mag.cfg", index=-1)]
    for atoms in images:
        atoms.calc.results["mgrad"] = atoms.get_magnetic_moments() * 0.0
    loss = LossFunction(images, mtp_data=mtp_data, setting=setting, comm=world)
    return loss, mtp_data


def _make_multi_loss(
    data_path: pathlib.Path,
    level: int,
    setting: LossSetting,
) -> tuple[LossFunction, object]:
    """Build a 3-species crystal ``LossFunction`` with a fresh random init.

    The fixture ships at its fitted optimum (near-zero residual), so the
    coefficients are nulled and re-randomized to give a non-trivial fit.
    """
    path = data_path / f"fitting/crystals/multi/{level:02d}"
    mtp_path = path / "pot.mtp"
    if not mtp_path.exists():
        pytest.skip(f"Data file {mtp_path} not found")
    mtp_data = read_mtp(mtp_path)
    images = [read_cfg(path / "out.cfg", index=-1)]
    loss = LossFunction(images, mtp_data=mtp_data, setting=setting, comm=world)
    mtp_data.optimized = ["species_coeffs", "moment_coeffs", "radial_coeffs"]
    mtp_data.species_coeffs = mtp_data.moment_coeffs = mtp_data.radial_coeffs = None
    mtp_data.initialize(rng=np.random.default_rng(0))
    return loss, mtp_data


def _dense_residual_jacobian(
    loss: LossFunction,
    nprm: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Stack the per-image weighted residuals and their Jacobian densely.

    Both are scaled by ``sqrt(coeff)`` so ``loss == residual @ residual`` and
    ``2 JᵀJ`` / ``2 Jᵀr`` are the Gauss-Newton Hessian / gradient.
    """
    jac_rows = []
    res_rows = []
    for i in range(len(loss.images)):
        for coeff, jac, residual in loss._residual_blocks(i):
            sqrt_c = np.sqrt(coeff)
            jac_mat = jac.reshape(nprm, -1)
            jac_rows.append(sqrt_c * jac_mat.T)
            res_rows.append(sqrt_c * residual.ravel())
    return np.concatenate(jac_rows, axis=0), np.concatenate(res_rows)


@pytest.mark.parametrize("level", [2, 4, 6])
def test_gauss_newton_matches_jac_and_dense(
    level: int,
    data_path: pathlib.Path,
) -> None:
    """``grad == loss.jac`` and ``hess == 2 JᵀJ`` on a magnetic fixture."""
    setting = LossSetting(
        energy_weight=1.0,
        forces_weight=0.01,
        stress_weight=0.001,
        mgrad_weight=0.1,
    )
    loss, mtp_data = _make_mag_loss(data_path, level, setting)
    mtp_data.optimized = ["species_coeffs", "moment_coeffs", "radial_coeffs"]
    mtp_data.initialize(rng=np.random.default_rng(0))
    parameters = mtp_data.parameters
    nprm = mtp_data.number_of_parameters_optimized

    hess, grad, loss_value = loss.gauss_newton_system(parameters)

    # Gradient identity with the existing loss Jacobian.
    loss(parameters)
    np.testing.assert_allclose(grad, loss.jac(parameters), rtol=1e-9, atol=1e-10)

    # Dense reconstruction (errstate guards spurious BLAS matmul warnings).
    jac_dense, res_dense = _dense_residual_jacobian(loss, nprm)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        hess_dense = 2.0 * jac_dense.T @ jac_dense
        grad_dense = 2.0 * jac_dense.T @ res_dense
        loss_dense = res_dense @ res_dense
    np.testing.assert_allclose(hess, hess_dense, rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(grad, grad_dense, rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(loss_value, loss_dense, rtol=1e-9, atol=1e-10)


def test_gauss_newton_hessian_is_psd(data_path: pathlib.Path) -> None:
    """The Gauss-Newton Hessian is symmetric positive-semidefinite."""
    setting = LossSetting(energy_weight=1.0, forces_weight=0.01, stress_weight=0.001)
    loss, mtp_data = _make_mag_loss(data_path, 4, setting)
    mtp_data.optimized = ["species_coeffs", "moment_coeffs", "radial_coeffs"]
    mtp_data.initialize(rng=np.random.default_rng(0))
    hess, _, _ = loss.gauss_newton_system(mtp_data.parameters)
    np.testing.assert_allclose(hess, hess.T, rtol=1e-10, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(hess)) > -1e-8


def test_evaluation_cache_skips_recompute(data_path: pathlib.Path) -> None:
    """A system build at the just-evaluated parameters reuses the engine pass."""
    setting = LossSetting(energy_weight=1.0, forces_weight=0.0, stress_weight=0.0)
    loss, mtp_data = _make_mag_loss(data_path, 2, setting)
    mtp_data.optimized = ["species_coeffs", "moment_coeffs", "radial_coeffs"]
    parameters = mtp_data.parameters
    loss_value = loss(parameters)
    _, _, sys_loss = loss.gauss_newton_system(parameters)
    assert sys_loss == loss_value


def test_lm_rejects_scaling(data_path: pathlib.Path) -> None:
    """``LMOptimizer`` refuses to optimize ``scaling`` (not in ``optimized_allowed``)."""
    setting = LossSetting()
    loss, _ = _make_mag_loss(data_path, 2, setting)
    with pytest.raises(ValueError, match="cannot be optimized"):
        LMOptimizer(loss, optimized=["scaling", "moment_coeffs"])


def test_lm_rejects_unknown_option(data_path: pathlib.Path) -> None:
    """An unknown run-option raises instead of being silently ignored."""
    loss, _ = _make_mag_loss(data_path, 2, LossSetting())
    with pytest.raises(TypeError, match="maxitr"):
        make_optimizer("LM")(loss).optimize(maxitr=10)


def test_options_hierarchy_is_cumulative(data_path: pathlib.Path) -> None:
    """``rcond`` is a VarPro knob: accepted by VarPro, rejected by plain LM."""
    loss, mtp = _make_mag_loss(data_path, 2, LossSetting())
    mtp.initialize(rng=np.random.default_rng(0))
    with pytest.raises(TypeError, match="rcond"):
        make_optimizer("LM")(loss).optimize(rcond=1e-8)
    make_optimizer("VarPro")(loss).optimize(maxiter=2, rcond=1e-8, linear_ridge=1e-6)


@pytest.mark.parametrize("level", [2, 4])
def test_lm_reduces_loss(level: int, data_path: pathlib.Path) -> None:
    """``LMOptimizer`` lowers the loss below its starting value."""
    setting = LossSetting(
        energy_weight=1.0,
        forces_weight=0.01,
        stress_weight=0.001,
        mgrad_weight=0.1,
    )
    loss, mtp_data = _make_mag_loss(data_path, level, setting)
    mtp_data.initialize(rng=np.random.default_rng(0))
    start = loss(mtp_data.parameters)
    optimizer = make_optimizer("LM")(loss)
    optimizer.optimize(maxiter=30)
    end = loss(mtp_data.parameters)
    assert end <= start


@pytest.mark.parametrize("level", [2, 4, 6])
def test_varpro_matches_lm(level: int, data_path: pathlib.Path) -> None:
    """``VarPro`` reduces the loss and matches or beats joint ``LM``."""
    setting = LossSetting(
        energy_weight=1.0,
        forces_weight=0.01,
        stress_weight=0.001,
        mgrad_weight=0.1,
    )

    # Joint LM from a fixed init.
    loss_lm, mtp_lm = _make_mag_loss(data_path, level, setting)
    mtp_lm.initialize(rng=np.random.default_rng(0))
    start = loss_lm(mtp_lm.parameters)
    make_optimizer("LM")(loss_lm).optimize(maxiter=50, radial_data_normalization=False)
    end_lm = loss_lm(mtp_lm.parameters)

    # VarPro from the same init.
    loss_vp, mtp_vp = _make_mag_loss(data_path, level, setting)
    mtp_vp.initialize(rng=np.random.default_rng(0))
    optimizer = make_optimizer("VarPro")(loss_vp)
    n_lin = optimizer.loss.linear_block_size()
    optimizer.optimize(maxiter=50, radial_data_normalization=False)
    end_vp = loss_vp(mtp_vp.parameters)

    # VarPro can end slightly above joint LM, since it solves the linear block by
    # a truncated pseudo-inverse.
    assert end_vp <= start
    assert end_vp <= end_lm * (1.0 + 1e-2) + 1e-9

    # The eliminated linear block is at its optimum, so its gradient is far
    # smaller than the retained radial block's.
    _, grad, _ = loss_vp.gauss_newton_system(mtp_vp.parameters)
    assert np.max(np.abs(grad[:n_lin])) <= np.max(np.abs(grad[n_lin:])) + 1e-6


@pytest.mark.parametrize("level", [2, 4])
def test_gauss_newton_system_multicomponent(
    level: int,
    data_path: pathlib.Path,
) -> None:
    """The GN system identities hold for a multi-species (3-component) potential."""
    setting = LossSetting(energy_weight=1.0, forces_weight=0.01, stress_weight=0.001)
    loss, mtp_data = _make_multi_loss(data_path, level, setting)
    assert mtp_data.species_count == 3
    parameters = mtp_data.parameters
    nprm = mtp_data.number_of_parameters_optimized

    hess, grad, loss_value = loss.gauss_newton_system(parameters)

    loss(parameters)
    np.testing.assert_allclose(grad, loss.jac(parameters), rtol=1e-9, atol=1e-10)

    jac_dense, res_dense = _dense_residual_jacobian(loss, nprm)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        hess_dense = 2.0 * jac_dense.T @ jac_dense
        grad_dense = 2.0 * jac_dense.T @ res_dense
        loss_dense = res_dense @ res_dense
    np.testing.assert_allclose(hess, hess_dense, rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(grad, grad_dense, rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(loss_value, loss_dense, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("level", [2])
def test_varpro_multicomponent_matches_lm(
    level: int,
    data_path: pathlib.Path,
) -> None:
    """``VarPro`` fits a 3-species potential, matching or beating joint ``LM``.

    Exercises the linear/radial block split (here the radial block carries all
    ``species_count**2`` species-pair blocks) on a genuine multi-component model.
    Level 2 only: at level 4 the reduced Hessian sits at ``κ ~ 1e15`` and the
    unconverged 50-step paths are roundoff-sensitive.
    """
    setting = LossSetting(energy_weight=1.0, forces_weight=0.01, stress_weight=0.001)

    # Joint LM from a fixed init.
    loss_lm, mtp_lm = _make_multi_loss(data_path, level, setting)
    start = loss_lm(mtp_lm.parameters)
    make_optimizer("LM")(loss_lm).optimize(maxiter=50)
    end_lm = loss_lm(mtp_lm.parameters)

    # VarPro from the same init.
    loss_vp, mtp_vp = _make_multi_loss(data_path, level, setting)
    make_optimizer("VarPro")(loss_vp).optimize(maxiter=50)
    end_vp = loss_vp(mtp_vp.parameters)

    assert end_vp <= start
    assert end_vp <= end_lm * (1.0 + 1e-2) + 1e-9


def test_exact_projection_keeps_linear_block_optimal(
    data_path: pathlib.Path,
) -> None:
    """VarPro keeps the linear block at its optimum."""
    setting = LossSetting(energy_weight=1.0, forces_weight=0.01, stress_weight=0.001)
    loss, _ = _make_multi_loss(data_path, 4, setting)
    optimizer = make_optimizer("VarPro")(loss)
    n_lin = optimizer.loss.linear_block_size()
    x0 = np.array(loss.mtp_data.parameters, dtype=float)
    g0 = np.max(np.abs(optimizer.solver._penalized(x0)[1][:n_lin]))

    scored = []
    score = optimizer.solver._score

    def record(x_new: np.ndarray) -> tuple[np.ndarray, float]:
        out = score(x_new)
        scored.append((out[0].copy(), out[1]))
        return out

    optimizer.solver._score = record
    optimizer.optimize(maxiter=20)
    assert scored
    for x, value in scored:
        g_l = optimizer.solver._penalized(x)[1][:n_lin]
        assert np.max(np.abs(g_l)) <= 1e-6 * g0
        np.testing.assert_allclose(
            value,
            optimizer.solver.objective(x),
            rtol=1e-8,
            atol=1e-14,
        )


def test_varpro_score_is_true_loss_far_from_projection(
    data_path: pathlib.Path,
) -> None:
    """VarPro scores a point whose unprojected loss is ~1e15 times larger exactly.

    A closed-form quadratic value cancels to zero (or below) there.
    """
    setting = LossSetting(energy_weight=1.0, forces_weight=0.01, stress_weight=0.001)
    loss, mtp_data = _make_multi_loss(data_path, 4, setting)
    optimizer = make_optimizer("VarPro")(loss)
    optimizer._setup({})
    x0 = np.array(mtp_data.parameters, dtype=float)
    x_proj, value = optimizer.solver._score(x0)
    assert optimizer.solver.objective(x0) > 1e12 * value
    np.testing.assert_allclose(value, optimizer.solver.objective(x_proj), rtol=1e-12)
    assert value > 0.0


@pytest.mark.parametrize("magnetic", [False, True])
def test_pair_basis_matches_engine(magnetic: bool, data_path: pathlib.Path) -> None:
    """Summed pair-basis rows per species pair equal the engine's radial-basis sums.

    With ``time_reversal_average``, the rows hold both signs of the moments, while
    the engine holds their average.
    """
    setting = LossSetting(energy_weight=1.0, forces_weight=0.01, stress_weight=0.001)
    if magnetic:
        loss, mtp_data = _make_mag_loss(data_path, 4, setting)
        mtp_data.optimized = ["species_coeffs", "moment_coeffs", "radial_coeffs"]
    else:
        loss, mtp_data = _make_multi_loss(data_path, 4, setting)
    loss.gauss_newton_system(mtp_data.parameters)
    atoms = loss.images[0]
    phi, t_i, t_j = pair_basis(atoms, mtp_data)
    spc = mtp_data.species_count
    sums = np.zeros((spc, spc, phi.shape[1]))
    np.add.at(sums, (t_i, t_j), phi)
    n_signs = 2 if magnetic and mtp_data.time_reversal_average else 1
    engine = n_signs * atoms.calc.engine.get_rbd().values.reshape(sums.shape)
    atol = 1e-10 * np.abs(sums).max()
    np.testing.assert_allclose(sums, engine, rtol=1e-10, atol=atol)


@pytest.mark.parametrize("name", ["LM", "VarPro"])
def test_radial_data_normalization_keeps_loss_and_common_rms(
    name: str,
    data_path: pathlib.Path,
) -> None:
    """``radial_data_normalization`` preserves the loss and holds one common RMS."""
    setting = LossSetting(
        energy_weight=1.0,
        forces_weight=0.01,
        stress_weight=0.001,
    )
    loss, mtp_data = _make_multi_loss(data_path, 8, setting)
    optimizer = make_optimizer(name)(loss)
    optimizer._setup({"radial_data_normalization": True})
    x0 = np.array(mtp_data.parameters, dtype=float)
    normalizer = optimizer.solver.normalizer
    x1 = normalizer.normalize(x0)
    np.testing.assert_allclose(loss(x1.copy()), loss(x0.copy()), rtol=1e-10)
    rms = normalizer.rms
    target = normalizer.target_rms
    np.testing.assert_allclose(target, np.sqrt(np.mean(rms(x0) ** 2)))
    assert not np.allclose(rms(x0), target)
    np.testing.assert_allclose(rms(x1), target, rtol=1e-12)

    start, stop = optimizer._radial_block_slice()
    shape = (3, 3, mtp_data.radial_funcs_count, -1)
    gram = normalizer.gram
    system = optimizer.solver.build(x1)
    step = np.random.default_rng(0).standard_normal(system.grad.size)
    c = x1[start:stop].reshape(shape)
    d = system.expand(step)[start:stop].reshape(shape)
    cross = np.einsum("abmk,abkl,abml->m", c, gram, d)
    scale = np.sqrt(np.einsum("abmk,abkl,abml->m", c, gram, c))
    scale *= np.sqrt(np.einsum("abmk,abkl,abml->m", d, gram, d))
    np.testing.assert_allclose(cross / scale, 0.0, atol=1e-10)

    optimizer.optimize(maxiter=10, radial_data_normalization=True)
    normalizer = optimizer.solver.normalizer
    np.testing.assert_allclose(
        normalizer.rms(np.array(mtp_data.parameters)),
        normalizer.target_rms,
        rtol=1e-12,
    )


def test_radial_data_normalization_off_without_radial_block(
    data_path: pathlib.Path,
) -> None:
    """Without ``radial_coeffs`` optimized the normalization switches itself off."""
    setting = LossSetting(energy_weight=1.0, forces_weight=0.01, stress_weight=0.001)
    loss, _ = _make_multi_loss(data_path, 4, setting)
    optimized = ["species_coeffs", "moment_coeffs"]
    optimizer = make_optimizer("VarPro")(loss, optimized=optimized)
    optimizer._setup({"radial_data_normalization": True})
    assert optimizer.solver.normalizer is None


@pytest.mark.parametrize("magnetic", [False, True])
def test_radial_data_normalization_without_species(
    magnetic: bool,
    data_path: pathlib.Path,
) -> None:
    """``radial_data_normalization`` runs before the first evaluation sets species."""
    setting = LossSetting(energy_weight=1.0, forces_weight=0.01, stress_weight=0.001)
    if magnetic:
        loss, mtp_data = _make_mag_loss(data_path, 4, setting)
        mtp_data.optimized = ["species_coeffs", "moment_coeffs", "radial_coeffs"]
        mtp_data.initialize(rng=np.random.default_rng(0))
    else:
        loss, mtp_data = _make_multi_loss(data_path, 4, setting)
        mtp_data._species = np.zeros(0, dtype=np.int32)
    assert mtp_data.species.size == 0
    make_optimizer("VarPro")(loss).optimize(maxiter=2, radial_data_normalization=True)


def test_linear_ridge_projects_onto_ridge_solution(data_path: pathlib.Path) -> None:
    """With ``linear_ridge``, VarPro scores points at the ridge-regularized ``L(N)``."""
    setting = LossSetting(energy_weight=1.0, forces_weight=0.01, stress_weight=0.001)
    loss, _ = _make_multi_loss(data_path, 4, setting)
    optimizer = make_optimizer("VarPro")(loss)
    base = optimizer.solver._pw.copy()
    n_lin = optimizer.loss.linear_block_size()
    x0 = np.array(loss.mtp_data.parameters, dtype=float)
    g0 = np.max(np.abs(optimizer.solver._penalized(x0)[1][:n_lin]))
    scored = []
    score = optimizer.solver._score

    def record(x_new: np.ndarray) -> tuple[np.ndarray, float]:
        out = score(x_new)
        scored.append((out[0].copy(), out[1]))
        return out

    optimizer.solver._score = record
    optimizer.optimize(maxiter=10, radial_data_normalization=True, linear_ridge=1e-6)
    asm = loss.mtp_data.alpha_scalar_moments
    assert np.all(optimizer.solver._pw[:asm] > 0.0)
    np.testing.assert_array_equal(optimizer.solver._pw[asm:], base[asm:])
    assert scored
    for x, value in scored:
        g_l = optimizer.solver._penalized(x)[1][:n_lin]
        assert np.max(np.abs(g_l)) <= 1e-6 * g0
        np.testing.assert_allclose(value, optimizer.solver.objective(x), rtol=1e-12)
        assert value > loss(x.copy())


def test_gn_counts_match_iterations(data_path: pathlib.Path) -> None:
    """The logged counters reflect the real engine passes of LM and VarPro."""
    setting = LossSetting(energy_weight=1.0, forces_weight=0.01, stress_weight=0.001)
    for name in ("LM", "VarPro"):
        loss, _ = _make_multi_loss(data_path, 2, setting)
        optimizer = make_optimizer(name)(loss)
        optimizer.optimize(maxiter=5, ftol=0.0)
        counts = optimizer.solver.timer.counts
        trials = counts["solve"]
        assert counts["system"] == optimizer.solver.nit + 1
        assert counts["loss"] == trials
        ridge_pass = 0 if name == "LM" else 1
        refits = trials + 1 if name == "VarPro" else 0
        assert counts["project"] == ridge_pass + refits


def test_varpro_species_offsets_stay_min_norm(
    data_path: pathlib.Path,
) -> None:
    """With one training composition, ``VarPro`` keeps the offsets min-norm.

    Shifting the offsets along the composition null space leaves every energy
    unchanged, so the loss cannot pin them; the optimizer must not drift there.
    """
    setting = LossSetting(energy_weight=1.0, forces_weight=0.01, stress_weight=0.001)
    loss, mtp_data = _make_multi_loss(data_path, 8, setting)
    counts = np.unique(loss.images[0].numbers, return_counts=True)[1].astype(float)
    make_optimizer("VarPro")(loss).optimize(maxiter=50)
    offsets = mtp_data.species_coeffs
    null = offsets - (offsets @ counts) / (counts @ counts) * counts
    assert np.max(np.abs(null)) < 1e-8 * np.max(np.abs(offsets))


def test_lm_loop_fits_exponential_without_motep() -> None:
    """``LMLoop`` alone fits ``y = a·exp(-b t)`` from a plain residual Jacobian."""
    t = np.linspace(0.0, 4.0, 40)
    y = 2.5 * np.exp(-1.3 * t)

    def residual(x: np.ndarray) -> np.ndarray:
        return x[0] * np.exp(-x[1] * t) - y

    def build(x: np.ndarray) -> System:
        e = np.exp(-x[1] * t)
        jac = np.column_stack([e, -x[0] * t * e])
        r = residual(x)
        return System(float(r @ r), 2.0 * jac.T @ r, 2.0 * jac.T @ jac, lambda s: s)

    def score(x: np.ndarray) -> tuple[np.ndarray, float]:
        r = residual(x)
        return x, float(r @ r)

    loop = LMLoop(LMOptions(maxiter=100, gtol=1e-14, ftol=0.0), score)
    x = loop.run(np.array([1.0, 0.5]), build)
    np.testing.assert_allclose(x, [2.5, 1.3], rtol=1e-8)
    assert loop.timer.counts["solve"] >= loop.nit > 0


class _OffsetExponential:
    """``y = a·exp(-b t) + c`` as a separable problem: ``L = (a, c)``, ``N = (b,)``."""

    n_lin = 2

    def __init__(self, t: np.ndarray, y: np.ndarray) -> None:
        self.t, self.y = t, y
        self.ridge = np.zeros(3)

    def _residual_jac(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        e = np.exp(-x[2] * self.t)
        r = x[0] * e + x[1] - self.y
        return r, np.column_stack([e, np.ones_like(e), -x[0] * self.t * e])

    def value(self, x: np.ndarray) -> float:
        r, _ = self._residual_jac(x)
        return float(r @ r)

    def system(
        self,
        x: np.ndarray,
        *,
        linear_only: bool = False,
    ) -> DataSystem:
        r, jac = self._residual_jac(x)
        if linear_only:
            jac = jac[:, :2]
        return DataSystem(float(r @ r), 2.0 * jac.T @ r, 2.0 * jac.T @ jac)

    @staticmethod
    def extra_penalty(x: np.ndarray) -> tuple[float, np.ndarray]:
        return 0.0, np.zeros_like(x)

    @staticmethod
    def offset_columns() -> np.ndarray:
        return np.empty(0, dtype=np.intp)

    @staticmethod
    def ridge_columns() -> np.ndarray:
        return np.empty(0, dtype=np.intp)


def test_linear_ridge_below_cutoff_is_rejected() -> None:
    """A nonzero ``linear_ridge`` under ``10·rcond`` raises; zero disables it."""
    with pytest.raises(ValueError, match="linear_ridge"):
        ReducedLMOptions(linear_ridge=1e-14)
    assert ReducedLMOptions(linear_ridge=0.0).linear_ridge == 0.0


def test_varpro_fits_without_motep() -> None:
    """``VarPro`` fits a plain separable problem with no motep part."""
    t = np.linspace(0.0, 4.0, 40)
    problem = _OffsetExponential(t, 2.5 * np.exp(-1.3 * t) + 0.4)
    solver = VarPro(problem)
    opts = ReducedLMOptions(maxiter=100, gtol=1e-14, ftol=0.0)
    solver.setup(opts)
    x = solver.run(np.array([1.0, 0.0, 0.5]))
    np.testing.assert_allclose(x, [2.5, 0.4, 1.3], rtol=1e-7)


def test_varpro_fits_radial_only(data_path: pathlib.Path) -> None:
    """``VarPro`` runs with only the radial coefficients optimized."""
    setting = LossSetting(energy_weight=1.0, forces_weight=0.01, stress_weight=0.001)
    loss, mtp_data = _make_multi_loss(data_path, 2, setting)
    mtp_data.optimized = ["radial_coeffs"]
    start = loss(mtp_data.parameters)
    make_optimizer("VarPro")(loss, optimized=["radial_coeffs"]).optimize(maxiter=5)
    assert loss(mtp_data.parameters) <= start


def test_linear_solve_truncates_singular_block() -> None:
    """A singular ``H_LL`` gets the truncated pseudo-inverse of its scaled form."""
    rng = np.random.default_rng(3)
    a_l = rng.standard_normal((50, 6))
    a_l[:, 5] = a_l[:, 3] + a_l[:, 4]
    h_ll = a_l.T @ a_l
    rhs = a_l.T @ rng.standard_normal((50, 2))
    solver = VarPro(_OffsetExponential(np.zeros(1), np.zeros(1)))
    sol = solver._solve_linear(h_ll, rhs)
    d = np.sqrt(np.diag(h_ll))
    reference = np.linalg.pinv(h_ll / np.outer(d, d), 1e-10) @ (rhs.T / d).T
    np.testing.assert_allclose(sol, (reference.T / d).T, rtol=1e-8)


@pytest.mark.parametrize("kind", ["mtp", "mmtp"])
def test_linear_system_is_leading_block(kind: str, data_path: pathlib.Path) -> None:
    """``gauss_newton_system(linear=True)`` is the linear block of the full system."""
    setting = LossSetting(energy_weight=1.0, forces_weight=0.01, stress_weight=0.001)
    if kind == "mmtp":
        loss, mtp_data = _make_mag_loss(data_path, 4, setting)
        mtp_data.initialize(rng=np.random.default_rng(0))
    else:
        loss, mtp_data = _make_multi_loss(data_path, 4, setting)
    n_lin = loss.linear_block_size()
    parameters = mtp_data.parameters

    hess, grad, value = loss.gauss_newton_system(parameters)
    h_ll, g_l, value_l = loss.gauss_newton_system(parameters, linear=True)
    assert h_ll.shape == (n_lin, n_lin)
    np.testing.assert_allclose(value_l, value, rtol=1e-12)
    np.testing.assert_allclose(g_l, grad[:n_lin], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(h_ll, hess[:n_lin, :n_lin], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("kind", ["mtp", "mmtp"])
def test_motep_problem_layout_and_system(kind: str, data_path: pathlib.Path) -> None:
    """``MotepProblem`` exposes the MTP layout and the loss's own data system."""
    setting = LossSetting(energy_weight=1.0, forces_weight=0.01, stress_weight=0.001)
    if kind == "mmtp":
        loss, mtp_data = _make_mag_loss(data_path, 4, setting)
        mtp_data.initialize(rng=np.random.default_rng(0))
    else:
        loss, mtp_data = _make_multi_loss(data_path, 4, setting)
    problem = MotepProblem(make_optimizer("VarPro")(loss))
    slices = mtp_data.parameter_slices()
    sc = mtp_data.species_coeffs
    obs = sc.shape[1] if sc.ndim > 1 else 1

    assert problem.n_lin == slices["radial_coeffs"].start
    np.testing.assert_array_equal(
        problem.ridge_columns(),
        np.arange(mtp_data.alpha_scalar_moments),
    )
    offsets = problem.offset_columns()
    assert np.all(offsets < problem.n_lin)
    np.testing.assert_array_equal(
        np.asarray(mtp_data.parameters)[offsets],
        sc.reshape(-1, obs)[:, 0],
    )

    x = np.array(mtp_data.parameters, dtype=float)
    full = problem.system(x)
    hess, grad, value = loss.gauss_newton_system(x)
    np.testing.assert_array_equal(full.hess, hess)
    np.testing.assert_array_equal(full.grad, grad)
    assert full.value == value
    assert problem.system(x, linear_only=True).hess.shape == (problem.n_lin,) * 2
    assert problem.value(x) == pytest.approx(value, rel=1e-12)
