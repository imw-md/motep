"""Tests for `LLSOptimizer`."""

import logging
import pathlib

import numpy as np
import pytest
from ase import Atoms

from motep.io.mlip.cfg import read_cfg
from motep.io.mlip.mtp import read_mmtp, read_mtp
from motep.calculator import MTP
from motep.loss import ErrorPrinter, LossFunction, LossSetting
from motep.optimizers.lls import LLSOptimizer
from motep.parallel import world
from motep.potentials.mtp.data import MTPData

logger = logging.getLogger(__name__)


def make_molecules(
    molecule: int,
    level: int,
    data_path: pathlib.Path,
) -> tuple[list[Atoms], MTPData]:
    """Make the ASE `Atoms` object with the calculator."""
    original_path = data_path / f"original/molecules/{molecule}"
    fitting_path = data_path / f"fitting/molecules/{molecule}/{level:02d}"
    if not (fitting_path / "initial.mtp").exists():
        pytest.skip()
    mtp_data = read_mtp(fitting_path / "initial.mtp")
    images = read_cfg(original_path / "training.cfg", index=":")
    return images, mtp_data


def make_crystals(
    crystal: str,
    level: int,
    data_path: pathlib.Path,
) -> tuple[list[Atoms], MTPData]:
    """Make the ASE `Atoms` object with the calculator."""
    original_path = data_path / f"original/crystals/{crystal}"
    fitting_path = data_path / f"fitting/crystals/{crystal}/{level:02d}"
    if not (fitting_path / "initial.mtp").exists():
        pytest.skip()
    mtp_data = read_mtp(fitting_path / "initial.mtp")
    images = read_cfg(original_path / "training.cfg", index=":")
    return images, mtp_data


def test_without_forces(data_path: pathlib.Path) -> None:
    """Test if `LLSOptimizer` works for the training data without forces."""
    engine = "cext"
    molecule = 762
    level = 2
    images, mtp_data = make_molecules(molecule, level, data_path)

    for atoms in images:
        del atoms.calc.results["forces"]

    setting = LossSetting(
        energy_weight=1.0,
        forces_weight=0.01,
        stress_weight=0.0,
    )

    rng = np.random.default_rng(42)

    optimized = ["moment_coeffs"]

    mtp_data.optimized = optimized
    mtp_data.initialize(rng=rng)

    mtp_data.log()

    loss = LossFunction(
        images,
        mtp_data=mtp_data,
        setting=setting,
        comm=world,
        engine=engine,
    )
    minimized = ["energy", "forces"]
    optimizer = LLSOptimizer(loss, optimized=optimized, minimized=minimized)
    optimizer.optimize()


@pytest.mark.parametrize("level", [2, 4, 6, 8, 10])
@pytest.mark.parametrize("molecule", [762, 291, 14214, 23208])
@pytest.mark.parametrize("engine", ["cext", "numba"])
def test_molecules(
    engine: str,
    molecule: int,
    level: int,
    data_path: pathlib.Path,
) -> None:
    """Test `LLSOptimizer` for molecules."""
    images, mtp_data = make_molecules(molecule, level, data_path)

    setting = LossSetting(
        energy_weight=1.0,
        forces_weight=0.01,
        stress_weight=0.0,
    )

    rng = np.random.default_rng(42)

    optimized = ["moment_coeffs"]

    mtp_data.optimized = optimized
    mtp_data.initialize(rng=rng)

    mtp_data.log()

    loss = LossFunction(
        images,
        mtp_data=mtp_data,
        setting=setting,
        comm=world,
        engine=engine,
    )

    parameters_ref = np.array(mtp_data.parameters, copy=True)
    loss(parameters_ref)  # update paramters
    ErrorPrinter(loss.images).log()

    minimized = ["energy"]
    optimizer = LLSOptimizer(loss, optimized=optimized, minimized=minimized)
    optimizer.optimize()

    mtp_data.log()
    f0 = loss(mtp_data.parameters)  # update paramters
    errors0 = ErrorPrinter(loss.images).log()

    # Check if `parameters` are updated.
    assert (mtp_data.parameters.size != parameters_ref.size) or (
        not np.allclose(mtp_data.parameters, parameters_ref)
    )

    minimized = ["energy", "forces"]
    optimizer = LLSOptimizer(loss, optimized=optimized, minimized=minimized)
    optimizer.optimize()

    mtp_data.log()
    f1 = loss(mtp_data.parameters)  # update parameters
    errors1 = ErrorPrinter(loss.images).log()

    # Check loss functions
    # The value should be smaller when considering both energies and forces than
    # when considering only energies.
    assert f0 > f1

    # Check RMSEs
    # When only the RMSE of the energies is minimized, it should be smaller than
    # the value when minimizing the errors of both the energies and the forces.
    assert errors0["energy"]["RMS"] < errors1["energy"]["RMS"]
    assert errors0["forces"]["RMS"] > errors1["forces"]["RMS"]


@pytest.mark.parametrize(
    "optimized",
    [["moment_coeffs"], ["moment_coeffs", "species_coeffs"]],
)
@pytest.mark.parametrize(
    (
        "energy_per_atom",
        "forces_per_atom",
        "stress_times_volume",
        "energy_per_conf",
        "forces_per_conf",
        "stress_per_conf",
    ),
    [
        (True, True, False, True, True, True),  # default
        (False, True, False, True, True, True),
        (True, False, False, True, True, True),
        (True, True, True, True, True, True),
        (True, True, False, False, True, True),
        (True, True, False, True, False, True),
        (True, True, False, True, True, False),
    ],
)
@pytest.mark.parametrize("level", [2, 4, 6, 8, 10])
@pytest.mark.parametrize("crystal", ["cubic", "noncubic"])
@pytest.mark.parametrize("engine", ["cext", "numba"])
def test_crystals(
    *,
    engine: str,
    crystal: int,
    level: int,
    energy_per_atom: bool,
    forces_per_atom: bool,
    stress_times_volume: bool,
    energy_per_conf: bool,
    forces_per_conf: bool,
    stress_per_conf: bool,
    optimized: list[str],
    data_path: pathlib.Path,
) -> None:
    """Test `LLSOptimizer` for crystals."""
    images, mtp_data = make_crystals(crystal, level, data_path)
    images = images[::100]

    setting = LossSetting(
        energy_weight=1.0,
        forces_weight=0.01,
        stress_weight=0.001,
        energy_per_atom=energy_per_atom,
        forces_per_atom=forces_per_atom,
        stress_times_volume=stress_times_volume,
        energy_per_conf=energy_per_conf,
        forces_per_conf=forces_per_conf,
        stress_per_conf=stress_per_conf,
    )

    rng = np.random.default_rng(42)

    mtp_data.optimized = optimized
    mtp_data.initialize(rng=rng)

    loss = LossFunction(
        images,
        mtp_data=mtp_data,
        setting=setting,
        comm=world,
        engine=engine,
    )

    parameters_ref = np.array(mtp_data.parameters, copy=True)
    mtp_data.log()
    loss(parameters_ref)  # update parameters
    ErrorPrinter(loss.images).log()

    minimized = ["energy"]
    optimizer = LLSOptimizer(loss, optimized=optimized, minimized=minimized)
    optimizer.optimize()

    mtp_data.log()
    f0 = loss(mtp_data.parameters)  # update parameters
    errors0 = ErrorPrinter(loss.images).log()

    # Check if `parameters` are updated.
    assert (mtp_data.parameters.size != parameters_ref.size) or (
        not np.allclose(mtp_data.parameters, parameters_ref)
    )

    minimized = ["energy", "forces"]
    optimizer = LLSOptimizer(loss, optimized=optimized, minimized=minimized)
    optimizer.optimize()

    mtp_data.log()
    f1 = loss(mtp_data.parameters)  # update parameters
    errors1 = ErrorPrinter(loss.images).log()

    # Check RMSEs
    # When only the RMSE of the energies is minimized, it should be smaller than
    # the value when minimizing the errors of both the energies and the forces.
    assert errors0["energy"]["RMS"] < errors1["energy"]["RMS"]
    assert errors0["forces"]["RMS"] > errors1["forces"]["RMS"]

    minimized = ["energy", "forces", "stress"]
    optimizer = LLSOptimizer(loss, optimized=optimized, minimized=minimized)
    optimizer.optimize()

    mtp_data.log()
    f2 = loss(mtp_data.parameters)  # update parameters
    errors2 = ErrorPrinter(loss.images).log()

    # Check RMSEs
    assert errors1["stress"]["RMS"] > errors2["stress"]["RMS"]

    # Check loss functions
    # The value should be smaller when all energies, forces, and stress are
    # considered than the value when only part of them are considered.
    # Note that it is not always true that f0 > f1 because of the stress contribution.
    assert f0 > f2
    assert f1 > f2


@pytest.mark.parametrize("minimized", [["energy"], ["energy", "forces"]])
@pytest.mark.parametrize("level", [2, 4, 6, 8, 10])
@pytest.mark.parametrize("molecule", [762, 291])
def test_species_coeffs(
    molecule: int,
    level: int,
    minimized: list[str],
    data_path: pathlib.Path,
) -> None:
    """Check if the loss function is smaller when optimizing also `species_coeffs`."""
    images, mtp_data = make_molecules(molecule, level, data_path)

    setting = LossSetting(
        energy_weight=1.0,
        forces_weight=0.01,
        stress_weight=0.001,
    )

    rng = np.random.default_rng(42)

    optimized = ["moment_coeffs", "species_coeffs"]

    mtp_data.optimized = optimized
    mtp_data.initialize(rng=rng)

    loss = LossFunction(
        images,
        mtp_data=mtp_data,
        setting=setting,
        comm=world,
        engine="cext",
    )

    optimized = ["moment_coeffs"]
    optimizer = LLSOptimizer(loss, optimized=optimized, minimized=minimized)
    optimizer.optimize()

    mtp_data.log()
    f0 = loss(mtp_data.parameters)  # update parameters

    optimized = ["moment_coeffs", "species_coeffs"]
    optimizer = LLSOptimizer(loss, optimized=optimized, minimized=minimized)
    optimizer.optimize()

    mtp_data.log()
    f1 = loss(mtp_data.parameters)  # update parameters

    # Check loss functions
    assert f0 > f1


@pytest.mark.parametrize("level", [2, 4, 6, 8, 10])
@pytest.mark.parametrize(
    "optimized",
    [["moment_coeffs"], ["moment_coeffs", "species_coeffs"]],
)
def test_mmtp(
    level: int,
    optimized: list[str],
    data_path: pathlib.Path,
) -> None:
    """Test `LLSOptimizer` for magnetic MTPs.

    The loss function should decrease (or at least not increase) after LLS
    optimization for magnetic MTP potentials.
    """
    path = data_path / "original/mag"
    mtp_path = path / f"{level:02d}.mmtp"
    if not mtp_path.exists():
        pytest.skip(f"Data file {mtp_path} not found")

    mtp_data = read_mmtp(mtp_path)
    images = read_cfg(path / "mag.cfg", index=":")

    setting = LossSetting(
        energy_weight=1.0,
        forces_weight=0.01,
        stress_weight=0.001,
    )

    rng = np.random.default_rng(42)

    mtp_data.optimized = optimized
    mtp_data.initialize(rng=rng)

    loss = LossFunction(
        images,
        mtp_data=mtp_data,
        setting=setting,
        comm=world,
        engine="cext",
    )

    parameters_ref = np.array(mtp_data.parameters, copy=True)
    f_1 = loss(parameters_ref)

    minimized = ["energy", "forces", "stress"]
    optimizer = LLSOptimizer(loss, optimized=optimized, minimized=minimized)
    optimizer.optimize()

    f_2 = loss(mtp_data.parameters)

    assert f_2 <= f_1


@pytest.mark.parametrize("engine", ["cext", "numba"])
@pytest.mark.parametrize("level", [4, 6, 8, 10])
@pytest.mark.parametrize(
    "optimized",
    [["moment_coeffs"], ["moment_coeffs", "species_coeffs"]],
)
def test_mmtp_mgrad(
    engine: str,
    level: int,
    optimized: list[str],
    data_path: pathlib.Path,
) -> None:
    """Test `LLSOptimizer` when magnetic-moment gradients are in the loss.

    The magnetic-moment gradient model is
    ``mgrad = moment_coeffs @ dbdmis + onsite_mgrad(species_coeffs)``
    (with a positive sign, unlike forces).  We generate self-consistent ``mgrad``
    targets from a known potential, perturb the coefficients, and require that LLS
    recovers a (near-)exact fit when ``mgrad`` alone is minimized.
    """
    path = data_path / "original/mag"
    mtp_path = path / f"{level:02d}.mmtp"
    if not mtp_path.exists():
        pytest.skip(f"Data file {mtp_path} not found")

    mtp_data = read_mmtp(mtp_path)
    images = read_cfg(path / "mag.cfg", index=":")

    rng = np.random.default_rng(42)
    mtp_data.optimized = ["moment_coeffs", "species_coeffs"]
    mtp_data.initialize(rng=rng)

    # Generate self-consistent `mgrad` targets from the known potential so that an
    # exact solution exists.
    for atoms in images:
        atoms.set_initial_magnetic_moments(atoms.get_magnetic_moments())
        calc = MTP(mtp_data, engine=engine, mode="train_mgrad")
        atoms.calc = calc
        calc.calculate(atoms)
        atoms.calc.results["mgrad"] = np.array(calc.results["mgrad"], copy=True)
        atoms.calc.results["energy"] = float(calc.results["energy"])
        atoms.calc.results["forces"] = np.array(calc.results["forces"], copy=True)

    # Isolate the `mgrad` contribution in the loss.
    setting = LossSetting(
        energy_weight=0.0,
        forces_weight=0.0,
        stress_weight=0.0,
        mgrad_weight=1.0,
    )

    mtp_data.optimized = optimized
    loss = LossFunction(
        images,
        mtp_data=mtp_data,
        setting=setting,
        comm=world,
        engine=engine,
    )

    # Perturb the coefficients away from the self-consistent solution.
    mtp_data.moment_coeffs[...] = rng.standard_normal(mtp_data.moment_coeffs.shape)
    if "species_coeffs" in optimized:
        mtp_data.species_coeffs[...] = rng.standard_normal(
            mtp_data.species_coeffs.shape,
        )

    f_1 = loss(mtp_data.parameters)

    optimizer = LLSOptimizer(loss, optimized=optimized, minimized=["mgrad"])
    optimizer.optimize()

    f_2 = loss(mtp_data.parameters)

    # An exact solution exists, so LLS must reduce the mgrad loss to ~0.
    assert f_2 < f_1
    assert f_2 < 1e-10, f"mgrad loss not minimized: {f_1:.3e} -> {f_2:.3e}"


def test_calc_coeffs_bounded_branch() -> None:
    """`_calc_coeffs` enforces a lower bound when one is finite, else solves freely.

    ``_calc_coeffs`` does not use ``self``, so it can be called unbound on a tiny
    synthetic system whose unconstrained solution is negative for the bounded
    variable.
    """
    matrix = np.eye(3)
    vector = np.array([1.0, -2.0, 3.0])

    # Unconstrained solve recovers the (negative) raw solution.
    coeffs_free = LLSOptimizer._calc_coeffs(None, matrix, vector)
    assert coeffs_free[1] < 0.0

    # Bounding variable 1 at >= 0 clips it to 0 while the rest are unchanged.
    lower = np.array([-np.inf, 0.0, -np.inf])
    upper = np.full(3, np.inf)
    coeffs_bounded = LLSOptimizer._calc_coeffs(
        None, matrix, vector, bounds=(lower, upper)
    )
    assert coeffs_bounded[1] >= 0.0
    np.testing.assert_allclose(coeffs_bounded[[0, 2]], vector[[0, 2]])


@pytest.mark.parametrize("level", [2, 4, 6])
def test_mmtp_onsite_confinement(level: int, data_path: pathlib.Path) -> None:
    """LLS keeps the highest-order onsite coefficient non-negative per species."""
    path = data_path / "original/mag"
    mtp_path = path / f"{level:02d}_onsite.mmtp"
    if not mtp_path.exists():
        pytest.skip(f"Data file {mtp_path} not found")

    mtp_data = read_mmtp(mtp_path)
    assert mtp_data.onsite_basis.size > 1  # confinement only meaningful for obs > 1
    images = read_cfg(path / "mag.cfg", index=":")

    setting = LossSetting(
        energy_weight=1.0,
        forces_weight=0.01,
        stress_weight=0.001,
    )

    rng = np.random.default_rng(42)
    optimized = ["moment_coeffs", "species_coeffs"]
    mtp_data.optimized = optimized
    mtp_data.initialize(rng=rng)

    loss = LossFunction(
        images,
        mtp_data=mtp_data,
        setting=setting,
        comm=world,
        engine="cext",
    )

    f_1 = loss(np.array(mtp_data.parameters, copy=True))

    minimized = ["energy", "forces", "stress"]
    optimizer = LLSOptimizer(loss, optimized=optimized, minimized=minimized)
    optimizer.optimize()

    f_2 = loss(mtp_data.parameters)

    # The bounded fit must not increase the loss and must satisfy confinement.
    assert f_2 <= f_1
    assert (mtp_data.species_coeffs[:, -1] >= 0.0).all()


@pytest.mark.parametrize("level", [4, 6, 8, 10])  # skip level 2 since trivial
def test_mmtp_illconditioned(
    level: int,
    data_path: pathlib.Path,
) -> None:
    """Test that LLS handles ill-conditioned matrices from large radial_coeffs.

    Radial_coeffs can be O(1e3), causing LLS matrix columns to span many orders
    of magnitude.  Without column scaling, lstsq produces catastrophically wrong
    solutions.
    """
    path = data_path / "original/mag"
    mtp_path = path / f"{level:02d}.mmtp"
    if not mtp_path.exists():
        pytest.skip(f"Data file {mtp_path} not found")

    mtp_data = read_mmtp(mtp_path)
    images = read_cfg(path / "mag.cfg", index=":")

    setting = LossSetting(
        energy_weight=1.0,
        forces_weight=0.01,
        stress_weight=0.001,
    )

    rng = np.random.default_rng(42)

    mtp_data.optimized = ["species_coeffs", "radial_coeffs"]
    mtp_data.initialize(rng=rng)

    # Inflate radial_coeffs to O(1e3).
    mtp_data.radial_coeffs *= 1e4
    mtp_data.moment_coeffs[...] = 0.0
    mtp_data.moment_coeffs[0] = 1.0

    loss = LossFunction(
        images,
        mtp_data=mtp_data,
        setting=setting,
        comm=world,
        engine="cext",
    )

    minimized = ["energy", "forces", "stress"]
    f_1 = loss(mtp_data.parameters)

    optimized = ["moment_coeffs", "species_coeffs"]
    optimizer = LLSOptimizer(loss, optimized=optimized, minimized=minimized)

    # Verify the matrix is actually ill-conditioned before scaling.
    optimizer.rank0_basis(mtp_data.parameters)
    optimizer.rank0_gather_data()
    matrix = optimizer._calc_matrix()
    cond = np.linalg.cond(matrix)
    logger.info("Raw matrix cond=%.2e for level %d", cond, level)
    assert cond > 1e10, f"Matrix not ill-conditioned enough: cond={cond:.2e}"

    optimizer.optimize()

    f_2 = loss(mtp_data.parameters)

    assert f_2 < f_1
    msg = f"Loss not well optimized (>1), from {f_1:.6e} to {f_2:.6e} "
    assert f_2 < 1, msg
