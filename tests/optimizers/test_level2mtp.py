"""Tests for `Level2MTPOptimizer`."""

import logging
import pathlib

import numpy as np
import pytest
from ase import Atoms

from motep.calculator import MTP
from motep.io.mlip.cfg import read_cfg
from motep.io.mlip.mtp import read_mmtp, read_mtp
from motep.loss import ErrorPrinter, LossFunction, LossSetting
from motep.optimizers.ideal import NoInteractionOptimizer
from motep.optimizers.level2mtp import Level2MTPOptimizer
from motep.parallel import world
from motep.potentials.mtp.data import MTPData

logger = logging.getLogger(__name__)

_optimized = [["radial_coeffs"], ["radial_coeffs", "species_coeffs"]]

_minimized = [["energy"], ["energy", "forces"], ["energy", "forces", "stress"]]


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


@pytest.mark.parametrize("minimized", _minimized)
@pytest.mark.parametrize("optimized", _optimized)
def test_without_forces_and_stress(
    data_path: pathlib.Path,
    optimized: list[str],
    minimized: list[str],
) -> None:
    """Test if `Level2MTPOptimizer` works for the training data without forces."""
    molecule = 762
    level = 2
    images, mtp_data = make_molecules(molecule, level, data_path)

    for atoms in images:
        for key in ["forces", "stress"]:
            if key in atoms.calc.results:
                del atoms.calc.results[key]

    setting = LossSetting()

    rng = np.random.default_rng(42)

    loss = LossFunction(
        images,
        mtp_data=mtp_data,
        setting=setting,
        comm=world,
    )

    optimizer = Level2MTPOptimizer(loss, optimized=optimized, minimized=minimized)

    mtp_data.optimized = optimized
    mtp_data.initialize(rng=rng)
    optimizer.optimize()
    print()


def test_local_minimum(data_path: pathlib.Path) -> None:
    """Test if the optimized parameters correspond to the local minimum."""
    crystal = "multi"  # test with multiple species
    level = 2
    engine = "cext"
    images, mtp_data = make_crystals(crystal, level, data_path)
    images = images[::100]

    setting = LossSetting(
        energy_weight=1.0,
        forces_weight=0.01,
        stress_weight=0.0,
    )

    rng = np.random.default_rng(42)

    loss = LossFunction(
        images,
        mtp_data=mtp_data,
        setting=setting,
        comm=world,
        engine=engine,
    )

    optimizer = Level2MTPOptimizer(loss)
    mtp_data.initialize(rng=rng)
    optimizer.optimize()
    loss_value_ref = loss(mtp_data.parameters)

    for indices, orig in np.ndenumerate(mtp_data.radial_coeffs):
        for dx in [+1e-6, -1e-6]:
            mtp_data.radial_coeffs[indices] = orig + dx
            loss_value = loss(mtp_data.parameters)
            print(indices, loss_value, loss_value_ref)
            assert loss(mtp_data.parameters) > loss_value_ref
            mtp_data.radial_coeffs[indices] = orig


@pytest.mark.parametrize("level", [2, 4, 6])
@pytest.mark.parametrize("molecule", [762, 291, 14214, 23208])
def test_molecules(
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

    loss = LossFunction(
        images,
        mtp_data=mtp_data,
        setting=setting,
        comm=world,
    )

    optimizer = NoInteractionOptimizer(loss)

    mtp_data.optimized = ["species_coeffs"]
    mtp_data.initialize(rng=rng)
    optimizer.optimize()
    print()

    mtp_data.log()
    f_ref = loss(mtp_data.parameters)  # update paramters
    ErrorPrinter(loss.images).log()

    parameters_ref = np.array(mtp_data.parameters, copy=True)

    optimized = ["radial_coeffs"]

    minimized = ["energy"]
    optimizer = Level2MTPOptimizer(loss, optimized=optimized, minimized=minimized)
    optimizer.optimize()
    print()

    mtp_data.log()
    f_e00 = loss(mtp_data.parameters)  # update paramters
    ErrorPrinter(loss.images).log()

    # Check if `parameters` are updated.
    assert (mtp_data.parameters.size != parameters_ref.size) or (
        not np.allclose(mtp_data.parameters, parameters_ref)
    )

    # Check loss functions
    assert f_e00 < f_ref


@pytest.mark.parametrize("optimized", _optimized)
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
@pytest.mark.parametrize("level", [2, 4])
@pytest.mark.parametrize("crystal", ["noncubic"])
@pytest.mark.parametrize("engine", ["cext"])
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
    """Test `Level2MTPOptimizer` for crystals."""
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

    optimizer = NoInteractionOptimizer(loss)

    mtp_data.optimized = ["species_coeffs"]
    mtp_data.initialize(rng=rng)
    optimizer.optimize()
    print()

    mtp_data.log()
    loss(mtp_data.parameters)  # update parameters
    ErrorPrinter(loss.images).log()

    parameters_ref = np.array(mtp_data.parameters, copy=True)

    minimized = ["energy"]
    optimizer = Level2MTPOptimizer(loss, optimized=optimized, minimized=minimized)
    optimizer.optimize()
    print()

    mtp_data.log()
    f0 = loss(mtp_data.parameters)  # update parameters
    errors0 = ErrorPrinter(loss.images).log()

    # Check if `parameters` are updated.
    parameters = mtp_data.parameters
    assert (parameters.size != parameters_ref.size) or (
        not np.allclose(parameters, parameters_ref)
    )

    minimized = ["energy", "forces"]
    optimizer = Level2MTPOptimizer(loss, optimized=optimized, minimized=minimized)
    optimizer.optimize()
    print()

    mtp_data.log()
    f1 = loss(mtp_data.parameters)  # update parameters
    errors1 = ErrorPrinter(loss.images).log()

    # Check RMSEs
    # When only the RMSE of the energies is minimized, it should be smaller than
    # the value when minimizing the errors of both the energies and the forces.
    assert errors0["energy"]["RMS"] < errors1["energy"]["RMS"]
    assert errors0["forces"]["RMS"] > errors1["forces"]["RMS"]

    minimized = ["energy", "forces", "stress"]
    optimizer = Level2MTPOptimizer(loss, optimized=optimized, minimized=minimized)
    optimizer.optimize()
    print()

    mtp_data.log()
    f2 = loss(mtp_data.parameters)  # update parameters
    errors2 = ErrorPrinter(loss.images).log()

    # Check RMSEs
    assert errors1["stress"]["RMS"] > errors2["stress"]["RMS"]

    # Check loss functions
    # The value should be smaller when all energies, forces, and stress are
    # considered than the value when only part of them are considered.
    # Note that f0 > f1 is not always true because of the stress contribution.
    assert f0 > f2
    assert f1 > f2


@pytest.mark.parametrize("minimized", [["energy"]])
@pytest.mark.parametrize("level", [2, 4])
@pytest.mark.parametrize("crystal", ["noncubic"])
def test_species_coeffs(
    crystal: int,
    level: int,
    minimized: list[str],
    data_path: pathlib.Path,
) -> None:
    """Check if the loss function is smaller when optimizing also `species_coeffs`."""
    images, mtp_data = make_crystals(crystal, level, data_path)
    images = images[::100]

    setting = LossSetting(
        energy_weight=1.0,
        forces_weight=0.0,
        stress_weight=0.0,
    )

    rng = np.random.default_rng(42)

    optimized = ["radial_coeffs", "species_coeffs"]

    mtp_data.optimized = optimized
    mtp_data.initialize(rng=rng)

    loss = LossFunction(
        images,
        mtp_data=mtp_data,
        setting=setting,
        comm=world,
        engine="cext",
    )

    optimizer = NoInteractionOptimizer(loss)

    mtp_data.optimized = ["species_coeffs"]
    mtp_data.initialize(rng=rng)
    optimizer.optimize()
    print()

    mtp_data.log()
    loss(mtp_data.parameters)  # update parameters

    optimized = ["radial_coeffs"]
    optimizer = Level2MTPOptimizer(loss, optimized=optimized, minimized=minimized)
    optimizer.optimize()
    print()

    mtp_data.log()
    f0 = loss(mtp_data.parameters)  # update parameters

    optimized = ["radial_coeffs", "species_coeffs"]
    optimizer = Level2MTPOptimizer(loss, optimized=optimized, minimized=minimized)
    optimizer.optimize()
    print()

    mtp_data.log()
    f1 = loss(mtp_data.parameters)  # update parameters

    # Check loss functions
    assert f0 > f1


@pytest.mark.parametrize("engine", ["cext", "numba"])
@pytest.mark.parametrize("level", [4, 6, 8, 10])
@pytest.mark.parametrize(
    "optimized",
    [["radial_coeffs"], ["radial_coeffs", "species_coeffs"]],
)
def test_mmtp_mgrad(
    engine: str,
    level: int,
    optimized: list[str],
    data_path: pathlib.Path,
) -> None:
    """Test `Level2MTPOptimizer` when magnetic-moment gradients are in the loss.

    The magnetic-moment gradient model is
    ``mgrad = moment_coeffs @ dbdmis + onsite_mgrad(species_coeffs)``
    (with a positive sign, unlike forces).  `Level2MTPOptimizer` fits
    ``radial_coeffs`` (and optionally ``species_coeffs``) while ``moment_coeffs``
    are pinned to the level-2 form, so the ``species_coeffs``/onsite block of the
    LLS problem (inherited from `LLSOptimizerBase`) must be handled correctly.

    We generate self-consistent ``mgrad`` targets from a known level-2 potential,
    perturb the coefficients, and require that LLS recovers a (near-)exact fit
    when ``mgrad`` alone is minimized.  This guards against the bug where the
    onsite contribution to ``mgrad`` is dropped from the matrix/vector, which
    leaves the loss stalling above zero for potentials with an onsite basis.
    """
    path = data_path / "original/mag"
    mtp_path = path / f"{level:02d}.mmtp"
    if not mtp_path.exists():
        pytest.skip(f"Data file {mtp_path} not found")

    mtp_data = read_mmtp(mtp_path)
    images = read_cfg(path / "mag.cfg", index=":")

    rng = np.random.default_rng(42)
    mtp_data.optimized = ["moment_coeffs", "species_coeffs", "radial_coeffs"]
    mtp_data.initialize(rng=rng)

    # Pin `moment_coeffs` to the level-2 form so that an exact `Level2MTP`
    # solution exists for the generated targets.
    mtp_data.scaling = 1.0
    mtp_data.moment_coeffs[...] = 0.0
    mtp_data.moment_coeffs[0] = 1.0

    # Generate self-consistent `mgrad` targets from the known potential.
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
    mtp_data.radial_coeffs[:, :, 0] = rng.standard_normal(
        mtp_data.radial_coeffs[:, :, 0].shape,
    )
    if "species_coeffs" in optimized:
        mtp_data.species_coeffs[...] = rng.standard_normal(
            mtp_data.species_coeffs.shape,
        )

    f_1 = loss(mtp_data.parameters)

    optimizer = Level2MTPOptimizer(loss, optimized=optimized, minimized=["mgrad"])
    optimizer.optimize()

    f_2 = loss(mtp_data.parameters)

    # An exact solution exists, so LLS must reduce the mgrad loss to ~0.
    assert f_2 < f_1
    assert f_2 < 1e-8, f"mgrad loss not minimized: {f_1:.3e} -> {f_2:.3e}"
