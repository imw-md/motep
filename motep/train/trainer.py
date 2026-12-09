"""`motep train`."""

import logging
from pathlib import Path
from pprint import pformat
from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms

from motep.io.mlip.mtp import read_mtp, write_mtp
from motep.io.utils import get_dummy_species, read_images
from motep.loss import ErrorPrinter, LossFunction, LossFunctionBase, LossSetting
from motep.optimizers import make_optimizer
from motep.parallel import DummyMPIComm, world
from motep.potentials.mtp.data import MTPData, get_types
from motep.utils import measure_time

from .setting import load_setting_train

if TYPE_CHECKING:
    from motep.optimizers.base import OptimizerBase

logger = logging.getLogger(__name__)


class Trainer:
    """Trainer."""

    def __init__(
        self,
        mtp_data: MTPData,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
        engine: str = "cext",
        loss: dict | LossSetting | None = None,
        steps: list[dict] | None = None,
        *,
        update_mindist: bool = False,
        update_maxmagmom: bool = False,
        relax_magmoms: bool | None = None,
        comm: DummyMPIComm = world,
    ) -> None:
        """Initialize.

        Parameters
        ----------
        mtp_data : MTPData
            MTPData object with MTP parameters.
        seed : int | None (optional)
            Seed for the random number generator. Disregarded if `rng` is given.
        rng : np.random.Generator | None (optional)
            Pseudo-random-number generator (PRNG) with the NumPy API.
        engine : str (optional)
            Engine name.
        loss : dict | LossSetting | None (optional)
            Dict with settings of the loss function.
        steps : list[dict] | None (optional)
            List of optimization steps.
        comm : MPI.Comm
            MPI.Comm object.
        update_mindist : bool (optional)
            Whether to update min_dist of the MTP potential before training.
        update_maxmagmom : bool (optional)
            Whether to update the maximum magnetic moment of the magnetic MTP
            potential before training.
        relax_magmoms : bool or None (optional)
            Whether to relax magnetic moments.  ``None`` uses mode-based default.

        """
        self.mtp_data = mtp_data

        seed = seed or comm.bcast(np.random.SeedSequence().entropy % (2**32), root=0)
        if seed is not None and comm.rank == 0:
            logger.info("[random seed] = %d", seed)
        self.rng = rng or np.random.default_rng(seed)

        self.engine = engine
        self.loss = LossSetting.from_any(loss)
        self.steps = steps or [{"method": "minimize"}]
        self.comm = comm
        self.should_update_mindist = update_mindist
        self.should_update_maxmagmom = update_maxmagmom
        self.relax_magmoms = relax_magmoms

        self.loss_history: list[list[float]] = []

    def update_mindist(self, images: list[Atoms]) -> None:
        """Update min_dist of the MTP potential."""
        min_dist = np.inf
        for atoms in images:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                d = atoms.get_all_distances(mic=atoms.pbc.any())
            np.fill_diagonal(d, np.inf)
            min_dist = min(min_dist, d.min())
        self.mtp_data.radial_basis.min = min_dist * 0.99

    def update_maxmagmom(self, images: list[Atoms]) -> None:
        """Update the maximum magnetic moment of the magnetic MTP potential.

        The existing shape of ``max`` is preserved: if ``max`` is a scalar, it
        is updated with the global maximum over all species; if ``max`` is a
        per-species array, species present in ``images`` are updated with their
        respective maxima.
        """
        species = list(self.mtp_data.species)
        seen_max = np.zeros(len(species))
        seen = np.zeros(len(species), dtype=bool)
        for atoms in images:
            moms = np.abs(atoms.get_magnetic_moments())
            types = get_types(atoms, species)
            np.maximum.at(seen_max, types, moms)
            seen[types] = True
        seen_max *= 1.01
        basis = self.mtp_data.magnetic_basis
        current = basis.max
        if np.ndim(current) == 0:
            # Scalar: keep scalar, use the global maximum.
            if seen.any():
                basis.max = seen_max[seen].max()
        else:
            # Per-species array: update only species present in `images`.
            updated = np.array(current, dtype=np.float64)
            updated[seen] = seen_max[seen]
            basis.max = updated

    def train(self, images: list[Atoms]) -> LossFunctionBase:
        """Train.

        Parameters
        ----------
        images : list[Atoms]
            List of ASE Atoms objects.

        Returns
        -------
        loss : LossFunctionBase
            LossFunction object after training.

        """
        if self.should_update_mindist:
            self.update_mindist(images)
        if self.should_update_maxmagmom:
            self.update_maxmagmom(images)

        self.loss_history = []

        loss_args = (images, self.mtp_data, self.loss)
        if self.engine == "mlippy":
            from motep.mlippy_loss import MlippyLossFunction

            loss = MlippyLossFunction(*loss_args, comm=self.comm)
        else:
            loss = LossFunction(
                *loss_args,
                engine=self.engine,
                relax_magmoms=self.relax_magmoms,
                comm=self.comm,
            )

        for i, step in enumerate(self.steps):
            with measure_time(f"step {i}: {step['method']}", comm=self.comm):
                if self.comm.rank == 0:
                    logger.info("%s\n", "=" * 72)
                    logger.info(pformat(step))
                    logger.info("")
                    for handler in logger.handlers:
                        handler.flush()

                # Print parameters before optimization.
                self.mtp_data.initialize(self.rng)
                if self.comm.rank == 0:
                    self.mtp_data.log()

                # Instantiate an `Optimizer` class
                optimizer_class = make_optimizer(step["method"])
                optimizer = optimizer_class(loss, **step)
                optimizer.optimize(**step.get("kwargs", {}))
                self.loss_history.append(optimizer.loss_history)
                loss.broadcast_results()
                if self.comm.rank == 0:
                    logger.info("")
                    for handler in logger.handlers:
                        handler.flush()

                    # Print parameters after optimization.
                    self.mtp_data.log()

                    write_mtp(f"intermediate_{i}.mtp", self.mtp_data)

                    ErrorPrinter(loss.images).log()
        return loss


def train_from_setting(filename_setting: str, comm: DummyMPIComm) -> None:
    """Train."""
    setting = load_setting_train(filename_setting)
    if comm.rank == 0:
        logger.info(pformat(setting))
        logger.info("")
        for handler in logger.handlers:
            handler.flush()

    untrained_mtp = str(Path(setting.potentials.initial).resolve())

    species = setting.common.species or None
    images = read_images(
        setting.configurations.training,
        species=species,
        comm=comm,
        title="configurations.training",
    )
    if not setting.common.species:
        species = get_dummy_species(images)

    mtp_data = read_mtp(untrained_mtp)
    mtp_data.species = species

    trainer = Trainer(
        mtp_data,
        seed=setting.common.seed,
        engine=setting.common.engine,
        loss=setting.loss,
        steps=setting.steps,
        update_mindist=setting.update_mindist,
        update_maxmagmom=setting.update_maxmagmom,
        relax_magmoms=setting.common.relax_magmoms,
        comm=comm,
    )
    trainer.train(images)

    if comm.rank == 0:
        logger.info("%s\n", "=" * 72)
        write_mtp(setting.potentials.final, mtp_data)
