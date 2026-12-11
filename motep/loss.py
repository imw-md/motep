"""Loss function."""

import logging
from abc import ABC, abstractmethod
from copy import copy
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from ase import Atoms
from ase.stress import voigt_6_to_full_3x3_stress
from scipy.constants import eV

from motep.calculator import MMTP, MTP, make_calculator
from motep.parallel import DummyMPIComm, world
from motep.potentials.mmtp.data import MagMTPData
from motep.potentials.mtp.data import MTPData
from motep.setting import DataclassFromAny

logger = logging.getLogger(__name__)


@dataclass
class LossSetting(DataclassFromAny):
    """Setting of the loss function."""

    energy_weight: float = 1.0
    forces_weight: float = 0.01
    stress_weight: float = 0.001
    mgrad_weight: float = 0.1
    energy_per_atom: bool = True
    forces_per_atom: bool = True
    stress_times_volume: bool = True
    energy_per_conf: bool = True
    forces_per_conf: bool = True
    stress_per_conf: bool = True


def _calc_errors_from_diff(diff: np.ndarray) -> dict[str, float]:
    if diff.size == 0:
        return {"N": diff.size, "MAX": np.nan, "ABS": np.nan, "RMS": np.nan}
    return {
        "N": diff.size,
        "MAX": np.max(np.abs(diff)),
        "ABS": np.mean(np.abs(diff)),
        "RMS": np.sqrt(np.mean(diff**2)),
    }


class LossFunctionEnergy:
    """Energy contribution to the loss function."""

    def __init__(
        self,
        images: list[Atoms],
        *,
        mtp_data: MTPData,
        energy_per_atom: bool = False,
        energy_per_conf: bool = True,
        comm: DummyMPIComm = world,
    ) -> None:
        """Initialize."""
        self.images = images
        self.mtp_data = mtp_data
        self.energy_per_atom = energy_per_atom
        self.energy_per_conf = energy_per_conf
        self.comm = comm

        numbers_of_atoms = np.fromiter(
            (len(atoms) for atoms in images),
            dtype=float,
            count=len(images),
        )
        self.inverse_numbers_of_atoms = 1.0 / numbers_of_atoms

        self.configuration_weight = np.ones(len(self.images))

    def calculate(self) -> np.float64:
        """Calculate the contribution to the loss function.

        Returns
        -------
        loss : float
            Energy contribution to the loss function.

        """
        ncnf = len(self.images)
        loss_cnf = 0.0
        for i in range(self.comm.rank, ncnf, self.comm.size):
            atoms = self.images[i]
            target = atoms.calc.targets["energy"]
            result = atoms.calc.results["energy"]
            c = self.configuration_weight[i]
            if self.energy_per_atom:
                c *= self.inverse_numbers_of_atoms[i] ** 2
            loss_cnf += c * (result - target) ** 2
        loss_all = self.comm.allreduce(loss_cnf)
        return loss_all / ncnf if self.energy_per_conf else loss_all

    def jac(self) -> npt.NDArray[np.float64]:
        """Calculate the contribution to the loss function Jacobian.

        Returns
        -------
        jac : npt.NDArray[np.float64]
            Energy contribution to the loss function Jacobian.

        """
        ncnf = len(self.images)
        nprm = self.mtp_data.number_of_parameters_optimized
        jac_cnf = np.zeros(nprm)
        jac_all = np.zeros(nprm)
        for i in range(self.comm.rank, ncnf, self.comm.size):
            atoms = self.images[i]
            target = atoms.calc.targets["energy"]
            result = atoms.calc.results["energy"]
            c = self.configuration_weight[i]
            if self.energy_per_atom:
                c *= self.inverse_numbers_of_atoms[i] ** 2
            dedp = atoms.calc.engine.jac_energy(atoms).parameters
            jac_cnf += c * 2.0 * (result - target) * dedp
        self.comm.Allreduce(jac_cnf, jac_all)
        return jac_all / ncnf if self.energy_per_conf else jac_all


class LossFunctionForces:
    """Forces contribution to the loss function.

    Attributes
    ----------
    idcs_frc : npt.NDArray[np.int32]
        Indices of images that have forces.

    """

    def __init__(
        self,
        images: list[Atoms],
        *,
        mtp_data: MTPData,
        forces_per_atom: bool = False,
        forces_per_conf: bool = True,
        comm: DummyMPIComm = world,
    ) -> None:
        """Initialize."""
        self.images = images
        self.mtp_data = mtp_data
        self.forces_per_atom = forces_per_atom
        self.forces_per_conf = forces_per_conf
        self.comm = comm

        numbers_of_atoms = np.fromiter(
            (len(atoms) for atoms in images),
            dtype=float,
            count=len(images),
        )
        self.inverse_numbers_of_atoms = 1.0 / numbers_of_atoms

        self.idcs_frc = np.fromiter(
            (i for i, atoms in enumerate(images) if "forces" in atoms.calc.results),
            dtype=int,
        )

        self.configuration_weight = np.ones(len(self.images))

    def calculate(self) -> np.float64:
        """Calculate the contribution to the loss function.

        Returns
        -------
        loss : float
            Force contribution to the loss function.

        """
        ncnf = len(self.images)
        loss_cnf = 0.0
        for i in range(self.comm.rank, ncnf, self.comm.size):
            if i not in self.idcs_frc:
                continue
            atoms = self.images[i]
            target = atoms.calc.targets["forces"]
            result = atoms.calc.results["forces"]
            c = self.configuration_weight[i]
            if self.forces_per_atom:
                c *= self.inverse_numbers_of_atoms[i]
            loss_cnf += c * np.sum((result - target) ** 2)
        loss_all = self.comm.allreduce(loss_cnf)
        return loss_all / ncnf if self.forces_per_conf else loss_all

    def jac(self) -> npt.NDArray[np.float64]:
        """Calculate the contribution to the loss function Jacobian.

        Returns
        -------
        jac : npt.NDArray[np.float64]
            Force contribution to the loss function Jacobian.

        """
        ncnf = len(self.images)
        jac_cnf = np.zeros(self.mtp_data.number_of_parameters_optimized)
        jac_all = np.zeros(self.mtp_data.number_of_parameters_optimized)
        for i in range(self.comm.rank, ncnf, self.comm.size):
            if i not in self.idcs_frc:
                continue
            atoms = self.images[i]
            target = atoms.calc.targets["forces"]
            result = atoms.calc.results["forces"]
            c = self.configuration_weight[i]
            if self.forces_per_atom:
                c *= self.inverse_numbers_of_atoms[i]
            dfdp = atoms.calc.engine.jac_forces(atoms).parameters
            jac_cnf += c * 2.0 * np.sum((result - target) * dfdp, axis=(-2, -1))
        self.comm.Allreduce(jac_cnf, jac_all)
        return jac_all / ncnf if self.forces_per_conf else jac_all


class LossFunctionStress:
    """Stress contribution to the loss function.

    Attributes
    ----------
    idcs_str : npt.NDArray[np.int32]
        Indices of images that have 3D cells.

    """

    def __init__(
        self,
        images: list[Atoms],
        mtp_data: MTPData,
        *,
        stress_times_volume: bool = False,
        stress_per_conf: bool = True,
        energy_per_atom: bool = False,
        comm: DummyMPIComm = world,
    ) -> None:
        """Initialize."""
        self.images = images
        self.mtp_data = mtp_data
        self.stress_times_volume = stress_times_volume
        self.stress_per_conf = stress_per_conf
        self.energy_per_atom = energy_per_atom
        self.comm = comm

        self.idcs_str = np.fromiter(
            (i for i, atoms in enumerate(images) if "stress" in atoms.calc.results),
            dtype=int,
        )

        self.volumes = np.fromiter(
            (atoms.cell.volume for atoms in images),
            dtype=float,
            count=len(images),
        )

        numbers_of_atoms = np.fromiter(
            (len(atoms) for atoms in images),
            dtype=float,
            count=len(images),
        )
        self.inverse_numbers_of_atoms = 1.0 / numbers_of_atoms

        self.configuration_weight = np.ones(len(self.images))

    def calculate(self) -> np.float64:
        """Calculate the contribution to the loss function.

        Returns
        -------
        loss : float
            Stress contribution to the loss function.

        """
        ncnf = len(self.images)
        f = voigt_6_to_full_3x3_stress
        loss_cnf = 0.0
        for i in range(self.comm.rank, ncnf, self.comm.size):
            if i not in self.idcs_str:
                continue
            atoms = self.images[i]
            target = atoms.calc.targets["stress"]
            result = atoms.calc.results["stress"]
            c = self.configuration_weight[i]
            if self.stress_times_volume:
                c *= self.volumes[i] ** 2
                if self.energy_per_atom:
                    c *= self.inverse_numbers_of_atoms[i] ** 2
            loss_cnf += c * np.sum((f(target - result)) ** 2)
        loss_all = self.comm.allreduce(loss_cnf)
        return loss_all / ncnf if self.stress_per_conf else loss_all

    def jac(self) -> npt.NDArray[np.float64]:
        """Calculate the contribution to the loss function Jacobian.

        Returns
        -------
        jac : npt.NDArray[np.float64]
            Stress contribution to the loss function Jacobian.

        """
        ncnf = len(self.images)
        f = voigt_6_to_full_3x3_stress
        jac_cnf = np.zeros(self.mtp_data.number_of_parameters_optimized)
        jac_all = np.zeros(self.mtp_data.number_of_parameters_optimized)
        for i in range(self.comm.rank, ncnf, self.comm.size):
            if i not in self.idcs_str:
                continue
            atoms = self.images[i]
            target = atoms.calc.targets["stress"]
            result = atoms.calc.results["stress"]
            c = self.configuration_weight[i]
            if self.stress_times_volume:
                c *= self.volumes[i] ** 2
                if self.energy_per_atom:
                    c *= self.inverse_numbers_of_atoms[i] ** 2
            dsdp = atoms.calc.engine.jac_stress(atoms).parameters
            jac_cnf += c * 2.0 * np.sum(f(result - target) * dsdp, axis=(-2, -1))
        self.comm.Allreduce(jac_cnf, jac_all)
        return jac_all / len(self.images) if self.stress_per_conf else jac_all


class LossFunctionMgrad:
    """Magnetic moments gradients contribution to the loss function.

    Attributes
    ----------
    idcs_mmg : npt.NDArray[np.int32]
        Indices of images that have magmoms.

    """

    def __init__(
        self,
        images: list[Atoms],
        *,
        mtp_data: MTPData,
        mgrad_per_atom: bool = False,
        mgrad_per_conf: bool = True,
        comm: DummyMPIComm = world,
    ) -> None:
        """Initialize."""
        self.images = images
        self.mtp_data = mtp_data
        self.mgrad_per_atom = mgrad_per_atom
        self.mgrad_per_conf = mgrad_per_conf
        self.comm = comm

        numbers_of_atoms = np.fromiter(
            (len(atoms) for atoms in images),
            dtype=float,
            count=len(images),
        )
        self.inverse_numbers_of_atoms = 1.0 / numbers_of_atoms

        self.idcs_mgd = np.fromiter(
            (i for i, atoms in enumerate(images) if "mgrad" in atoms.calc.results),
            dtype=int,
        )

        self.configuration_weight = np.ones(len(self.images))

    def calculate(self) -> np.float64:
        """Calculate the contribution to the loss function.

        Returns
        -------
        loss : float
            Force contribution to the loss function.

        """
        ncnf = len(self.images)
        loss_cnf = 0.0
        for i in range(self.comm.rank, ncnf, self.comm.size):
            if i not in self.idcs_mgd:
                continue
            atoms = self.images[i]
            target = atoms.calc.targets["mgrad"]
            result = atoms.calc.results["mgrad"]
            c = self.configuration_weight[i]
            if self.mgrad_per_atom:
                c *= self.inverse_numbers_of_atoms[i]
            loss_cnf += c * np.sum((result - target) ** 2)
        loss_all = self.comm.allreduce(loss_cnf)
        return loss_all / ncnf if self.mgrad_per_conf else loss_all

    def jac(self) -> npt.NDArray[np.float64]:
        """Calculate the contribution to the loss function Jacobian.

        Returns
        -------
        jac : npt.NDArray[np.float64]
            Force contribution to the loss function Jacobian.

        """
        ncnf = len(self.images)
        jac_cnf = np.zeros(self.mtp_data.number_of_parameters_optimized)
        jac_all = np.zeros(self.mtp_data.number_of_parameters_optimized)
        for i in range(self.comm.rank, ncnf, self.comm.size):
            if i not in self.idcs_mgd:
                continue
            atoms = self.images[i]
            target = atoms.calc.targets["mgrad"]
            result = atoms.calc.results["mgrad"]
            c = self.configuration_weight[i]
            if self.mgrad_per_atom:
                c *= self.inverse_numbers_of_atoms[i]
            dmdp = atoms.calc.engine.jac_mgrad(atoms).parameters
            jac_cnf += c * 2.0 * np.sum((result - target) * dmdp, axis=-1)
        self.comm.Allreduce(jac_cnf, jac_all)
        return jac_all / ncnf if self.mgrad_per_conf else jac_all


class LossFunctionBase(ABC):
    """Loss function."""

    def __init__(
        self,
        images: list[Atoms],
        mtp_data: MTPData,
        setting: LossSetting,
        *,
        comm: DummyMPIComm = world,
    ) -> None:
        """Loss function.

        Parameters
        ----------
        images : list[Atoms]
            List of ASE Atoms objects for the training dataset.
        mtp_data : :class:`motep.initializer.MTPData`
            :class:`motep.initializer.MTPData` object.
        setting : :class:`motep.setting.LossSetting`
            Setting of the loss function.
        comm : MPI.Comm
            MPI.Comm object.

        Notes
        -----
        This class creates a lightweight shallow copy of the provided Atoms
        objects. Atomic positions and arrays are treated as immutable and are
        shared with the input. Only the calculator is replaced internally.

        """
        self.images = [copy(_) for _ in images]
        self.mtp_data = mtp_data
        self.setting = setting
        self.comm = comm

        self.loss_energy = LossFunctionEnergy(
            self.images,
            mtp_data=self.mtp_data,
            energy_per_atom=self.setting.energy_per_atom,
            energy_per_conf=self.setting.energy_per_conf,
            comm=self.comm,
        )
        self.loss_forces = LossFunctionForces(
            self.images,
            mtp_data=self.mtp_data,
            forces_per_atom=self.setting.forces_per_atom,
            forces_per_conf=self.setting.forces_per_conf,
            comm=self.comm,
        )
        self.loss_stress = LossFunctionStress(
            self.images,
            mtp_data=self.mtp_data,
            stress_times_volume=self.setting.stress_times_volume,
            stress_per_conf=self.setting.stress_per_conf,
            energy_per_atom=self.setting.energy_per_atom,
            comm=self.comm,
        )
        self.loss_mgrad = LossFunctionMgrad(
            self.images,
            mtp_data=self.mtp_data,
            mgrad_per_atom=self.setting.forces_per_atom,
            mgrad_per_conf=self.setting.forces_per_conf,
            comm=self.comm,
        )

    @abstractmethod
    def __call__(self, parameters: npt.NDArray[np.float64]) -> np.float64:
        """Evaluate the loss function."""

    def _run_calculations(self) -> None:
        """Run energies/forces/stress calculations."""
        ncnf = len(self.images)
        for i in range(self.comm.rank, ncnf, self.comm.size):
            self.images[i].get_potential_energy()

    def _run_jac_calculations(self, *, radial: bool = True) -> None:
        """Run Jacobian passes, populating engine basis data on each image."""
        ncnf = len(self.images)
        for i in range(self.comm.rank, ncnf, self.comm.size):
            atoms = self.images[i]
            calc = atoms.calc
            if isinstance(calc, MMTP):
                mgrad = "mgrad" in calc.targets
                calc.compute_jacobian(atoms, mgrad=mgrad, radial=radial)
            else:
                calc.compute_jacobian(atoms, radial=radial)

    def broadcast_results(self) -> None:
        """Broadcast data."""
        size = self.comm.size
        ncnf = len(self.images)
        for i in range(ncnf):
            results = self.images[i].calc.results
            results.update(self.comm.bcast(results, root=i % size))

    def gather_data(self) -> None:
        """Gather data to root process."""
        rank = self.comm.rank
        size = self.comm.size
        ncnf = len(self.images)
        if rank == 0:
            for i in range(ncnf):
                root = i % size
                if root != 0 and hasattr(self.images[i].calc, "engine"):
                    calc: MTP = self.images[i].calc
                    engine = calc.engine
                    engine.mbd = self.comm.recv(source=root, tag=i + ncnf)
                    engine.rbd = self.comm.recv(source=root, tag=i + 2 * ncnf)
                    cache = self.comm.recv(source=root, tag=i + 3 * ncnf)
                    for name, value in cache.items():
                        setattr(engine, name, value)
        else:
            for i in range(rank, ncnf, size):
                if hasattr(self.images[i].calc, "engine"):
                    calc: MTP = self.images[i].calc
                    engine = calc.engine
                    self.comm.send(engine.mbd, dest=0, tag=i + ncnf)
                    self.comm.send(engine.rbd, dest=0, tag=i + 2 * ncnf)
                    cache = {
                        "_jac_valid": engine._jac_valid,
                        "_radial_valid": engine._radial_valid,
                    }
                    if hasattr(engine, "_mgrad_valid"):
                        cache["_mgrad_valid"] = engine._mgrad_valid
                    self.comm.send(cache, dest=0, tag=i + 3 * ncnf)

    def _sum_loss(self) -> float:
        return (
            self.setting.energy_weight * self.loss_energy.calculate()
            + self.setting.forces_weight * self.loss_forces.calculate()
            + self.setting.stress_weight * self.loss_stress.calculate()
            + self.setting.mgrad_weight * self.loss_mgrad.calculate()
        )

    def calc_loss_function(self) -> float:
        """Calculate the value of the loss function.

        Returns
        -------
        float

        """
        self._run_calculations()
        return self._sum_loss()

    def _sum_jac(self) -> npt.NDArray[np.float64]:
        """Weighted sum of the per-property Jacobians (basis data must be current)."""
        jac = self.setting.energy_weight * self.loss_energy.jac()
        if self.loss_forces.idcs_frc.size and self.setting.forces_weight:
            jac += self.setting.forces_weight * self.loss_forces.jac()
        if self.loss_stress.idcs_str.size and self.setting.stress_weight:
            jac += self.setting.stress_weight * self.loss_stress.jac()
        if self.loss_mgrad.idcs_mgd.size and self.setting.mgrad_weight:
            jac += self.setting.mgrad_weight * self.loss_mgrad.jac()
        return jac

    def linear_block_size(self) -> int:
        """Size of the linear (moment + species) blocks of the parameters."""
        slices = self.mtp_data.parameter_slices()
        linear = ("moment_coeffs", "species_coeffs")
        return sum(slices[k].stop - slices[k].start for k in linear if k in slices)

    def gauss_newton_system(
        self,
        parameters: npt.NDArray[np.float64] | None,
        *,
        linear: bool = False,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], float]:
        """Accumulate the Gauss-Newton normal equations of the data misfit.

        The loss is a weighted sum of squared residuals; with ``J`` the
        Jacobian of the weighted residuals with respect to the optimized
        parameters, this returns ``(hess, grad, loss)`` where ``grad = 2 Jᵀr``
        equals :meth:`jac` and ``hess = 2 JᵀJ`` is the (positive-semidefinite)
        Gauss-Newton approximation of the loss Hessian. ``J`` itself is never
        materialized: each rank accumulates the contributions of its own
        images from the engine's analytic per-target Jacobians, and the
        results are summed with one ``Allreduce`` per array, so the
        communication volume is independent of the dataset size.

        With ``linear`` only the leading linear (moment + species) block is
        assembled, from a Jacobian pass that may skip the radial-coefficient
        derivatives: ``hess`` is ``H_LL`` and ``grad`` is ``g_L``.

        Returns
        -------
        tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], float]
            ``(hess, grad, loss)``.

        """
        parameters = self.comm.bcast(parameters, root=0)
        # A Jacobian pass must populate the engine basis data consumed below by
        # ``jac_energy``/``jac_forces``/...; the efs-only ``__call__`` does not.
        # ``calc_basis`` runs that pass (the loss engines are train-mode) and
        # returns the loss at the same parameters.
        loss_value = self.calc_basis(parameters, radial=not linear)

        ncnf = len(self.images)
        if linear:
            nprm = self.linear_block_size()
        else:
            nprm = self.mtp_data.number_of_parameters_optimized
        hess_cnf = np.zeros((nprm, nprm))
        grad_cnf = np.zeros(nprm)
        # Some BLAS backends raise spurious float warnings from ``matmul`` even
        # for finite operands; the accumulated arrays are validated by tests.
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            for i in range(self.comm.rank, ncnf, self.comm.size):
                for coeff, jac, residual in self._residual_blocks(i, radial=not linear):
                    jac_mat = np.ascontiguousarray(jac.reshape(nprm, -1))
                    grad_cnf += (2.0 * coeff) * (jac_mat @ residual.ravel())
                    hess_cnf += (2.0 * coeff) * (jac_mat @ jac_mat.T)
        hess_all = np.empty_like(hess_cnf)
        grad_all = np.empty_like(grad_cnf)
        self.comm.Allreduce(hess_cnf, hess_all)
        self.comm.Allreduce(grad_cnf, grad_all)
        return hess_all, grad_all, loss_value

    def _residual_blocks(
        self,
        i: int,
        *,
        radial: bool = True,
    ) -> list[tuple[float, npt.NDArray[np.float64], npt.NDArray[np.float64]]]:
        """``(coeff, jac, residual)`` per active target for configuration ``i``.

        ``coeff`` is the per-residual squared-error weight (so ``loss`` over
        this image is ``sum coeff * residual**2``), ``jac`` the engine's
        analytic Jacobian of that property with respect to the optimized
        parameters, and ``residual`` the ``result - target`` difference. The
        weights mirror those applied in the ``LossFunction*.calculate`` methods
        so that ``2 Jᵀr`` reproduces :meth:`jac`.

        Returns
        -------
        list[tuple[float, npt.NDArray, npt.NDArray]]
            One ``(coeff, jac, residual)`` per active target type.

        """
        builders = (
            self._block_energy,
            self._block_forces,
            self._block_stress,
            self._block_mgrad,
        )
        return [
            block
            for build in builders
            if (block := build(i, radial=radial)) is not None
        ]

    def _block_energy(
        self,
        i: int,
        *,
        radial: bool = True,
    ) -> tuple[float, np.ndarray, np.ndarray] | None:
        ls = self.loss_energy
        if not self.setting.energy_weight:
            return None
        atoms = self.images[i]
        c = self.setting.energy_weight * ls.configuration_weight[i]
        if ls.energy_per_atom:
            c *= ls.inverse_numbers_of_atoms[i] ** 2
        if ls.energy_per_conf:
            c /= len(self.images)
        residual = np.atleast_1d(
            atoms.calc.results["energy"] - atoms.calc.targets["energy"],
        )
        return (
            c,
            atoms.calc.engine.jac_energy(atoms, radial=radial).parameters,
            residual,
        )

    def _block_forces(
        self,
        i: int,
        *,
        radial: bool = True,
    ) -> tuple[float, np.ndarray, np.ndarray] | None:
        ls = self.loss_forces
        if not self.setting.forces_weight or i not in ls.idcs_frc:
            return None
        atoms = self.images[i]
        c = self.setting.forces_weight * ls.configuration_weight[i]
        if ls.forces_per_atom:
            c *= ls.inverse_numbers_of_atoms[i]
        if ls.forces_per_conf:
            c /= len(self.images)
        residual = atoms.calc.results["forces"] - atoms.calc.targets["forces"]
        return (
            c,
            atoms.calc.engine.jac_forces(atoms, radial=radial).parameters,
            residual,
        )

    def _block_stress(
        self,
        i: int,
        *,
        radial: bool = True,
    ) -> tuple[float, np.ndarray, np.ndarray] | None:
        ls = self.loss_stress
        if not self.setting.stress_weight or i not in ls.idcs_str:
            return None
        atoms = self.images[i]
        full = voigt_6_to_full_3x3_stress
        c = self.setting.stress_weight * ls.configuration_weight[i]
        if ls.stress_times_volume:
            c *= ls.volumes[i] ** 2
            if ls.energy_per_atom:
                c *= ls.inverse_numbers_of_atoms[i] ** 2
        if ls.stress_per_conf:
            c /= len(self.images)
        residual = full(atoms.calc.results["stress"]) - full(
            atoms.calc.targets["stress"],
        )
        return (
            c,
            atoms.calc.engine.jac_stress(atoms, radial=radial).parameters,
            residual,
        )

    def _block_mgrad(
        self,
        i: int,
        *,
        radial: bool = True,
    ) -> tuple[float, np.ndarray, np.ndarray] | None:
        ls = self.loss_mgrad
        if not self.setting.mgrad_weight or i not in ls.idcs_mgd:
            return None
        atoms = self.images[i]
        c = self.setting.mgrad_weight * ls.configuration_weight[i]
        if ls.mgrad_per_atom:
            c *= ls.inverse_numbers_of_atoms[i]
        if ls.mgrad_per_conf:
            c /= len(self.images)
        residual = atoms.calc.results["mgrad"] - atoms.calc.targets["mgrad"]
        return c, atoms.calc.engine.jac_mgrad(atoms, radial=radial).parameters, residual


class ErrorPrinter:
    """Printer of errors for energy, forces, and stress.

    Attributes
    ----------
    idcs_frc : npt.NDArray[np.int32]
        Indices of images that have target forces.
    idcs_str : npt.NDArray[np.int32]
        Indices of images that have target stress.

    """

    def __init__(self, images: list[Atoms]) -> None:
        """Initialize `ErrorPrinter`.

        Parameters
        ----------
        images : list[Atoms]
            List of ASE Atoms objects with calculated results and targets.
            Assumes that targets are stored in `atoms.calc.targets`.

        """
        self.images = images

        # Calculate indices of images with specific properties
        self.idcs_frc = np.fromiter(
            (i for i, atoms in enumerate(images) if "forces" in atoms.calc.targets),
            dtype=int,
        )
        self.idcs_str = np.fromiter(
            (i for i, atoms in enumerate(images) if "stress" in atoms.calc.targets),
            dtype=int,
        )
        self.idcs_mgr = np.fromiter(
            (i for i, atoms in enumerate(images) if "mgrad" in atoms.calc.targets),
            dtype=int,
        )

    def _calc_errors_energy(self) -> dict[str, float]:
        iterable = (
            atoms.calc.results["energy"] - atoms.calc.targets["energy"]
            for atoms in self.images
        )
        return _calc_errors_from_diff(np.fromiter(iterable, dtype=float))

    def _calc_errors_energy_per_atom(self) -> dict[str, float]:
        iterable = (
            ((atoms.calc.results["energy"] - atoms.calc.targets["energy"]) / len(atoms))
            for atoms in self.images
        )
        return _calc_errors_from_diff(np.fromiter(iterable, dtype=float))

    def _calc_errors_forces(self) -> dict[str, float]:
        iterable = (
            self.images[i].calc.results["forces"][j, k]
            - self.images[i].calc.targets["forces"][j, k]
            for i in self.idcs_frc
            for j in range(len(self.images[i]))
            for k in range(3)
        )
        return _calc_errors_from_diff(np.fromiter(iterable, dtype=float))

    def _calc_errors_stress(self) -> dict[str, float]:
        f = voigt_6_to_full_3x3_stress
        iterable = (
            f(self.images[i].calc.results["stress"])[j, k]
            - f(self.images[i].calc.targets["stress"])[j, k]
            for i in self.idcs_str
            for j in range(3)
            for k in range(3)
        )
        return _calc_errors_from_diff(np.fromiter(iterable, dtype=float))

    def _calc_errors_mgrad(self) -> dict[str, float]:
        iterable = (
            self.images[i].calc.results["mgrad"][j]
            - self.images[i].calc.targets["mgrad"][j]
            for i in self.idcs_mgr
            for j in range(len(self.images[i]))
        )
        return _calc_errors_from_diff(np.fromiter(iterable, dtype=float))

    def calculate(self) -> dict[str, dict[str, float]]:
        """Calculate errors.

        The properties should be computed before called.

        Returns
        -------
        dict[str, dict[str, float]]
            Errors for the properties.

        """
        errors = {}
        errors["energy"] = self._calc_errors_energy()
        errors["energy_per_atom"] = self._calc_errors_energy_per_atom()
        errors["forces"] = self._calc_errors_forces()
        errors["stress"] = self._calc_errors_stress()  # eV/Ang^3
        errors["mgrad"] = self._calc_errors_mgrad()
        return errors

    def log(self, logger: logging.Logger = logger) -> dict[str, dict[str, float]]:
        """Log errors.

        Returns
        -------
        errors : dict[str, dict[str, float]]
            Errors.

        """
        errors = self.calculate()

        key0 = "energy"
        logger.info("Energy (eV):")
        logger.info("    Errors checked for %s configurations", errors[key0]["N"])
        for key1 in ["MAX", "ABS", "RMS"]:
            logger.info("    %s error: %s", key1, errors[key0][key1])
        logger.info("")

        key0 = "energy_per_atom"
        logger.info("Energy per atom (eV/atom):")
        logger.info("    Errors checked for %s configurations", errors[key0]["N"])
        for key1 in ["MAX", "ABS", "RMS"]:
            logger.info("    %s error: %s", key1, errors[key0][key1])
        logger.info("")

        key0 = "forces"
        logger.info("Forces per component (eV/angstrom):")
        logger.info("    Errors checked for %s atoms", errors[key0]["N"] // 3)
        for key1 in ["MAX", "ABS", "RMS"]:
            logger.info("    %s error: %s", key1, errors[key0][key1])
        logger.info("")

        key0 = "stress"
        logger.info("Stress per component (GPa):")
        logger.info("    Errors checked for %s configurations", errors[key0]["N"] // 9)
        for key1 in ["MAX", "ABS", "RMS"]:
            logger.info("    %s error: %s", key1, errors[key0][key1] * eV * 1e21)
        logger.info("")

        if self.idcs_mgr.size == 0:
            return errors

        key0 = "mgrad"
        logger.info("Magnetic gradient (eV/mu_B):")
        logger.info("    Errors checked for %s configurations", errors[key0]["N"])
        for key1 in ["MAX", "ABS", "RMS"]:
            logger.info("    %s error: %s", key1, errors[key0][key1])
        logger.info("")

        return errors


class LossFunction(LossFunctionBase):
    """Loss function."""

    def __init__(
        self,
        *args: tuple,
        engine: str = "cext",
        relax_magmoms: bool | None = None,
        **kwargs: dict,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.engine = engine
        is_magnetic = isinstance(self.mtp_data, MagMTPData)
        for atoms in self.images:
            targets = atoms.calc.results
            mode = "train_mgrad" if is_magnetic and "mgrad" in targets else "train"
            atoms.calc = make_calculator(
                self.mtp_data,
                engine=self.engine,
                mode=mode,
                relax_magmoms=relax_magmoms,
                static_geometry=True,
            )
            atoms.calc.targets = targets
            # Special handling of magmoms, since they can be both results and input
            if "magmoms" in targets:
                atoms.set_initial_magnetic_moments(targets["magmoms"])

    def __call__(self, parameters: list[float]) -> float:
        """Evaluate the loss function."""
        parameters = self.comm.bcast(parameters, root=0)
        self.mtp_data.parameters = parameters
        for atoms in self.images:
            atoms.calc.update_parameters(self.mtp_data)
        return self.calc_loss_function()

    def _jacobian_pass(self, parameters: list[float], *, radial: bool = True) -> None:
        parameters = self.comm.bcast(parameters, root=0)
        self.mtp_data.parameters = parameters
        for atoms in self.images:
            atoms.calc.update_parameters(self.mtp_data)
        self._run_jac_calculations(radial=radial)

    def calc_basis(self, parameters: list[float], *, radial: bool = True) -> float:
        """Populate engine basis data and return the loss value.

        ``radial=False`` may skip the radial-coefficient Jacobian.
        """
        self._jacobian_pass(parameters, radial=radial)
        return self._sum_loss()

    def jac(self, parameters: list[float]) -> npt.NDArray[np.float64]:
        """Populate engine basis data and return the summed loss Jacobian."""
        self._jacobian_pass(parameters)
        return self._sum_jac()

    def loss_and_jac(
        self, parameters: list[float]
    ) -> tuple[float, npt.NDArray[np.float64]]:
        """Return ``(loss, jac)`` from a single Jacobian pass."""
        self._jacobian_pass(parameters)
        return self._sum_loss(), self._sum_jac()
