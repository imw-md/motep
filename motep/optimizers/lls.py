"""Module for the optimizer based on linear least squares (LLS)."""

import logging
from abc import abstractmethod
from math import sqrt
from typing import Any

import numpy as np
import numpy.typing as npt
from ase.stress import voigt_6_to_full_3x3_stress
from scipy.optimize import lsq_linear
from scipy.optimize._optimize import OptimizeResult

from motep.loss import LossFunctionBase
from motep.optimizers.base import ParallelOptimizerBase
from motep.optimizers.scipy import Callback
from motep.potentials.mtp.data import get_types

logger = logging.getLogger(__name__)


class LLSOptimizerBase(ParallelOptimizerBase):
    """Abstract base class for linear optimizers.

    - :class:`LLSOptimizer`
    - :class:`~motep.optimizers.level2mtp.Level2MTPOptimizer`

    Attributes
    ----------
    minimized : list[str]
        Properties whose errors are minimized. The elements must be some of
        ``energy``, ``forces``, ``stress``, and ``mgrad`` (magnetic moment
        gradients, for magnetic potentials).
        Default: ``["energy", "forces", "stress", "mgrad"]``.

    """

    def __init__(
        self,
        loss: LossFunctionBase,
        *,
        minimized: list[str] | None = None,
        **kwargs: dict[str, Any],
    ) -> None:
        """Initialize the optimizer."""
        super().__init__(loss=loss, **kwargs)
        if minimized is None:
            minimized = ["energy", "forces", "stress", "mgrad"]
        self.minimized = minimized

    @abstractmethod
    def _calc_matrix(self) -> np.ndarray:
        """Calculate the matrix for linear least squares (LLS)."""

    def _calc_matrix_species_coeffs(self) -> np.ndarray:
        loss = self.loss
        images = loss.images
        setting = loss.setting
        tmp = []
        if "energy" in self.minimized:
            v = self._calc_matrix_energies_species_coeffs()
            tmp.append(np.sqrt(setting.energy_weight) * v)
        # `species_coeffs` do not affect forces and stresses,
        # and therefore the corresponding sub-mattrices should be zero-filled.
        nsc = loss.mtp_data.species_coeffs.size
        if "forces" in self.minimized:
            idcs_frc = self.loss.loss_forces.idcs_frc
            nforces = sum(images[i].calc.targets["forces"].size for i in idcs_frc)
            shape = (nforces, nsc)
            tmp.append(np.zeros(shape))
        if "stress" in self.minimized:
            idcs_str = self.loss.loss_stress.idcs_str
            shape = (9 * idcs_str.size, nsc)
            tmp.append(np.zeros(shape))
        # For magnetic potentials, `species_coeffs` do affect the
        # magnetic-moment gradients through the onsite energy.
        if "mgrad" in self.minimized:
            v = self._calc_matrix_mgrad_species_coeffs()
            tmp.append(np.sqrt(setting.mgrad_weight) * v)
        return np.vstack(tmp)

    def _calc_matrix_energies_species_coeffs(self) -> np.ndarray:
        images = self.loss.images
        species = self.loss.mtp_data.species
        sc_shape = self.loss.mtp_data.species_coeffs.shape  # (spc,) or (spc, obs)
        nsc = self.loss.mtp_data.species_coeffs.size
        matrix = np.zeros((len(images), nsc))
        for i, atoms in enumerate(images):
            engine = atoms.calc.engine
            if len(sc_shape) > 1:
                # MMTP: sum phi_k(m_i) per species — stored in mbd.onsite_phi (natoms, obs)
                itypes = get_types(atoms, species)
                dedsc = np.zeros(sc_shape)
                for atom_i, itype in enumerate(itypes):
                    dedsc[itype] += engine.mbd.onsite_phi[atom_i]
                matrix[i] = dedsc.ravel()
            else:
                # MTP: phi_0 = 1, so dE/dc_s = count of species s
                for j, s in enumerate(species):
                    matrix[i, j] = list(atoms.numbers).count(s)
        if self.loss.setting.energy_per_atom:
            matrix *= self.loss.loss_energy.inverse_numbers_of_atoms[:, None]
        if self.loss.setting.energy_per_conf:
            matrix /= sqrt(len(images))
        return matrix

    def _calc_matrix_mgrad_species_coeffs(self) -> np.ndarray:
        images = self.loss.images
        idcs_mmg = self.loss.loss_mgrad.idcs_mgd
        species = self.loss.mtp_data.species
        sc_shape = self.loss.mtp_data.species_coeffs.shape  # (spc,) or (spc, obs)
        nsc = self.loss.mtp_data.species_coeffs.size
        inverse_numbers_of_atoms = self.loss.loss_mgrad.inverse_numbers_of_atoms
        nrows = sum(len(images[i]) for i in idcs_mmg)
        matrix = np.zeros((nrows, *sc_shape))  # (natoms, spc[, obs])
        row = 0
        for i in idcs_mmg:
            atoms = images[i]
            itypes = get_types(atoms, species)
            block = matrix[row : row + len(atoms)]  # view, (natoms_i, spc[, obs])
            # onsite mgrad: dmgrad_a/dc_{s,k} = onsite_dphi[a, k] for s == s(a).
            block[np.arange(len(atoms)), itypes] = atoms.calc.engine.mbd.onsite_dphi
            if self.loss.setting.forces_per_atom:
                block *= sqrt(inverse_numbers_of_atoms[i])
            row += len(atoms)
        matrix = matrix.reshape(nrows, nsc)
        if self.loss.setting.forces_per_conf:
            matrix /= sqrt(len(images))
        return matrix

    def _calc_vector(self) -> np.ndarray:
        """Calculate the vector for linear least squares (LLS).

        Returns
        -------
        np.ndarray

        """
        setting = self.loss.setting
        tmp = []
        if "energy" in self.minimized:
            tmp.append(np.sqrt(setting.energy_weight) * self._calc_vector_energy())
        if "forces" in self.minimized:
            tmp.append(np.sqrt(setting.forces_weight) * self._calc_vector_forces())
        if "stress" in self.minimized:
            tmp.append(np.sqrt(setting.stress_weight) * self._calc_vector_stress())
        if "mgrad" in self.minimized:
            tmp.append(np.sqrt(setting.mgrad_weight) * self._calc_vector_mgrad())
        return np.hstack(tmp)

    def _calc_vector_energy(self) -> np.ndarray:
        """Calculate energies of Atoms objects.

        Returns
        -------
        energies : np.ndarray
            Array of interaction energies of the Atoms objects.
            If the key `species_coeffs` is not in `optimized`, this is the
            energies due to interactions among atoms without site energies.
            Otherwise, this is the raw energies including site energies.

        """
        loss = self.loss
        mtp_data = loss.mtp_data
        images = loss.images
        species: list[int] = mtp_data.species

        energies = self._calc_target_energies()
        if "species_coeffs" not in self.optimized:
            sc = mtp_data.species_coeffs
            if sc.ndim == 1:
                # MTP: phi_0 = 1, contribution is sum_i c_{s(i)}
                iterable = (
                    np.add.reduce(sc[get_types(atoms, species)]) for atoms in images
                )
            else:
                # MMTP: contribution is sum_i sum_k c_{s(i),k} * phi_k(m_i)
                iterable = (
                    np.sum(
                        sc[get_types(atoms, species)] * atoms.calc.engine.mbd.onsite_phi
                    )
                    for atoms in images
                )
            energies -= np.fromiter(iterable, dtype=float, count=len(images))
        if self.loss.setting.energy_per_atom:
            energies *= self.loss.loss_energy.inverse_numbers_of_atoms
        if self.loss.setting.energy_per_conf:
            energies /= sqrt(len(images))
        return energies

    def _calc_target_energies(self) -> np.ndarray:
        """Calculate the target energies.

        Returns
        -------
        np.ndarray

        """
        images = self.loss.images
        return np.fromiter(
            (atoms.calc.targets["energy"] for atoms in images),
            dtype=float,
            count=len(images),
        )

    def _calc_vector_forces(self) -> np.ndarray:
        if not self.loss.loss_forces.idcs_frc.size:
            return np.empty(0)
        key = "forces"
        images = self.loss.images
        idcs_frc = self.loss.loss_forces.idcs_frc
        if self.loss.setting.forces_per_atom:
            vector = -1.0 * np.hstack(
                [
                    (
                        images[i].calc.targets[key]
                        * sqrt(self.loss.loss_forces.inverse_numbers_of_atoms[i])
                    ).flat
                    for i in idcs_frc
                ],
            )
        else:
            vector = -1.0 * np.hstack(
                [images[i].calc.targets[key].flat for i in idcs_frc],
            )
        if self.loss.setting.forces_per_conf:
            vector /= sqrt(len(images))
        return vector

    def _calc_vector_stress(self) -> np.ndarray:
        key = "stress"
        images = self.loss.images
        idcs_str = self.loss.loss_stress.idcs_str
        f = voigt_6_to_full_3x3_stress
        stresses = np.array([f(images[i].calc.targets[key]) for i in idcs_str])
        if self.loss.setting.stress_times_volume:
            stresses = (stresses.T * self.loss.loss_stress.volumes[idcs_str]).T
            if self.loss.setting.energy_per_atom:
                stresses = (
                    stresses.T
                    * self.loss.loss_stress.inverse_numbers_of_atoms[idcs_str]
                ).T
        if self.loss.setting.stress_per_conf:
            stresses /= sqrt(len(images))
        return stresses.flat

    def _calc_vector_mgrad(self) -> np.ndarray:
        key = "mgrad"
        images = self.loss.images
        idcs_mmg = self.loss.loss_mgrad.idcs_mgd
        species = self.loss.mtp_data.species
        species_coeffs = self.loss.mtp_data.species_coeffs
        # `mgrad = moment_coeffs @ dbdmis + onsite_mgrad(species_coeffs)`, with a
        # positive sign (unlike forces). When `species_coeffs` are not optimized,
        # their fixed onsite contribution is moved to the right-hand side.
        subtract_onsite = "species_coeffs" not in self.optimized
        inverse_numbers_of_atoms = self.loss.loss_mgrad.inverse_numbers_of_atoms
        nrows = sum(len(images[i]) for i in idcs_mmg)
        vector = np.zeros(nrows)
        row = 0
        for i in idcs_mmg:
            atoms = images[i]
            target = np.array(atoms.calc.targets[key], dtype=float)
            if subtract_onsite:
                itypes = get_types(atoms, species)
                target -= np.einsum(
                    "ik,ik->i",
                    species_coeffs[itypes],
                    atoms.calc.engine.mbd.onsite_dphi,
                )
            if self.loss.setting.forces_per_atom:
                target *= sqrt(inverse_numbers_of_atoms[i])
            vector[row : row + len(atoms)] = target
            row += len(atoms)
        if self.loss.setting.forces_per_conf:
            vector /= sqrt(len(images))
        return vector

    def _calc_coeffs(
        self,
        matrix: np.ndarray,
        vector: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Solve the LLS problem with column scaling to improve conditioning.

        Each column of ``matrix`` is normalised by its Euclidean norm before
        the solve, and the resulting coefficients are rescaled accordingly.
        Diagnostic information (shape, numerical rank, condition number) is
        emitted at the ``DEBUG`` log level.

        Parameters
        ----------
        matrix : np.ndarray
            Design matrix of shape ``(n_rows, n_coeffs)``.
        vector : np.ndarray
            Right-hand side vector of shape ``(n_rows,)``.
        bounds : tuple[np.ndarray, np.ndarray], optional
            ``(lower, upper)`` per-coefficient bounds of shape ``(n_coeffs,)``.
            When omitted or all-infinite, the unconstrained SVD solve is used.
            When any bound is finite, the bounded linear least-squares solver
            :func:`scipy.optimize.lsq_linear` is used instead.

        Returns
        -------
        np.ndarray
            Coefficient vector of shape ``(n_coeffs,)``.

        """
        col_norms = np.linalg.norm(matrix, axis=0)
        # numerically dead columns: norm negligible relative to the largest
        tol = np.finfo(matrix.dtype).eps * matrix.shape[0] * col_norms.max()
        dead = col_norms <= tol
        col_norms[dead] = 1.0
        matrix_scaled = matrix / col_norms

        if bounds is not None and np.isfinite(np.concatenate(bounds)).any():
            lower, upper = bounds
            # TRF has no rank truncation: drop dead columns and fix them to the
            # nearest feasible value, since they do not affect the fit.
            live = ~dead
            coeffs = np.clip(0.0, lower, upper)
            # bounds constrain the scaled variable y = x * col_norms
            cn = col_norms[live]
            scaled_bounds = (lower[live] * cn, upper[live] * cn)
            # collinear columns can still make TRF's unconstrained init overflow
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                result = lsq_linear(
                    matrix_scaled[:, live],
                    vector,
                    bounds=scaled_bounds,
                )
            coeffs[live] = result.x / col_norms[live]
            logger.debug(
                "LLS (bounded): shape=%s, live=%s/%s, cost=%.3e",
                matrix.shape,
                int(live.sum()),
                matrix.shape[1],
                result.cost,
            )
            return coeffs

        result = np.linalg.lstsq(matrix_scaled, vector, rcond=None)
        coeffs = result[0] / col_norms

        sv = result[3]
        logger.debug(
            "LLS: shape=%s, rank=%s/%s, cond=%.2e",
            matrix.shape,
            result[2],
            matrix.shape[1],
            sv.max() / sv.min() if sv.min() > 0 else float("inf"),
        )
        return coeffs


class LLSOptimizer(LLSOptimizerBase):
    """Optimizer based on linear least squares (LLS).

    The elements of the ``optimized`` attribute must be:

    - ``species_coeffs``
    - ``moment_coeffs``

    ``radial_coeffs`` cannot be optimized with this optimizer.

    """

    @property
    def optimized_default(self) -> list[str]:
        return ["species_coeffs", "moment_coeffs"]

    @property
    def optimized_allowed(self) -> list[str]:
        return ["species_coeffs", "moment_coeffs"]

    def _optimize(self, **kwargs: dict[str, Any]) -> npt.NDArray[np.float64]:
        parameters = self.loss.mtp_data.parameters
        callback = self.callback = Callback(self.loss)

        # Calculate basis functions of `loss.images`
        loss_value = self.rank0_basis(parameters)
        self.rank0_gather_data()

        # Print the value of the loss function.
        callback(OptimizeResult(x=parameters, fun=loss_value))

        # Prepare and solve the LLS problem
        logger.debug("Calculate `matrix`")
        matrix = self._calc_matrix()
        logger.debug("Calculate `vector`")
        vector = self._calc_vector()
        logger.debug("Calculate `coeffs`")
        coeffs = self._calc_coeffs(matrix, vector, bounds=self._calc_bounds())

        # Update `mtp_data` and `parameters`
        parameters = self._update_parameters(coeffs)

        # Evaluate loss with the new parameters
        loss_value = self.rank0_loss(parameters)

        # Print the value of the loss function.
        callback(OptimizeResult(x=parameters, fun=loss_value))

        return parameters

    def _calc_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Per-coefficient bounds matching the LLS variable order.

        Order is ``[moment_coeffs (asm), species_coeffs.flat]``. ``moment_coeffs``
        are unbounded; ``species_coeffs`` lower bounds come from
        :meth:`MTPData.species_coeffs_lower_bounds` (e.g. onsite confinement for
        magnetic potentials). Upper bounds are always ``+inf``.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(lower, upper)`` bound vectors of shape ``(n_coeffs,)``.

        """
        mtp_data = self.loss.mtp_data
        lower = [np.full(mtp_data.alpha_scalar_moments, -np.inf)]
        if "species_coeffs" in self.optimized:
            lower.append(mtp_data.species_coeffs_lower_bounds().ravel())
        lower = np.concatenate(lower)
        upper = np.full_like(lower, np.inf)
        return lower, upper

    def _update_parameters(self, coeffs: np.ndarray) -> np.ndarray:
        mtp_data = self.loss.mtp_data
        asm = mtp_data.alpha_scalar_moments
        sc_shape = mtp_data.species_coeffs.shape
        mtp_data.moment_coeffs = coeffs[:asm]
        if "species_coeffs" in self.optimized:
            mtp_data.species_coeffs = coeffs[asm:].reshape(sc_shape)

        return mtp_data.parameters

    def _calc_matrix(self) -> np.ndarray:
        """Calculate the matrix for linear least squares (LLS).

        Returns
        -------
        np.ndarray

        """
        tmp = []
        tmp.append(self._calc_matrix_moment_coeffs())
        if "species_coeffs" in self.optimized:
            tmp.append(self._calc_matrix_species_coeffs())
        return np.hstack(tmp)

    def _calc_matrix_moment_coeffs(self) -> np.ndarray:
        setting = self.loss.setting
        tmp = []
        if "energy" in self.minimized:
            tmp.append(np.sqrt(setting.energy_weight) * self._calc_matrix_energy())
        if "forces" in self.minimized:
            tmp.append(np.sqrt(setting.forces_weight) * self._calc_matrix_forces())
        if "stress" in self.minimized:
            tmp.append(np.sqrt(setting.stress_weight) * self._calc_matrix_stress())
        if "mgrad" in self.minimized:
            tmp.append(np.sqrt(setting.mgrad_weight) * self._calc_matrix_mgrad())
        return np.vstack(tmp)

    def _calc_matrix_energy(self) -> np.ndarray:
        images = self.loss.images
        matrix = np.array([atoms.calc.engine.get_mbd().values for atoms in images])
        if self.loss.setting.energy_per_atom:
            matrix *= self.loss.loss_energy.inverse_numbers_of_atoms[:, None]
        if self.loss.setting.energy_per_conf:
            matrix /= sqrt(len(images))
        return matrix

    def _calc_matrix_forces(self) -> np.ndarray:
        if not self.loss.loss_forces.idcs_frc.size:
            return np.empty((0, self.loss.mtp_data.alpha_scalar_moments))
        images = self.loss.images
        idcs_frc = self.loss.loss_forces.idcs_frc
        if self.loss.setting.forces_per_atom:
            matrix = np.vstack(
                [
                    images[i].calc.engine.get_mbd().dbdris.transpose(1, 2, 0)
                    * sqrt(self.loss.loss_forces.inverse_numbers_of_atoms[i])
                    for i in idcs_frc
                ],
            )
        else:
            matrix = np.vstack(
                [
                    images[i].calc.engine.get_mbd().dbdris.transpose(1, 2, 0)
                    for i in idcs_frc
                ],
            )
        if self.loss.setting.forces_per_conf:
            matrix /= sqrt(len(images))
        return matrix.reshape((-1, self.loss.mtp_data.alpha_scalar_moments))

    def _calc_matrix_stress(self) -> np.ndarray:
        images = self.loss.images
        idcs_str = self.loss.loss_stress.idcs_str
        matrix = np.array([images[i].calc.engine.get_mbd().dbdeps.T for i in idcs_str])
        if self.loss.setting.stress_times_volume:
            matrix = (matrix.T * self.loss.loss_stress.volumes[idcs_str]).T
            if self.loss.setting.energy_per_atom:
                matrix = (
                    matrix.T * self.loss.loss_stress.inverse_numbers_of_atoms[idcs_str]
                ).T
        if self.loss.setting.stress_per_conf:
            matrix /= sqrt(len(images))
        return matrix.reshape((-1, self.loss.mtp_data.alpha_scalar_moments))

    def _calc_matrix_mgrad(self) -> np.ndarray:
        if not self.loss.loss_mgrad.idcs_mgd.size:
            return np.empty((0, self.loss.mtp_data.alpha_scalar_moments))
        images = self.loss.images
        idcs_mmg = self.loss.loss_mgrad.idcs_mgd
        if self.loss.setting.forces_per_atom:
            matrix = np.vstack(
                [
                    images[i].calc.engine.get_mbd(mgrad=True).dbdmis.transpose(1, 0)
                    * sqrt(self.loss.loss_mgrad.inverse_numbers_of_atoms[i])
                    for i in idcs_mmg
                ],
            )
        else:
            matrix = np.vstack(
                [
                    images[i].calc.engine.get_mbd(mgrad=True).dbdmis.transpose(1, 0)
                    for i in idcs_mmg
                ],
            )
        if self.loss.setting.forces_per_conf:
            matrix /= sqrt(len(images))
        return matrix.reshape((-1, self.loss.mtp_data.alpha_scalar_moments))
