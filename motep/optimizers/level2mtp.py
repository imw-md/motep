"""Optimizer for Level 2 MTP."""

import logging
from math import sqrt
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize._optimize import OptimizeResult

from motep.optimizers.lls import LLSOptimizerBase
from motep.optimizers.scipy import Callback

logger = logging.getLogger(__name__)


class Level2MTPOptimizer(LLSOptimizerBase):
    """Optimizer for Level 2 MTP.

    ``moment_coeffs`` and ``radial_coeffs`` are automatically set to be a level 2 MTP.
    Further, ``species_coeffs`` can also be optimized.

    """

    @property
    def optimized_default(self) -> list[str]:
        return ["scaling", "species_coeffs", "moment_coeffs", "radial_coeffs"]

    @property
    def optimized_allowed(self) -> list[str]:
        return ["scaling", "species_coeffs", "moment_coeffs", "radial_coeffs"]

    @property
    def optimized_always(self) -> list[str]:
        return ["scaling", "moment_coeffs", "radial_coeffs"]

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
        coeffs = self._calc_coeffs(matrix, vector)

        # Update `mtp_data` and `parameters`.
        parameters = self._update_parameters(coeffs)

        # Evaluate loss with the new parameters
        loss_value = self.rank0_loss(parameters)

        # Print the value of the loss function.
        callback(OptimizeResult(x=parameters, fun=loss_value))

        return parameters

    def _update_parameters(self, coeffs: np.ndarray) -> np.ndarray:
        mtp_data = self.loss.mtp_data
        species_count = mtp_data.species_count
        rc_trailing = mtp_data.radial_coeffs.shape[3:]
        nrb = int(np.prod(rc_trailing))
        rc_size = species_count * species_count * nrb
        rc_shape = (species_count, species_count, *rc_trailing)
        sc_shape = mtp_data.species_coeffs.shape

        mtp_data.scaling = 1.0
        mtp_data.moment_coeffs[...] = 0.0
        mtp_data.moment_coeffs[000] = 1.0
        mtp_data.radial_coeffs[:, :, 0] = coeffs[:rc_size].reshape(rc_shape)
        if "species_coeffs" in self.optimized:
            mtp_data.species_coeffs = coeffs[rc_size:].reshape(sc_shape)

        return mtp_data.parameters

    def _calc_matrix(self) -> np.ndarray:
        """Calculate the matrix for linear least squares (LLS).

        Returns
        -------
        np.ndarray

        """
        tmp = []
        tmp.append(self._calc_matrix_radial_coeffs())
        if "species_coeffs" in self.optimized:
            tmp.append(self._calc_matrix_species_coeffs())
        return np.hstack(tmp)

    def _calc_matrix_radial_coeffs(self) -> np.ndarray:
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
        loss = self.loss
        mtp_data = loss.mtp_data
        images = loss.images
        species_count = mtp_data.species_count
        nrb = int(np.prod(mtp_data.radial_coeffs.shape[3:]))
        size = species_count * species_count * nrb
        matrix = np.stack([atoms.calc.engine.get_rbd().values for atoms in images])
        if self.loss.setting.energy_per_atom:
            cs = self.loss.loss_energy.inverse_numbers_of_atoms
            matrix *= cs[:, None, None, None]
        if self.loss.setting.energy_per_conf:
            matrix /= sqrt(len(images))
        return matrix.reshape(-1, size)

    def _calc_matrix_forces(self) -> np.ndarray:
        species_count = self.loss.mtp_data.species_count
        nrb = int(np.prod(self.loss.mtp_data.radial_coeffs.shape[3:]))
        size = species_count * species_count * nrb

        if not self.loss.loss_forces.idcs_frc.size:
            return np.empty((0, size))

        images = self.loss.images
        idcs = self.loss.loss_forces.idcs_frc

        if self.loss.setting.forces_per_atom:
            matrix = np.hstack(
                [
                    (
                        images[i].calc.engine.get_rbd().dqdris.transpose(3, 4, 0, 1, 2)
                        * sqrt(self.loss.loss_forces.inverse_numbers_of_atoms[i])
                    ).flat
                    for i in idcs
                ],
            )
        else:
            matrix = np.hstack(
                [
                    images[i].calc.engine.get_rbd().dqdris.transpose(3, 4, 0, 1, 2).flat
                    for i in idcs
                ],
            )
        if self.loss.setting.forces_per_conf:
            matrix /= sqrt(len(images))
        return matrix.reshape(-1, size)

    def _calc_matrix_stress(self) -> np.ndarray:
        images = self.loss.images
        idcs = self.loss.loss_stress.idcs_str

        species_count = self.loss.mtp_data.species_count
        nrb = int(np.prod(self.loss.mtp_data.radial_coeffs.shape[3:]))
        size = species_count * species_count * nrb

        matrix = np.array(
            [
                images[i].calc.engine.get_rbd().dqdeps.transpose(3, 4, 0, 1, 2)
                for i in idcs
            ]
        )
        if self.loss.setting.stress_times_volume:
            matrix = (matrix.T * self.loss.loss_stress.volumes[idcs]).T
            if self.loss.setting.energy_per_atom:
                matrix = (
                    matrix.T * self.loss.loss_energy.inverse_numbers_of_atoms[idcs]
                ).T
        if self.loss.setting.stress_per_conf:
            matrix /= sqrt(len(images))
        return matrix.reshape((-1, size))

    def _calc_matrix_mgrad(self) -> np.ndarray:
        species_count = self.loss.mtp_data.species_count
        nrb = int(np.prod(self.loss.mtp_data.radial_coeffs.shape[3:]))
        size = species_count * species_count * nrb

        if not self.loss.loss_mgrad.idcs_mgd.size:
            return np.empty((0, size))

        images = self.loss.images
        idcs = self.loss.loss_mgrad.idcs_mgd

        def _get_rbd(i: int) -> npt.NDArray[np.float64]:
            return (
                images[i].calc.engine.get_rbd(mgrad=True).dqdmis.transpose(3, 0, 1, 2)
            )

        if self.loss.setting.forces_per_atom:
            matrix = np.hstack(
                [
                    (
                        _get_rbd(i)
                        * sqrt(self.loss.loss_mgrad.inverse_numbers_of_atoms[i])
                    ).flat
                    for i in idcs
                ],
            )
        else:
            matrix = np.hstack(
                [_get_rbd(i).flat for i in idcs],
            )
        if self.loss.setting.forces_per_conf:
            matrix /= sqrt(len(images))
        return matrix.reshape(-1, size)
