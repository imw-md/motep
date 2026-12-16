"""Tests for the hooks of ``RegularizedObjective``."""

from types import SimpleNamespace

import numpy as np

from motep.loss import LossSetting
from motep.optimizers.regularization import RegularizedObjective
from motep.potentials.mtp.data import BasisData, MTPData


class _RegObj(RegularizedObjective):
    """Concrete ``RegularizedObjective`` for methods that call ``self.*``."""

    def __init__(
        self,
        setting: LossSetting,
        mtp_data: object,
        optimized: list[str],
    ) -> None:
        self.loss = SimpleNamespace(setting=setting, mtp_data=mtp_data)
        self.optimized = mtp_data.optimized = optimized


def _mtp_data(*, rbs: int = 1, spc: int = 2) -> MTPData:
    data = MTPData(
        species_count=spc,
        radial_funcs_count=1,
        radial_basis=BasisData(type="RBChebyshev", min=2.0, max=5.0, size=rbs),
    )
    data.species_coeffs = np.ones(spc)
    data.radial_coeffs = np.ones((spc, spc, 1, rbs))
    return data


def test_penalty_weights_are_zero_and_aligned() -> None:
    """The ridge hook returns zeros aligned with the optimized parameters."""
    data = _mtp_data(rbs=2, spc=2)
    optimized = ["scaling", "moment_coeffs", "species_coeffs", "radial_coeffs"]
    obj = _RegObj(LossSetting(), data, optimized)
    pw = obj._penalty_weights()
    np.testing.assert_array_equal(pw, np.zeros(data.number_of_parameters_optimized))
