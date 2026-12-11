"""Initializer."""

import logging
from dataclasses import dataclass, field, fields, replace
from typing import Self

import numpy as np

from motep.potentials.mtp.data import BasisData, MTPData

logger = logging.getLogger(__name__)


@dataclass
class MagMTPData(MTPData):
    """Subclass of `dict` to handle MTP parameters."""

    radial_basis: BasisData = field(
        default_factory=lambda: BasisData(
            type="RBChebyshev",
            min=np.float64(1.9),
            max=np.float64(5.5),
            size=np.int32(8),
        )
    )
    magnetic_basis: BasisData = field(
        default_factory=lambda: BasisData(
            type="BChebyshev",
            min=np.float64(-3.5),
            max=np.float64(3.5),
            size=np.int32(2),
        )
    )

    def basis_state(self) -> tuple:
        """Extend the base snapshot with the magnetic-basis descriptor."""
        mb = self.magnetic_basis
        return (
            *super().basis_state(),
            mb.type,
            float(mb.min),
            float(mb.max),
            int(mb.size),
        )

    @classmethod
    def from_base(cls, obj: MTPData) -> Self:
        """Convert base class instance to MagMTPData.

        Returns:
            MagMTPData instance with fields from the base MTPData object.

        """
        return cls(**{_.name: getattr(obj, _.name) for _ in fields(obj)})

    def __post_init__(self) -> None:
        """Convert dict basis configs to BasisData objects if needed."""
        super().__post_init__()
        if isinstance(self.magnetic_basis, dict):
            default = self.__dataclass_fields__["magnetic_basis"].default_factory()
            self.magnetic_basis = replace(default, **self.magnetic_basis)

    def initialize(self, rng: np.random.Generator) -> None:
        """Initialize MTP parameters.

        Creates ``radial_coeffs`` with the combined shape ``rbs * mbs²``.
        """
        if self.species_coeffs is None:
            self.species_coeffs = rng.uniform(-5.0, +5.0, self.species_count)
        if self.moment_coeffs is None:
            self.moment_coeffs = rng.uniform(-5.0, +5.0, self.alpha_scalar_moments)
        if self.radial_coeffs is None:
            spc = self.species_count
            rfc = self.radial_funcs_count
            mbs = self.magnetic_basis.size
            rbs_combined = self.radial_basis.size * mbs * mbs
            self.radial_coeffs = rng.uniform(-0.1, +0.1, (spc, spc, rfc, rbs_combined))

    def _block_shapes(self) -> dict[str, tuple[int, ...]]:
        """Shapes of all parameter blocks, with the combined magnetic radial size."""
        shapes = super()._block_shapes()
        spc, rfc = self.species_count, self.radial_funcs_count
        nrb = self.radial_basis.size * self.magnetic_basis.size**2
        shapes["radial_coeffs"] = (spc, spc, rfc, nrb)
        return shapes
