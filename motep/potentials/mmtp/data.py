"""Initializer."""

from dataclasses import dataclass, field, fields, replace
from typing import Self

import numpy as np
import numpy.typing as npt

from motep.potentials.mtp.data import BasisData, MTPData, _copy_array


@dataclass
class SymmetricBasisData:
    """Basis configuration where ``min`` is always ``-max``.

    ``min`` is exposed as a read-only property; it is not stored or accepted
    as a constructor argument. Callers loading legacy data with an explicit
    ``min`` field must drop it (or validate ``min == -max``) before
    constructing.
    """

    type: str = ""
    max: np.float64 | npt.NDArray[np.float64] = field(
        default_factory=lambda: np.float64(np.nan),
    )
    size: np.int32 = field(default_factory=lambda: np.int32(0))

    @property
    def min(self) -> np.float64 | npt.NDArray[np.float64]:
        """Derived as ``-max``."""
        return -self.max

    def __setattr__(self, name: str, value: object) -> None:
        """Cast ``max`` to float64 and ``size`` to int32."""
        if name == "max":
            value = (
                np.asarray(value, dtype=np.float64)
                if hasattr(value, "__iter__")
                else np.float64(value)
            )
        elif name == "size":
            value = np.int32(value)
        super().__setattr__(name, value)


#: Kernel selector per magnetic basis type.
MAG_BASIS_TYPE_MAP: dict[str, int] = {
    "Chebyshev": 0,
    "BChebyshev": 0,
    "ChebyshevEven": 2,
    "BChebyshevEven": 2,
    "RBAnyMagn": 0,
}


@dataclass
class MagMTPData(MTPData):
    """Subclass of `dict` to handle MTP parameters."""

    radial_basis: BasisData = field(default_factory=BasisData)
    magnetic_basis: SymmetricBasisData = field(default_factory=SymmetricBasisData)
    onsite_basis: SymmetricBasisData = field(
        default_factory=lambda: SymmetricBasisData(size=np.int32(1)),
    )
    time_reversal_average: bool = True

    def basis_state(self) -> tuple:
        """Extend the base snapshot with the magnetic and onsite basis descriptors.

        A size-one onsite basis is a constant, so its range is left out.
        """
        mb, ob = self.magnetic_basis, self.onsite_basis
        onsite = (ob.type, _copy_array(ob.max), int(ob.size)) if ob.size > 1 else ()
        return (
            *super().basis_state(),
            mb.type,
            _copy_array(mb.min),
            _copy_array(mb.max),
            int(mb.size),
            self.time_reversal_average,
            *onsite,
        )

    @classmethod
    def from_base(cls, obj: MTPData) -> Self:
        """Convert base class instance to MagMTPData.

        Returns:
            MagMTPData instance with fields from the base MTPData object.

        """
        return cls(**{_.name: getattr(obj, _.name) for _ in fields(obj)})

    def __post_init__(self) -> None:
        """Convert dict basis configs to SymmetricBasisData objects if needed."""
        super().__post_init__()
        for name in ("magnetic_basis", "onsite_basis"):
            value = getattr(self, name)
            if isinstance(value, dict):
                value = {k: v for k, v in value.items() if k != "min"}  # Drop ``min``
                default = self.__dataclass_fields__[name].default_factory()
                setattr(self, name, replace(default, **value))
        # If onsite size > 1 but rest not explicitly set (still NaN),
        # inherit from magnetic_basis.
        ob = self.onsite_basis
        mb = self.magnetic_basis
        if ob.size > 1 and np.any(np.isnan(ob.max)):
            self.onsite_basis.max = mb.max
        if not ob.type:
            self.onsite_basis.type = "BChebyshevEven"
        # Promote 1-D species_coeffs (spc,) → (spc, obs).
        obs = self.onsite_basis.size
        if self.species_coeffs is not None and self.species_coeffs.ndim == 1:
            self.species_coeffs = self.species_coeffs.reshape(-1, obs)

    def initialize(self, rng: np.random.Generator) -> None:
        """Initialize MTP parameters.

        Creates ``radial_coeffs`` with the correct combined shape ``rbs * mbs²``.
        """
        if self.species_coeffs is None:
            obs = self.onsite_basis.size
            spc = self.species_count
            scs = np.empty((self.species_count, obs))
            scs[:, 0:1] = rng.uniform(-5.0, +5.0, (spc, 1))
            if obs > 1:
                scs[:, -1:] = rng.uniform(0.0, +5.0, (spc, 1))
            if obs > 2:
                scs[:, 1:-1] = rng.uniform(-5.0, scs[:, -1:], (spc, obs - 2))
            self.species_coeffs = scs
        if self.moment_coeffs is None:
            self.moment_coeffs = rng.uniform(-5.0, +5.0, self.alpha_scalar_moments)
        if self.radial_coeffs is None:
            spc = self.species_count
            rfc = self.radial_funcs_count
            mbs = self.magnetic_basis.size
            rbs = self.radial_basis.size
            self.radial_coeffs = rng.uniform(-0.1, +0.1, (spc, spc, rfc, rbs, mbs, mbs))

    def _block_shapes(self) -> dict[str, tuple[int, ...]]:
        """Shapes of all parameter blocks, with the onsite and magnetic sizes."""
        shapes = super()._block_shapes()
        spc, rfc = self.species_count, self.radial_funcs_count
        rbs, mbs = self.radial_basis.size, self.magnetic_basis.size
        shapes["species_coeffs"] = (spc, self.onsite_basis.size)
        shapes["radial_coeffs"] = (spc, spc, rfc, rbs, mbs, mbs)
        return shapes

    def species_coeffs_lower_bounds(self) -> np.ndarray:
        """Lower bounds for ``species_coeffs`` enforcing onsite confinement.

        The highest-order even onsite coefficient ``c_{s, obs-1}`` of each
        species is bounded below by ``0.0`` so that the onsite energy curves
        upward toward the moment-domain edges (a stable well). Lower-order
        coefficients stay unconstrained. With ``obs == 1`` the single
        coefficient is a plain energy offset and is left unconstrained.

        Returns
        -------
        np.ndarray
            Lower bounds for ``species_coeffs`` with shape (species_count, onsite_basis.size).

        """
        lower = np.full_like(self.species_coeffs, -np.inf, dtype=float)
        if self.onsite_basis.size > 1:
            lower[:, -1] = 0.0
        return lower
