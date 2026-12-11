"""Initializer."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from itertools import starmap
from numbers import Integral

import numpy as np
import numpy.typing as npt
from ase import Atoms

logger = logging.getLogger(__name__)


def get_types(
    atoms: Atoms,
    species: Sequence[Integral] | npt.NDArray[np.int32],
) -> npt.NDArray[np.int32]:
    """Get types.

    Returns
    -------
    npt.NDArray[np.int32]

    """
    species = list(species)
    return np.fromiter((species.index(_) for _ in atoms.numbers), dtype=np.int32)


def _copy_array(x: npt.NDArray | None) -> npt.NDArray | None:
    return None if x is None else np.array(x)


def _fields_equal(x: object, y: object) -> bool:
    """Value equality that tolerates ``None`` and array-valued fields."""
    if x is None or y is None:
        return x is y
    return bool(np.array_equal(x, y))


def _default_factory_int() -> npt.NDArray[np.int32]:
    return np.array([], dtype=np.int32)


def _default_factory_optimized() -> list[str]:
    return ["species_coeffs", "moment_coeffs", "radial_coeffs"]


@dataclass
class BasisData:
    """Basis function configuration."""

    type: str = ""
    min: np.float64 = field(default_factory=lambda: np.float64(np.nan))
    max: np.float64 = field(default_factory=lambda: np.float64(np.nan))
    size: np.int32 = field(default_factory=lambda: np.int32(0))

    def __setattr__(self, name: str, value: object) -> None:
        if name == "size":
            value = np.int32(value)
        super().__setattr__(name, value)

    def __post_init__(self) -> None:
        """Validate basis parameters.

        Raises:
            ValueError: If min >= max or size < 1 (when initialized).

        """
        # Skip validation when values are not yet initialized
        if self.size == 0 or np.isnan(self.min) or np.isnan(self.max):
            return
        msg = f"min ({self.min}) must be < max ({self.max})"
        if self.min >= self.max:
            raise ValueError(msg)
        if self.size < 1:
            msg = f"size must be >= 1, got {self.size}"
            raise ValueError(msg)


@dataclass
class MTPData:
    """Subclass of `dict` to handle MTP parameters."""

    version: str = ""
    potential_name: str = ""
    scaling: float = 1.0
    species_count: int = 0
    potential_tag: str = ""
    radial_basis: BasisData = field(default_factory=BasisData)
    radial_funcs_count: int = 0
    radial_coeffs: npt.NDArray[np.float64] | None = None
    alpha_moments_count: int = 0
    alpha_index_basic_count: int = 0
    alpha_index_basic: npt.NDArray[np.int32] | None = None
    alpha_index_times_count: int = 0
    alpha_index_times: npt.NDArray[np.int32] | None = None
    alpha_scalar_moments: int = 0
    alpha_moment_mapping: npt.NDArray[np.int32] | None = None
    species_coeffs: npt.NDArray[np.float64] | None = None
    moment_coeffs: npt.NDArray[np.float64] | None = None
    _species: npt.NDArray[np.int32] = field(default_factory=_default_factory_int)
    optimized: list[str] = field(default_factory=_default_factory_optimized)

    def __post_init__(self) -> None:
        """Convert dict radial_basis to BasisData if needed."""
        if isinstance(self.radial_basis, dict):
            default = self.__dataclass_fields__["radial_basis"].default_factory()
            self.radial_basis = replace(default, **self.radial_basis)

    def initialize(self, rng: np.random.Generator) -> None:
        """Initialize MTP parameters.

        Parameters
        ----------
        rng : np.random.Generator
            Pseudo-random-number generator (PRNG) with the NumPy API.

        """
        if self.species_coeffs is None:
            self.species_coeffs = rng.uniform(-5.0, +5.0, self.species_count)
        if self.moment_coeffs is None:
            self.moment_coeffs = rng.uniform(-5.0, +5.0, self.alpha_scalar_moments)
        if self.radial_coeffs is None:
            spc = self.species_count
            rfc = self.radial_funcs_count
            rbs = self.radial_basis.size
            bound = np.sqrt(3.0 / rbs)  # mean ‖c‖² ≈ 1
            self.radial_coeffs = rng.uniform(-bound, +bound, (spc, spc, rfc, rbs))

    def basis_state(self) -> tuple:
        """Snapshot of every input that determines the computed energy/forces.

        Used to decide whether cached basis data can be reused after an
        :meth:`update`. Cosmetic/bookkeeping fields (``version``,
        ``potential_name``, ``optimized``) are excluded, as are the
        structure-defining index arrays (``alpha_*``) since they affect shape.
        """
        rb = self.radial_basis
        return (
            float(self.scaling),
            _copy_array(self.radial_coeffs),
            _copy_array(self.moment_coeffs),
            _copy_array(self.species_coeffs),
            _copy_array(self.species),
            rb.type,
            float(rb.min),
            float(rb.max),
            int(rb.size),
        )

    @staticmethod
    def basis_state_equal(a: tuple | None, b: tuple | None) -> bool:
        """Whether two :meth:`basis_state` snapshots are equal."""
        if a is None or b is None:
            return False
        return len(a) == len(b) and all(starmap(_fields_equal, zip(a, b, strict=True)))

    @property
    def species(self) -> npt.NDArray[np.int32]:
        """Species."""
        return self._species

    @species.setter
    def species(self, species: npt.NDArray[np.int32]) -> None:
        self._species = np.array(species, dtype=np.int32)
        self.species_count = self._species.size

    @property
    def parameters(self) -> np.ndarray:
        """Serialized parameters."""
        tmp = []
        if "scaling" in self.optimized:
            tmp.append(np.atleast_1d(self.scaling))
        if "moment_coeffs" in self.optimized:
            tmp.append(self.moment_coeffs)
        if "species_coeffs" in self.optimized:
            tmp.append(self.species_coeffs)
        if "radial_coeffs" in self.optimized:
            tmp.append(self.radial_coeffs.flat)
        return np.hstack(tmp)

    @parameters.setter
    def parameters(self, parameters: list[float]) -> None:
        """Update data in the .mtp file.

        Parameters
        ----------
        parameters : list[float]
            MTP parameters.

        """
        species_count = self.species_count
        rfc = self.radial_funcs_count
        rbs = self.radial_basis.size
        asm = self.alpha_scalar_moments

        n = 0
        if "scaling" in self.optimized:
            self.scaling = parameters[n]
            n += 1
        if "moment_coeffs" in self.optimized:
            self.moment_coeffs = parameters[n : asm + n]
            n += asm
        if "species_coeffs" in self.optimized:
            self.species_coeffs = parameters[n : n + species_count]
            n += species_count
        if "radial_coeffs" in self.optimized:
            total_radial = parameters[n:]
            shape = species_count, species_count, rfc, rbs
            self.radial_coeffs = np.array(total_radial).reshape(shape)

    @property
    def number_of_parameters_optimized(self) -> int:
        """Get number of parameters optimized."""
        species_count = self.species_count
        rfc = self.radial_funcs_count
        rbs = self.radial_basis.size
        asm = self.alpha_scalar_moments
        n = 0
        if "scaling" in self.optimized:
            n += 1
        if "moment_coeffs" in self.optimized:
            n += asm
        if "species_coeffs" in self.optimized:
            n += species_count
        if "radial_coeffs" in self.optimized:
            n += species_count * species_count * rfc * rbs
        return n

    def get_bounds(self) -> np.ndarray:
        """Get bounds."""
        tmp = []
        if "scaling" in self.optimized:
            tmp.append((0.0, np.inf))
        if "moment_coeffs" in self.optimized:
            tmp.extend([(-np.inf, +np.inf)] * self.moment_coeffs.size)
        if "species_coeffs" in self.optimized:
            tmp.extend([(-np.inf, +np.inf)] * self.species_coeffs.size)
        if "radial_coeffs" in self.optimized:
            tmp.extend([(-np.inf, +np.inf)] * self.radial_coeffs.size)
        return np.vstack(tmp)

    def log(self) -> None:
        """Log parameters."""
        logger.debug("scaling: %s", self.scaling)
        logger.debug("moment_coeffs:")
        logger.debug(self.moment_coeffs)
        logger.debug("species_coeffs:")
        logger.debug(self.species_coeffs)
        logger.debug("radial_coeffs:")
        logger.debug(self.radial_coeffs)
        logger.debug("")
        for handler in logger.handlers:
            handler.flush()
