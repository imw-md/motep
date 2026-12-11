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
    """Basis function configuration.

    ``min`` and ``max`` may be either a scalar ``np.float64`` (same range for
    all species) or a 1-D ``NDArray[np.float64]`` of length *species_count*
    (per-species range).
    """

    type: str = ""
    min: np.float64 | npt.NDArray[np.float64] = field(
        default_factory=lambda: np.float64(np.nan),
    )
    max: np.float64 | npt.NDArray[np.float64] = field(
        default_factory=lambda: np.float64(np.nan),
    )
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
        if self.size == 0:
            return
        if np.any(np.isnan(self.min)) or np.any(np.isnan(self.max)):
            return
        if np.any(self.min >= self.max):
            msg = f"min ({self.min}) must be < max ({self.max}) element-wise"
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
            self.radial_coeffs = rng.uniform(-0.1, +0.1, (spc, spc, rfc, rbs))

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

    def effective_species(self) -> npt.NDArray[np.int32]:
        """:attr:`species`, or ``0 .. species_count - 1`` if none are set."""
        if self._species.size == 0:
            return np.arange(self.species_count, dtype=np.int32)
        return self._species

    def _block_shapes(self) -> dict[str, tuple[int, ...]]:
        """Shapes of all parameter blocks, in :attr:`parameters` order."""
        spc = self.species_count
        rfc = self.radial_funcs_count
        return {
            "scaling": (),
            "moment_coeffs": (self.alpha_scalar_moments,),
            "species_coeffs": (spc,),
            "radial_coeffs": (spc, spc, rfc, self.radial_basis.size),
        }

    def parameter_slices(self) -> dict[str, slice]:
        """Slices of the optimized blocks in :attr:`parameters`, in order."""
        slices = {}
        n = 0
        for name, shape in self._block_shapes().items():
            if name in self.optimized:
                size = int(np.prod(shape, dtype=int))
                slices[name] = slice(n, n + size)
                n += size
        return slices

    @property
    def parameters(self) -> np.ndarray:
        """Serialized parameters."""
        names = self.parameter_slices()
        return np.hstack([np.ravel(getattr(self, name)) for name in names])

    @parameters.setter
    def parameters(self, parameters: list[float]) -> None:
        """Update data in the .mtp file.

        Parameters
        ----------
        parameters : list[float]
            MTP parameters.

        """
        shapes = self._block_shapes()
        for name, sl in self.parameter_slices().items():
            if name == "scaling":
                self.scaling = parameters[sl.start]
            else:
                setattr(self, name, np.array(parameters[sl]).reshape(shapes[name]))

    @property
    def number_of_parameters_optimized(self) -> int:
        """Get number of parameters optimized."""
        return max((sl.stop for sl in self.parameter_slices().values()), default=0)

    def species_coeffs_lower_bounds(self) -> np.ndarray:
        """Lower bounds for ``species_coeffs``.

        Returns an array with the same shape as ``species_coeffs`` filled with
        ``-inf`` (unconstrained). Subclasses may override to confine particular
        coefficients; see :meth:`MagMTPData.species_coeffs_lower_bounds`.

        Returns
        -------
        np.ndarray
            Lower bounds for ``species_coeffs`` with shape (species_count,).

        """
        return np.full_like(self.species_coeffs, -np.inf, dtype=float)

    def get_bounds(self) -> np.ndarray:
        """Get bounds."""
        tmp = []
        for name, sl in self.parameter_slices().items():
            if name == "species_coeffs":
                lower = self.species_coeffs_lower_bounds().ravel()
            else:
                bound = 0.0 if name == "scaling" else -np.inf
                lower = np.full(sl.stop - sl.start, bound)
            tmp.extend((lo, np.inf) for lo in lower)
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
