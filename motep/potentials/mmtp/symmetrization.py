"""Time-reversal symmetrization for magnetic MTP engines."""

from abc import abstractmethod
from typing import ClassVar

import numpy as np
import numpy.typing as npt
from ase import Atoms


class TimeReversalSymmetryMixin:
    """Energy-level ``+/-m`` time-reversal symmetrization for magnetic MTP engines.

    ``E = 1/2 (E(+m) + E(-m))`` by evaluating the engine at ``+m`` and
    ``-m`` and combining the outputs and basis-data Jacobians, as described in ref. [1]_.

    Applies when ``mtp_data.time_reversal_average`` is set. Mixed into a magnetic
    engine that provides ``mtp_data``, ``mbd``, ``rbd`` and a single-pass
    :meth:`_calculate_raw`.

    Refs
    ----
    .. [1] Kotykhov, A. S., Gubaev, K., Hodapp, M., Tantardini, C., Shapeev, A.
        V., & Novikov, I. S. (2023). Constrained DFT-based magnetic machine-learning
        potentials for magnetic alloys: a case study of Fe-Al. Scientific reports,
        13(1), 19728.

    """

    # Basis-data arrays combined across the ``+m`` and ``-m`` passes. Derivatives
    # with respect to a magnetic moment take a relative minus sign, since
    # ``d/dm E(-m) = -E'(-m)``.
    _TRS_MBD_ARRAYS: ClassVar[tuple[str, ...]] = (
        "vatoms",
        "dbdris",
        "dbdeps",
        "dvdcs",
        "dgdcs",
        "dsdcs",
        "onsite_phi",
        "dbdmis",
        "dgmdcs",
        "onsite_dphi",
    )
    _TRS_RBD_ARRAYS: ClassVar[tuple[str, ...]] = (
        "values",
        "dqdris",
        "dqdeps",
        "dqdmis",
    )
    _TRS_RADIAL_MBD: ClassVar[tuple[str, ...]] = ("dvdcs", "dgdcs", "dsdcs", "dgmdcs")
    _TRS_MINUS_MBD: ClassVar[tuple[str, ...]] = ("dbdmis", "dgmdcs", "onsite_dphi")
    _TRS_MINUS_RBD: ClassVar[tuple[str, ...]] = ("dqdmis",)

    def _snapshot_basis_arrays(self, *, radial: bool = True) -> tuple[dict, dict]:
        """Copy the populated basis-data arrays out of ``mbd``/``rbd``.

        ``radial=False`` skips ``rbd`` and the radial-coefficient Jacobians, which
        a linear-only pass leaves untouched.
        """
        mbd = {
            n: getattr(self.mbd, n).copy()
            for n in self._TRS_MBD_ARRAYS
            if isinstance(getattr(self.mbd, n, None), np.ndarray)
            and (radial or n not in self._TRS_RADIAL_MBD)
        }
        rbd = {
            n: getattr(self.rbd, n).copy()
            for n in (self._TRS_RBD_ARRAYS if radial else ())
            if isinstance(getattr(self.rbd, n, None), np.ndarray)
        }
        return mbd, rbd

    def _combine_basis_in_place(self, snap_p: tuple[dict, dict]) -> None:
        """Combine a ``+m`` snapshot with the live ``-m`` arrays into ``mbd``/``rbd``.

        ``mbd``/``rbd`` currently hold the ``-m`` pass; ``snap_p`` holds the
        ``+m`` pass. The signed average is written back in place, so only one
        snapshot is held at a time.
        """
        mbd_p, rbd_p = snap_p
        for n, vp in mbd_p.items():
            sign = -1.0 if n in self._TRS_MINUS_MBD else 1.0
            arr = getattr(self.mbd, n)
            arr[...] = 0.5 * (vp + sign * arr)
        for n, vp in rbd_p.items():
            sign = -1.0 if n in self._TRS_MINUS_RBD else 1.0
            arr = getattr(self.rbd, n)
            arr[...] = 0.5 * (vp + sign * arr)

    @abstractmethod
    def _calculate_raw(
        self,
        atoms: Atoms,
        magmoms: npt.NDArray[np.float64],
        *,
        jac: bool,
        mgrad: bool,
        radial: bool = True,
    ) -> tuple:
        """Single-pass (non-symmetrized) E/F/stress/mgrad for the given magmoms.

        Dispatches on the ``jac``/``mgrad`` flags and populates
        ``self.mbd``/``self.rbd`` in place. Implemented by each leaf engine.
        ``radial=False`` may skip the radial-coefficient Jacobians on engines
        with ``linear_jac``.
        """

    def _calculate(
        self,
        atoms: Atoms,
        magmoms: npt.NDArray[np.float64],
        *,
        jac: bool,
        mgrad: bool,
        radial: bool = True,
    ) -> tuple:
        if not self.mtp_data.time_reversal_average:
            return self._calculate_raw(
                atoms, magmoms, jac=jac, mgrad=mgrad, radial=radial
            )

        e_p, f_p, s_p, mg_p = self._calculate_raw(
            atoms, magmoms, jac=jac, mgrad=mgrad, radial=radial
        )
        snap_p = self._snapshot_basis_arrays(radial=radial)
        e_m, f_m, s_m, mg_m = self._calculate_raw(
            atoms, -magmoms, jac=jac, mgrad=mgrad, radial=radial
        )
        self._combine_basis_in_place(snap_p)
        # ``mgrad`` is the odd part under ``m -> -m``, hence the relative sign;
        # plain ``train`` mode skips it and returns ``None`` from both passes.
        mgrad = None if mg_p is None else 0.5 * (mg_p - mg_m)
        return (
            0.5 * (e_p + e_m),
            0.5 * (f_p + f_m),
            0.5 * (s_p + s_m),
            mgrad,
        )
