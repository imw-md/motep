"""Interface of the problems the Gauss-Newton solvers fit.

The parameters split as ``x = [L | N]``, with residuals linear in
``L = x[:n_lin]``. The solvers minimize::

    F(x) = data(x) + Σ_j ridge_j · x_j² + extra(x)

where ``data`` is a weighted sum of squared residuals and ``extra`` adds a value
and gradient but no curvature.
"""

from typing import NamedTuple, Protocol

import numpy as np
import numpy.typing as npt

_Vec = npt.NDArray[np.float64]
_Mat = npt.NDArray[np.float64]


class DataSystem(NamedTuple):
    """Normal equations of ``data``: ``grad = 2Jᵀr``, ``hess = 2JᵀJ``."""

    value: float
    grad: _Vec
    hess: _Mat


class SeparableProblem(Protocol):
    """Weighted least squares whose residuals are linear in ``x[:n_lin]``."""

    @property
    def n_lin(self) -> int:
        """Size of ``L``."""
        ...

    @property
    def ridge(self) -> _Vec:
        """Diagonal ridge weights over all of ``x``."""
        ...

    def value(self, x: _Vec) -> float:
        """Return ``data(x)``."""
        ...

    def system(
        self,
        x: _Vec,
        *,
        linear_only: bool = False,
    ) -> DataSystem:
        """Return the normal equations of ``data`` at ``x``.

        ``linear_only`` restricts ``grad`` and ``hess`` to ``L``.
        """
        ...

    def extra_penalty(self, x: _Vec) -> tuple[float, _Vec]:
        """Return the value and gradient of the extra penalties."""
        ...

    def offset_columns(self) -> npt.NDArray[np.intp]:
        """Return the columns of ``L`` whose ``H_LL`` block may be singular.

        The block must not depend on ``x``. Its null space is kept out of ``L``.
        """
        ...

    def ridge_columns(self) -> npt.NDArray[np.intp]:
        """Return the columns of ``L`` that ``linear_ridge`` acts on."""
        ...


class Normalizer(Protocol):
    """Fixes a symmetry of ``F`` in ``N`` by mapping ``x`` onto a slice."""

    def normalize(self, x: _Vec) -> _Vec:
        """Return ``x`` moved onto the slice, with ``F`` unchanged."""
        ...

    def tangent_projector(self, x: _Vec) -> _Mat:
        """Return ``P`` of shape ``(n_N, m)`` mapping steps onto the slice's tangent.

        The solver solves ``PᵀHP s = -Pᵀg`` and steps ``N`` by ``P s``.
        """
        ...
