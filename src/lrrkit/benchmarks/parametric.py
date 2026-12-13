"""Parametric eigenproblems for trial space models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from lrrkit.benchmarks._build import (
    Eigenproblem,
    grid_points,
    reference_eigenpairs,
    scalar_elliptic_2d,
    schrodinger_2d,
)
from lrrkit.exceptions import InvalidInputError


def _check_centers(centers: Any) -> NDArray[np.float64]:
    c = np.asarray(centers, dtype=np.float64)
    if c.ndim != 2 or c.shape[1] != 2 or c.shape[0] < 1:
        raise InvalidInputError("centers must be an array of shape (d, 2)")
    return c


def _check_mu(mu: Any, d: int) -> NDArray[np.float64]:
    m = np.asarray(mu, dtype=np.float64)
    if m.shape != (d,):
        raise InvalidInputError(f"mu must be an array of shape ({d},), got {m.shape}")
    if np.any(m < 0) or np.any(m > 1):
        raise InvalidInputError("mu must lie in [0, 1]^d")
    return m


def _bumps(nx: int, ny: int, centers: NDArray, width: float) -> NDArray:
    X, Y = grid_points(nx, ny)
    out = np.empty((centers.shape[0], nx, ny))
    for j, (cx, cy) in enumerate(centers):
        out[j] = np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2.0 * width**2))
    return out


@dataclass(frozen=True)
class ParametricSchrodinger2D:
    """Schrodinger operator in the unit box with switchable potential wells.

    The potential is ``V(x, mu) = -depth * sum_j mu_j exp(-|x - c_j|^2 / (2 width^2))``
    for well centres ``c_j`` in ``[0, 1]^2`` and ``mu`` in ``[0, 1]^d``. Each
    parameter opens one well; the low eigenstates localise in the open
    wells, so the target eigenspace moves with ``mu``. The operator is
    standard (``B = None``).

    Attributes
    ----------
    nx, ny
        Interior grid resolution.
    centers
        Well centres, shape ``(d, 2)``.
    width
        Well width in units of the domain side.
    depth
        Well depth relative to the Dirichlet Laplacian scale.
    """

    nx: int
    ny: int
    centers: Any
    width: float = 0.1
    depth: float = 100.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "centers", _check_centers(self.centers))
        if self.width <= 0 or self.depth <= 0:
            raise InvalidInputError("width and depth must be positive")

    @property
    def n_parameters(self) -> int:
        return int(self.centers.shape[0])

    def potential(self, mu: Any) -> NDArray[np.float64]:
        """Potential on the interior nodes at ``mu``."""
        mu = _check_mu(mu, self.n_parameters)
        return -self.depth * np.tensordot(
            mu, _bumps(self.nx, self.ny, self.centers, self.width), axes=1
        )

    def operators(self, mu: Any) -> tuple[Any, None]:
        """Return ``(A, None)`` of ``A psi = E psi`` at ``mu``."""
        return schrodinger_2d(self.nx, self.ny, self.potential(mu)).A, None

    def reference(self, mu: Any, k: int) -> tuple[NDArray, NDArray]:
        """Reference eigenpairs at ``mu`` from a full eigensolve."""
        A, B = self.operators(mu)
        return reference_eigenpairs(A, B, k)


@dataclass(frozen=True)
class ParametricWeightedLaplacian2D:
    """Weighted Laplacian whose mass density depends on ``mu``.

    The problem is ``-Delta u = lambda rho(x, mu) u`` with
    ``rho = 1 + contrast * sum_j mu_j exp(-|x - c_j|^2 / (2 width^2))``.
    Only the mass matrix changes with ``mu``, which exercises the
    ``B``-orthogonalisation of a fixed trial space under varying mass.
    """

    nx: int
    ny: int
    centers: Any
    width: float = 0.1
    contrast: float = 3.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "centers", _check_centers(self.centers))
        if self.width <= 0 or self.contrast <= 0:
            raise InvalidInputError("width and contrast must be positive")

    @property
    def n_parameters(self) -> int:
        return int(self.centers.shape[0])

    def density(self, mu: Any) -> NDArray[np.float64]:
        """Mass density on the interior nodes at ``mu``."""
        mu = _check_mu(mu, self.n_parameters)
        return 1.0 + self.contrast * np.tensordot(
            mu, _bumps(self.nx, self.ny, self.centers, self.width), axes=1
        )

    def operators(self, mu: Any) -> tuple[Any, NDArray[np.float64] | None]:
        """Return ``(A, B)`` with a diagonal ``B`` at ``mu``."""
        problem: Eigenproblem = scalar_elliptic_2d(
            None, self.density(mu), self.nx, self.ny, name="parametric weighted Laplacian"
        )
        return problem.A, problem.B

    def reference(self, mu: Any, k: int) -> tuple[NDArray, NDArray]:
        """Reference eigenpairs at ``mu`` from a full eigensolve."""
        A, B = self.operators(mu)
        return reference_eigenpairs(A, B, k)
