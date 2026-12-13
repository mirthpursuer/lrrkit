"""Programmatically generated benchmark eigenproblems.

Each problem is a :class:`Eigenproblem` built from a closed-form definition
with second-order finite differences on a uniform grid with Dirichlet
boundaries. No data files are needed.
"""

from __future__ import annotations

from lrrkit.benchmarks._build import (
    Eigenproblem,
    grid_points,
    helmholtz_2d,
    laplacian_1d,
    laplacian_1d_eigenpairs,
    laplacian_2d,
    laplacian_2d_eigenpairs,
    reference_eigenpairs,
    scalar_elasticity_2d,
    scalar_elliptic_2d,
    schrodinger_2d,
    smooth_field,
    weighted_laplacian_2d,
)
from lrrkit.benchmarks.parametric import (
    ParametricSchrodinger2D,
    ParametricWeightedLaplacian2D,
)

__all__ = [
    "Eigenproblem",
    "ParametricSchrodinger2D",
    "ParametricWeightedLaplacian2D",
    "grid_points",
    "helmholtz_2d",
    "laplacian_1d",
    "laplacian_1d_eigenpairs",
    "laplacian_2d",
    "laplacian_2d_eigenpairs",
    "reference_eigenpairs",
    "scalar_elasticity_2d",
    "scalar_elliptic_2d",
    "schrodinger_2d",
    "smooth_field",
    "weighted_laplacian_2d",
]
