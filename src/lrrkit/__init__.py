"""lrrkit: Rayleigh--Ritz approximation, subspace analysis, and reliability diagnostics.

lrrkit solves Hermitian eigenvalue problems ``A x = lambda B x`` approximately
from a trial basis, and tells you how much to trust the result::

    from lrrkit import rayleigh_ritz
    from lrrkit.diagnostics import analyze_ritz_pairs

    result = rayleigh_ritz(A, B, basis, k=10)
    report = analyze_ritz_pairs(A, B, result.eigenvalues, result.eigenvectors, basis)
    print(report)
"""

from __future__ import annotations

from lrrkit.diagnostics import (
    CompatibilityReport,
    ConditioningReport,
    RepresentationReport,
    analyze_conditioning,
    analyze_representation,
    analyze_ritz_pairs,
)
from lrrkit.exceptions import (
    IllConditionedError,
    InsufficientTrialSpaceError,
    InvalidInputError,
    LRRKitError,
    NotHermitianError,
    NotPositiveDefiniteError,
    NumericalError,
)
from lrrkit.solvers import RitzResult, rayleigh_ritz
from lrrkit.stability import PrecisionReport, compare_precisions
from lrrkit.subspace import (
    BOrthonormalBasis,
    PrincipalAngles,
    b_norm,
    b_orthogonality_error,
    b_orthonormalize,
    gram,
    gram_analysis,
    orthonormalize,
    principal_angles,
)

__version__ = "0.1.0"

__all__ = [
    "BOrthonormalBasis",
    "CompatibilityReport",
    "ConditioningReport",
    "IllConditionedError",
    "InsufficientTrialSpaceError",
    "InvalidInputError",
    "LRRKitError",
    "NotHermitianError",
    "NotPositiveDefiniteError",
    "NumericalError",
    "PrecisionReport",
    "PrincipalAngles",
    "RepresentationReport",
    "RitzResult",
    "__version__",
    "analyze_conditioning",
    "analyze_representation",
    "analyze_ritz_pairs",
    "b_norm",
    "b_orthogonality_error",
    "b_orthonormalize",
    "compare_precisions",
    "gram",
    "gram_analysis",
    "orthonormalize",
    "principal_angles",
    "rayleigh_ritz",
]
