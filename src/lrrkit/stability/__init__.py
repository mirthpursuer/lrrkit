"""Precision and stability comparisons."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import DTypeLike

from lrrkit._arrays import freeze_arrays
from lrrkit._operators import OperatorLike, as_matrix, resolve_dtype
from lrrkit.diagnostics import analyze_ritz_pairs
from lrrkit.exceptions import (
    IllConditionedError,
    InsufficientTrialSpaceError,
    InvalidInputError,
    NotPositiveDefiniteError,
    NumericalError,
)
from lrrkit.solvers import rayleigh_ritz

# Failures that a lower-precision run may legitimately suffer. They are
# recorded in the report instead of aborting the comparison.
_RUN_FAILURES = (
    InsufficientTrialSpaceError,
    IllConditionedError,
    NumericalError,
    NotPositiveDefiniteError,
)


@dataclass(frozen=True)
class PrecisionRun:
    """One Rayleigh--Ritz solve carried out in a given floating type.

    Attributes
    ----------
    dtype
        Floating type in which every step was carried out.
    eigenvalues
        Ritz values, or ``None`` when the run failed.
    rank
        Numerical rank retained for the trial space, or ``None``.
    condition_number
        Condition number of the column-normalised ``B``-Gram matrix, or
        ``None``.
    max_relative_residual
        Largest relative residual of the Ritz pairs, or ``None``.
    b_orthogonality_error
        ``||U^H B U - I||_F / sqrt(k)``, or ``None``.
    eigenvalue_deviations
        ``|theta_i - ref_i| / max(1, |ref_i|)`` against the reference, or
        ``None``.
    max_eigenvalue_deviation
        Largest of ``eigenvalue_deviations``, or ``None``.
    error
        Name of the exception that made the run fail, or ``None``.
    """

    dtype: np.dtype[Any]
    eigenvalues: Any | None
    rank: int | None
    condition_number: float | None
    max_relative_residual: float | None
    b_orthogonality_error: float | None
    eigenvalue_deviations: Any | None
    max_eigenvalue_deviation: float | None
    error: str | None

    def __post_init__(self) -> None:
        freeze_arrays(self)


@dataclass(frozen=True)
class PrecisionReport:
    """Side-by-side Rayleigh--Ritz results in several floating types.

    ``reference`` states where the reference eigenvalues come from: the
    caller, or the successful run with the smallest unit roundoff. A
    reference taken from a run is only a self-consistency check; it does not
    prove that the higher-precision run is accurate.
    """

    runs: tuple[PrecisionRun, ...]
    reference: str

    def __post_init__(self) -> None:
        freeze_arrays(self)

    def summary(self) -> str:
        header = f"Precision comparison (reference: {self.reference})"
        rows = []
        for run in self.runs:
            name = np.dtype(run.dtype).name
            if run.error is not None:
                rows.append(f"  {name:<10} failed with {run.error}")
                continue
            rows.append(
                f"  {name:<10} rank {run.rank:<4d} "
                f"Gram cond {run.condition_number:.2e}   "
                f"residual {run.max_relative_residual:.2e}   "
                f"B-orth {run.b_orthogonality_error:.2e}   "
                f"eigenvalue deviation {run.max_eigenvalue_deviation:.2e}"
            )
        return "\n".join([header, *rows])

    def __str__(self) -> str:
        return self.summary()


def compare_precisions(
    A: OperatorLike,
    B: OperatorLike | None,
    basis: Any,
    k: int,
    dtypes: tuple[DTypeLike, ...] = (np.float32, np.float64),
    reference_eigenvalues: Any | None = None,
    *,
    rank_rtol: float | None = None,
    hermitian_tol: float | None = None,
) -> PrecisionReport:
    """Run the same Rayleigh--Ritz solve in several floating types.

    Inputs are cast to each type in ``dtypes`` before anything is computed,
    so rank decisions, orthogonalisation, the reduced solve, and the
    residuals all see that precision. This shows how a trial basis behaves
    when it is produced or consumed in single precision, for example by a
    neural network.

    Parameters
    ----------
    A, B, basis, k
        As in :func:`lrrkit.solvers.rayleigh_ritz`.
    dtypes
        Floating types to compare.
    reference_eigenvalues
        Reference values for the ``k`` computed eigenvalues, used for the
        deviations. Computed in double precision from a full eigensolve
        whenever possible. When omitted, the successful run with the smallest
        unit roundoff serves as the reference.
    rank_rtol, hermitian_tol
        As in :func:`lrrkit.solvers.rayleigh_ritz`.

    Returns
    -------
    PrecisionReport
    """
    if not dtypes:
        raise InvalidInputError("dtypes must not be empty")
    V = as_matrix(basis, "basis")
    runs: list[PrecisionRun] = []
    for dt in dtypes:
        dtype = resolve_dtype(dt, V)
        try:
            result = rayleigh_ritz(
                A, B, V, k, dtype=dtype, rank_rtol=rank_rtol, hermitian_tol=hermitian_tol
            )
        except _RUN_FAILURES as exc:
            runs.append(
                PrecisionRun(dtype, None, None, None, None, None, None, None, type(exc).__name__)
            )
            continue
        report = analyze_ritz_pairs(
            A, B, result.eigenvalues, result.eigenvectors, dtype=dtype, hermitian_tol=hermitian_tol
        )
        runs.append(
            PrecisionRun(
                dtype=dtype,
                eigenvalues=result.eigenvalues,
                rank=result.rank,
                condition_number=result.condition_number,
                max_relative_residual=report.max_relative_residual,
                b_orthogonality_error=result.b_orthogonality_error,
                eigenvalue_deviations=None,
                max_eigenvalue_deviation=None,
                error=None,
            )
        )
    successful = [r for r in runs if r.error is None]
    if reference_eigenvalues is not None:
        reference = np.asarray(reference_eigenvalues, dtype=np.float64)
        if reference.shape != (k,):
            raise InvalidInputError(
                f"reference_eigenvalues must have shape ({k},), got {reference.shape}"
            )
        origin = "supplied reference eigenvalues"
    elif successful:
        best = min(successful, key=lambda r: np.finfo(r.dtype).eps)
        reference = np.asarray(best.eigenvalues, dtype=np.float64)
        origin = f"the {np.dtype(best.dtype).name} run"
    else:
        reference = None
        origin = "none, every run failed"
    if reference is not None:
        completed = []
        for r in runs:
            if r.error is None:
                dev = np.abs(np.asarray(r.eigenvalues, dtype=np.float64) - reference) / np.maximum(
                    1.0, np.abs(reference)
                )
                r = PrecisionRun(
                    r.dtype,
                    r.eigenvalues,
                    r.rank,
                    r.condition_number,
                    r.max_relative_residual,
                    r.b_orthogonality_error,
                    dev,
                    float(np.max(dev, initial=0.0)),
                    None,
                )
            completed.append(r)
        runs = completed
    return PrecisionReport(tuple(runs), origin)


__all__ = [
    "PrecisionReport",
    "PrecisionRun",
    "compare_precisions",
]
