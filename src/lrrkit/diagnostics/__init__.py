"""Reliability diagnostics for Rayleigh--Ritz approximations.

Diagnostics come in three levels, and each answers a different question.

Representation
    Does the trial space contain the target eigenspace? Needs a reference.
Conditioning
    Is the trial basis numerically well behaved? Needs only the basis.
Compatibility
    Are the computed pairs consistent with the equation and with the trial
    space? Needs only the pairs.

A quantity that needs a reference eigenspace is not a posteriori error
estimate; the documentation of each report says what it can and cannot show.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import DTypeLike

from lrrkit._arrays import freeze_arrays
from lrrkit._operators import Array, OperatorLike, as_matrix, as_operator, resolve_dtype, symmetrize
from lrrkit.exceptions import InvalidInputError
from lrrkit.subspace import (
    BOrthonormalBasis,
    PrincipalAngles,
    b_orthogonality_error,
    b_orthonormalize,
    gram_analysis,
    principal_angles,
)

_RESIDUAL_CAUTION = (
    "A small residual shows that each pair nearly solves the equation. It does not by itself "
    "prove an accurate eigenvector: inside a cluster of close eigenvalues any vector of the "
    "cluster's eigenspace has a small residual, and the eigenvector error is amplified by the "
    "inverse of the spectral gap."
)


def _stats(values: Array | None) -> str:
    if values is None or values.size == 0:
        return "not available"
    return f"max {np.abs(values).max():.3e}   mean {np.abs(values).mean():.3e}"


def _lines(report: Any, title: str, rows: list[tuple[str, Array | None | float]]) -> str:
    width = max(len(name) for name, _ in rows)
    out = [title]
    for name, value in rows:
        if isinstance(value, bool):
            text = "yes" if value else "no"
        elif isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            text = str(int(value))
        elif isinstance(value, (float, np.floating)):
            text = "not available" if not np.isfinite(value) else f"{float(value):.3e}"
        else:
            text = _stats(value)
        out.append(f"  {name.ljust(width)}  {text}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Representation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RepresentationReport:
    """How well a trial space represents a target subspace.

    Attributes
    ----------
    angles
        Principal angles in radians between the trial space and the target
        space, ascending, one per dimension of the larger space. An angle of
        ``pi/2`` marks a direction of the larger space that the smaller one
        cannot contain.
    cosines, sines
        Cosine and sine of the first ``min(p, q)`` angles, where ``p`` and
        ``q`` are the numerical ranks of the two spaces.
    max_sin_theta
        ``max_j ||(I - P_trial) u_j||_B`` over a ``B``-orthonormal basis
        ``u_j`` of the target space: the target subspace coverage error,
        the relative size of the worst-represented target direction. A
        target direction the trial space is too small to contain counts as
        fully uncovered. Directions of the trial space that are not needed
        to represent the target do not enter.
    rms_sin_theta
        Root-mean-square of the same sines over the target space.
    target_coverage
        Largest cosine, ``||P_trial U_target||_B`` in the operator norm: the best-covered
        direction of the target space.
    subspace_distance
        Geodesic Grassmann distance ``sqrt(sum of squared angles)``.
    trial_rank, target_rank
        Numerical ranks of the two input bases.
    trial_dimension, target_dimension
        Numbers of columns of the two input bases.

    Notes
    -----
    All quantities are invariant under invertible changes of either basis, so
    they are meaningful for clustered eigenvalues where individual
    eigenvectors are not unique. They require a reference eigenspace and are
    therefore not available without one.
    """

    angles: Array
    cosines: Array
    sines: Array
    max_sin_theta: float
    rms_sin_theta: float
    target_coverage: float
    subspace_distance: float
    trial_rank: int
    target_rank: int
    trial_dimension: int
    target_dimension: int

    def __post_init__(self) -> None:
        freeze_arrays(self)

    def summary(self) -> str:
        return _lines(
            self,
            "Representation diagnostics (trial space versus target subspace)",
            [
                ("principal angles [rad]", self.angles),
                ("sin(theta)", self.sines),
                ("max sin(theta), coverage error", self.max_sin_theta),
                ("rms sin(theta)", self.rms_sin_theta),
                ("target coverage, max cos(theta)", self.target_coverage),
                ("Grassmann distance", self.subspace_distance),
                ("trial numerical rank", self.trial_rank),
                ("target numerical rank", self.target_rank),
            ],
        )


def analyze_representation(
    basis: Any,
    target: Any,
    B: OperatorLike | None = None,
    *,
    rank_rtol: float | None = None,
    dtype: DTypeLike | None = None,
    hermitian_tol: float | None = None,
) -> RepresentationReport:
    """Measure how well ``span(basis)`` covers ``span(target)``.

    ``target`` is typically a reference eigenspace, for example the columns
    of the eigenvectors returned by ``scipy.linalg.eigh``. Both arguments are
    bases with columns as vectors; neither has to be orthogonal.
    """
    T = as_matrix(target, "target")
    V = as_matrix(basis, "basis")
    result: PrincipalAngles = principal_angles(
        V, T, B, rank_rtol=rank_rtol, dtype=dtype, hermitian_tol=hermitian_tol
    )
    target_rank = result.right_rank
    shared = min(len(result.cosines), len(result.sines))
    # Directions of the target space that the trial space is too small to
    # contain count as uncovered, with sin(theta) = 1.
    uncovered = max(0, target_rank - result.left_rank)
    if result.sines.size:
        max_sin = max(float(np.max(np.abs(result.sines))), 1.0 if uncovered else 0.0)
        rms_sin = float(np.sqrt((np.sum(result.sines**2) + uncovered) / target_rank))
    else:
        max_sin = 1.0 if uncovered else float("nan")
        rms_sin = 1.0 if uncovered else float("nan")
    return RepresentationReport(
        angles=result.angles,
        cosines=result.cosines,
        sines=result.sines,
        max_sin_theta=max_sin,
        rms_sin_theta=rms_sin,
        target_coverage=float(result.cosines[0]) if shared else float("nan"),
        subspace_distance=result.distance,
        trial_rank=result.left_rank,
        target_rank=result.right_rank,
        trial_dimension=int(V.shape[1]),
        target_dimension=int(T.shape[1]),
    )


# ---------------------------------------------------------------------------
# Conditioning
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ConditioningReport:
    """Numerical conditioning of a trial basis.

    Attributes
    ----------
    gram
        The ``B``-Gram matrix ``V^H B V`` of the input basis.
    gram_eigenvalues
        Its eigenvalues, ascending. Small positive eigenvalues relative to
        the largest indicate near-linear dependence.
    gram_condition_number
        ``lambda_max / lambda_min`` of ``gram``; ``inf`` unless all are
        positive. This number depends on the scaling of the columns.
    normalized_gram_eigenvalues
        Eigenvalues of the column-normalised Gram matrix, which is
        independent of column scaling and has unit diagonal. They measure
        linear dependence on their own.
    normalized_condition_number
        Ratio of the largest to the smallest retained normalised eigenvalue.
    rank
        Number of normalised eigenvalues at least ``rank_rtol`` times the
        largest; the rank that :func:`rayleigh_ritz` would retain.
    rank_deficient
        ``rank`` is smaller than the number of basis columns. Directions
        were or will be discarded.
    ill_conditioned
        ``normalized_condition_number`` exceeds ``condition_threshold``. As a
        rule of thumb the error of ``B``-orthonormalisation is about
        ``normalized_condition_number * eps``.
    b_orthogonality_error
        ``||V^H B V - I||_F / sqrt(m)`` of the input basis itself; zero for a
        basis that is already ``B``-orthonormal.
    positive_semidefinite
        Whether the Gram matrix is positive semidefinite within roundoff.
        ``False`` means ``B`` is not a valid mass operator on the basis.
    """

    gram: Array
    gram_eigenvalues: Array
    gram_condition_number: float
    normalized_gram_eigenvalues: Array
    normalized_condition_number: float
    rank: int
    rank_deficient: bool
    ill_conditioned: bool
    condition_threshold: float
    b_orthogonality_error: float
    positive_semidefinite: bool

    def __post_init__(self) -> None:
        freeze_arrays(self)

    def summary(self) -> str:
        return _lines(
            self,
            "Conditioning diagnostics (trial basis)",
            [
                ("Gram condition number", self.gram_condition_number),
                ("Gram eigenvalues", self.gram_eigenvalues),
                ("normalised Gram eigenvalues", self.normalized_gram_eigenvalues),
                ("normalised Gram condition number", self.normalized_condition_number),
                ("numerical rank", self.rank),
                ("rank deficient", self.rank_deficient),
                ("ill conditioned", self.ill_conditioned),
                ("B-orthogonality error of the input columns", self.b_orthogonality_error),
                ("Gram positive semidefinite", self.positive_semidefinite),
            ],
        )


def analyze_conditioning(
    basis: Any,
    B: OperatorLike | None = None,
    *,
    rank_rtol: float | None = None,
    condition_threshold: float = 1e8,
    dtype: DTypeLike | None = None,
    hermitian_tol: float | None = None,
) -> ConditioningReport:
    """Report the conditioning and the numerical rank of a trial basis.

    This needs no reference solution. It tells whether the basis is safe to
    orthogonalise, not whether it contains the wanted eigenspace.
    """
    if not 0.0 < condition_threshold < float("inf"):
        raise InvalidInputError("condition_threshold must be positive and finite")
    analysis = gram_analysis(
        basis, B, rank_rtol=rank_rtol, dtype=dtype, hermitian_tol=hermitian_tol
    )
    columns = analysis.gram.shape[0]
    orth = b_orthogonality_error(basis, B, dtype=dtype, hermitian_tol=hermitian_tol)
    return ConditioningReport(
        gram=analysis.gram,
        gram_eigenvalues=analysis.eigenvalues,
        gram_condition_number=analysis.condition_number,
        normalized_gram_eigenvalues=analysis.normalized_eigenvalues,
        normalized_condition_number=analysis.normalized_condition_number,
        rank=analysis.rank,
        rank_deficient=analysis.rank < columns,
        ill_conditioned=analysis.normalized_condition_number > condition_threshold,
        condition_threshold=condition_threshold,
        b_orthogonality_error=orth,
        positive_semidefinite=analysis.positive_semidefinite,
    )


# ---------------------------------------------------------------------------
# Compatibility
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CompatibilityReport:
    """Consistency of computed pairs with the equation and the trial space.

    Attributes
    ----------
    residual_norms
        ``||A u - lambda B u||_2`` for each pair. This has the unit of ``A``
        and is not comparable across problems.
    relative_residuals
        ``||A u - lambda B u||_2 / (||A u||_2 + |lambda| ||B u||_2)``. The
        denominator is the size of the two terms that were subtracted, so
        the ratio is a normwise backward-error type quantity. It stays finite
        when ``lambda = 0``.
    relative_residuals_b
        ``||A u - lambda B u||_{B^{-1}} / (|lambda| ||u||_B)``, the natural
        norm of the generalised problem. It is ``inf`` for ``lambda = 0``
        with a nonzero residual, and ``None`` for a sparse or callable ``B``
        when no ``solve_b`` is given.
    galerkin_defects
        ``||Q^H (A u - lambda B u)||_2 / (||A u||_2 + |lambda| ||B u||_2)``
        for a ``B``-orthonormal basis ``Q`` of the trial space. The residual
        of a Ritz vector has no component in the trial space, so this is at
        roundoff level for genuine Ritz pairs. A large value means the
        vectors were not obtained from this trial space. ``None`` without
        ``basis``.
    reduced_relative_residuals
        Relative residual of the reduced pair: with ``z = Q^H B u`` the
        coordinates of ``u``, it is ``||A_r z - lambda B_r z||_2 /
        (||A_r z||_2 + |lambda| ||B_r z||_2)``. ``None`` without ``basis``.
    rayleigh_quotient_deviations
        ``|u^H A u / u^H B u - lambda| / max(1, |lambda|)``. Zero when each
        reported value is the Rayleigh quotient of its vector.
    b_orthogonality_error
        ``||U^H B U - I||_F / sqrt(k)`` of the supplied vectors.
    normalization_error
        Largest ``| ||u_j||_B - 1 |``.

    Notes
    -----
    All quantities except the residual norms are dimensionless. None of them
    measures the distance to the true eigenvectors.
    """

    eigenvalues: Array
    residual_norms: Array
    relative_residuals: Array
    relative_residuals_b: Array | None
    galerkin_defects: Array | None
    reduced_relative_residuals: Array | None
    rayleigh_quotient_deviations: Array
    b_orthogonality_error: float
    normalization_error: float

    def __post_init__(self) -> None:
        freeze_arrays(self)

    @property
    def max_relative_residual(self) -> float:
        return float(np.max(self.relative_residuals))

    def summary(self) -> str:
        text = _lines(
            self,
            f"Compatibility diagnostics ({len(self.eigenvalues)} pairs)",
            [
                ("residual norm ||Au - lambda Bu||_2", self.residual_norms),
                ("relative residual", self.relative_residuals),
                ("relative residual, B^-1 norm", self.relative_residuals_b),
                ("Galerkin defect", self.galerkin_defects),
                ("reduced relative residual", self.reduced_relative_residuals),
                ("Rayleigh quotient deviation", self.rayleigh_quotient_deviations),
                ("B-orthogonality error", self.b_orthogonality_error),
                ("B-normalisation error", self.normalization_error),
            ],
        )
        return text + "\n" + _RESIDUAL_CAUTION

    def __str__(self) -> str:
        return self.summary()


def analyze_ritz_pairs(
    A: OperatorLike,
    B: OperatorLike | None,
    eigenvalues: Any,
    eigenvectors: Any,
    basis: Any | None = None,
    *,
    solve_b: Callable[[Array], Array] | None = None,
    rank_rtol: float | None = None,
    dtype: DTypeLike | None = None,
    hermitian_tol: float | None = None,
) -> CompatibilityReport:
    """Compute residuals and Galerkin consistency of eigenvalue-eigenvector pairs.

    Parameters
    ----------
    A, B
        Operators of ``A x = lambda B x``; ``B=None`` for the standard
        problem.
    eigenvalues
        Array of shape ``(k,)``.
    eigenvectors
        Array of shape ``(n, k)`` with the vectors as columns.
    basis
        Trial basis used to compute the pairs. When given, the Galerkin
        defect and the reduced residual are reported; they are ``None``
        otherwise.
    solve_b
        ``solve_b(X)`` returning ``B^{-1} X``. Needed for
        ``relative_residuals_b`` when ``B`` is sparse or callable.
    rank_rtol, dtype, hermitian_tol
        As in :func:`lrrkit.subspace.b_orthonormalize`.

    Returns
    -------
    CompatibilityReport
    """
    lam = np.asarray(eigenvalues)
    if lam.ndim != 1 or lam.shape[0] == 0:
        raise InvalidInputError("eigenvalues must be a non-empty one-dimensional array")
    U = as_matrix(eigenvectors, "eigenvectors")
    if U.shape[1] != lam.shape[0]:
        raise InvalidInputError(
            f"got {lam.shape[0]} eigenvalues but {U.shape[1]} eigenvector column(s)"
        )
    if np.iscomplexobj(lam):
        raise InvalidInputError("eigenvalues of a Hermitian problem must be real")
    lam = np.array(lam, dtype=np.float64, copy=True)
    if not np.isfinite(lam).all():
        raise InvalidInputError("eigenvalues contain NaN or infinite values")
    Aop = as_operator(A, U.shape[0], "A", hermitian_tol)
    Bop = as_operator(B, U.shape[0], "B", hermitian_tol)
    work = resolve_dtype(dtype, U, Aop, Bop)
    Aop = Aop.cast(work)
    Bop = Bop.cast(work)
    U = U.astype(work, copy=False)
    lam_w = lam.astype(np.finfo(work).dtype) if work.kind == "f" else lam
    AU = Aop.apply(U)
    BU = Bop.apply(U)
    R = AU - BU * lam_w
    scale = np.linalg.norm(AU, axis=0) + np.abs(lam_w) * np.linalg.norm(BU, axis=0)
    residual_norms = np.linalg.norm(R, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        # The residual never exceeds the scale, so a zero scale means an
        # exactly satisfied pair such as A u = 0 with lambda = 0.
        relative = np.where(scale > 0, residual_norms / np.where(scale > 0, scale, 1.0), 0.0)
    relative_b = None
    solver = solve_b
    if solver is None and Bop.can_solve:
        solver = Bop.solve
    if solver is not None:
        BR = np.asarray(solver(R))
        r_energy = np.sqrt(np.clip(np.real(np.einsum("ij,ij->j", R.conj(), BR)), 0.0, None))
        u_energy = np.sqrt(np.clip(np.real(np.einsum("ij,ij->j", U.conj(), BU)), 0.0, None))
        with np.errstate(divide="ignore", invalid="ignore"):
            relative_b = np.where(r_energy > 0, r_energy / (np.abs(lam_w) * u_energy), 0.0)
    Q: BOrthonormalBasis | None = None
    galerkin = reduced = None
    if basis is not None:
        Q = (
            basis
            if isinstance(basis, BOrthonormalBasis)
            else b_orthonormalize(
                basis, Bop, rank_rtol=rank_rtol, dtype=work, hermitian_tol=hermitian_tol
            )
        )
        PQ = Q.basis.conj().T @ R
        galerkin = np.linalg.norm(PQ, axis=0) / np.where(scale > 0, scale, 1.0)
        Z = Q.basis.conj().T @ BU
        A_r = symmetrize(Q.basis.conj().T @ Aop.apply(Q.basis))
        B_r = symmetrize(Q.basis.conj().T @ Q.b_basis)
        RZ = A_r @ Z - (B_r @ Z) * lam_w
        reduced = np.linalg.norm(RZ, axis=0) / np.where(scale > 0, scale, 1.0)
    diag_a = np.real(np.einsum("ij,ij->j", U.conj(), AU))
    diag_b = np.real(np.einsum("ij,ij->j", U.conj(), BU))
    with np.errstate(divide="ignore", invalid="ignore"):
        quotient = np.where(diag_b != 0, diag_a / diag_b, np.nan)
    deviation = np.abs(quotient - lam) / np.maximum(1.0, np.abs(lam))
    return CompatibilityReport(
        eigenvalues=lam,
        residual_norms=residual_norms,
        relative_residuals=relative,
        relative_residuals_b=relative_b,
        galerkin_defects=galerkin,
        reduced_relative_residuals=reduced,
        rayleigh_quotient_deviations=deviation,
        b_orthogonality_error=b_orthogonality_error(U, Bop),
        normalization_error=float(np.abs(np.sqrt(np.clip(diag_b, 0.0, None)) - 1.0).max()),
    )


__all__ = [
    "CompatibilityReport",
    "ConditioningReport",
    "RepresentationReport",
    "analyze_conditioning",
    "analyze_representation",
    "analyze_ritz_pairs",
]
