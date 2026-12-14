"""Subspace construction and analysis.

This module works with bases stored as two-dimensional arrays whose columns
are the basis vectors: a basis of an ``m``-dimensional subspace of
``C^n`` is an ``(n, m)`` array. Bases need not be orthogonal or linearly
independent.

All inner products may be weighted by a Hermitian positive definite mass
operator ``B``; pass ``B=None`` for the Euclidean inner product.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import DTypeLike, NDArray

from lrrkit._arrays import freeze_arrays
from lrrkit._operators import (
    Array,
    OperatorLike,
    as_matrix,
    as_operator,
    resolve_dtype,
    roundoff,
    symmetrize,
)
from lrrkit.exceptions import (
    InsufficientTrialSpaceError,
    InvalidInputError,
    NotPositiveDefiniteError,
    NumericalError,
)


def _default_rank_rtol(dtype: np.dtype[Any]) -> float:
    """Relative eigenvalue threshold for the column-normalised Gram matrix.

    The default sits above the roundoff floor of a Gram matrix formed in
    ``dtype`` and is never smaller than ``1e-10``.
    """
    return max(1e-10, 1e3 * roundoff(dtype))


@dataclass(frozen=True)
class BOrthonormalBasis:
    """A basis whose columns are orthonormal in the ``B`` inner product.

    Attributes
    ----------
    basis
        Array of shape ``(n, r)`` with ``basis.conj().T @ b_basis = I``.
    b_basis
        ``B @ basis``, stored so that later steps need not reapply ``B``.
    rank
        Numerical rank ``r`` that was retained.
    input_columns
        Number of columns of the input basis.
    zero_norm_columns
        Columns dropped before orthogonalisation because the column is zero
        or lies in the null space of ``B``.
    gram_eigenvalues
        Eigenvalues of the column-normalised ``B``-Gram matrix, ascending.
    retained
        Boolean mask over ``gram_eigenvalues`` marking the retained eigenvalues.
    condition_number
        Ratio of the largest to the smallest retained eigenvalue of the
        column-normalised ``B``-Gram matrix.
    """

    basis: Array
    b_basis: Array
    rank: int
    input_columns: int
    zero_norm_columns: int
    gram_eigenvalues: Array
    retained: NDArray[np.bool_]
    condition_number: float

    def __post_init__(self) -> None:
        freeze_arrays(self)

    @property
    def truncated(self) -> bool:
        """True when directions were removed from the input basis."""
        return self.rank < self.input_columns

    @property
    def b_orthogonality_error(self) -> float:
        """``||U^H B U - I||_F / sqrt(r)`` for the returned basis."""
        return float(
            np.linalg.norm(self.basis.conj().T @ self.b_basis - np.eye(self.rank))
            / np.sqrt(self.rank)
        )


def b_orthonormalize(
    basis: Any,
    B: OperatorLike | None = None,
    *,
    rank_rtol: float | None = None,
    dtype: DTypeLike | None = None,
    hermitian_tol: float | None = None,
) -> BOrthonormalBasis:
    """Orthonormalise the retained part of a basis in the ``B`` inner product.

    The retained subspace is the span of the input basis with every direction
    whose contribution is below the rank threshold removed. The procedure is
    symmetric (Lowdin-type): every retained direction is a linear combination
    of all input columns that carry it, and no column is preferred. Columns
    are first scaled to unit largest entry, so the output basis is the same
    for any rescaling of the input columns. It is not the same for a
    general change of basis, which mixes the columns.

    Parameters
    ----------
    basis
        Array of shape ``(n, m)`` whose columns span the trial space.
    B
        Hermitian positive (semi)definite mass operator, or ``None`` for the
        Euclidean inner product.
    rank_rtol
        Relative threshold on the eigenvalues of the column-normalised
        ``B``-Gram matrix ``D^{-1/2} V^H B V D^{-1/2}``, where ``D`` is its
        diagonal. Eigenvalues below ``rank_rtol * largest`` are discarded.
        Because eigenvalues are squares of singular values, a Gram-eigenvalue
        ratio ``rank_rtol`` corresponds to a singular-value ratio of about
        ``sqrt(rank_rtol)``. The default is ``max(1e-10, 1e3 * eps)`` of the
        working dtype. A column whose ``B``-norm squared is below
        ``min(rank_rtol, 1e3 * eps)`` times the largest one is dropped first
        and counted in ``zero_norm_columns``.
    dtype
        Working floating type. By default the common floating type of all
        inputs; integers promote to float64.
    hermitian_tol
        Absolute tolerance of the Hermiticity check for stored operators.

    Returns
    -------
    BOrthonormalBasis

    Raises
    ------
    NotPositiveDefiniteError
        If ``B`` has a negative diagonal entry or a materially negative
        Gram eigenvalue on the trial space.
    InsufficientTrialSpaceError
        If no direction survives, i.e. the numerical rank is zero.
    NumericalError
        If the second orthogonalisation pass fails.

    Notes
    -----
    Zero columns and columns whose ``B``-norm is zero up to roundoff are
    removed and counted in ``zero_norm_columns``. They contribute no
    direction to the trial space.
    Positive definiteness of ``B`` is verified only on the trial space; the
    routine never needs ``B`` to be positive definite elsewhere.
    """
    V = as_matrix(basis, "basis")
    Bop = as_operator(B, V.shape[0], "B", hermitian_tol)
    work = resolve_dtype(dtype, V, Bop)
    V = V.astype(work, copy=False)
    Bop = Bop.cast(work)
    rtol = _default_rank_rtol(work) if rank_rtol is None else float(rank_rtol)
    if not 0.0 < rtol < 1.0:
        raise InvalidInputError(f"rank_rtol must lie in (0, 1), got {rank_rtol}")
    input_columns = V.shape[1]
    V, zero_columns = _prescale_columns(V)
    if V.shape[1] == 0:
        raise InsufficientTrialSpaceError(0, 1, "every column of the basis is zero")
    BV = Bop.apply(V)
    G = symmetrize(V.conj().T @ BV)
    norms2 = np.real(np.diag(G))
    # A column's B-norm squared is a sum of nonnegative terms for a positive
    # semidefinite B, so only roundoff can make it negative; a value near the
    # largest one indicates that B is not positive semidefinite.
    zero_tol = min(rtol, 1e3 * roundoff(work)) * float(norms2.max(initial=0.0))
    negative_tol = 1e3 * roundoff(work) * float(norms2.max(initial=0.0))
    if np.any(norms2 < -negative_tol) and np.any(norms2 > 0):
        raise NotPositiveDefiniteError(
            "B is not positive semidefinite on the trial space: a basis column has "
            f"negative B-norm squared (minimum {norms2.min():.3e})"
        )
    keep = norms2 > zero_tol
    if np.any(norms2 < 0) and not keep.any():
        raise NotPositiveDefiniteError(
            "B is not positive semidefinite on the trial space: a basis column has "
            f"negative B-norm squared (minimum {norms2.min():.3e})"
        )
    zero_columns += int((~keep).sum())
    if not keep.any():
        raise InsufficientTrialSpaceError(0, 1, "every column of the basis has zero B-norm")
    scale = np.sqrt(norms2[keep])
    Vn = V[:, keep] / scale
    BVn = BV[:, keep] / scale
    return _whiten(Vn, BVn, input_columns, zero_columns, rtol)


def _prescale_columns(V: Array) -> tuple[Array, int]:
    """Scale every nonzero column to unit Euclidean norm; drop zero columns.

    The largest entry is removed first, which keeps squared norms from
    overflowing or underflowing. Scaling makes the later rank test
    independent of how the columns are scaled.
    """
    largest = np.abs(V).max(axis=0)
    nonzero = largest > 0
    W = V[:, nonzero] / largest[nonzero]
    return W / np.sqrt(np.real(np.einsum("ij,ij->j", W.conj(), W))), int((~nonzero).sum())


def _eigh(M: Array) -> tuple[Array, Array]:
    try:
        return np.linalg.eigh(M)
    except np.linalg.LinAlgError as exc:
        raise NumericalError(f"the eigensolver of a Gram matrix did not converge: {exc}") from exc


def _eigvalsh(M: Array) -> Array:
    try:
        return np.linalg.eigvalsh(M).real
    except np.linalg.LinAlgError as exc:
        raise NumericalError(f"the eigensolver of a Gram matrix did not converge: {exc}") from exc


def _whiten(
    Vn: Array,
    BVn: Array,
    input_columns: int,
    zero_columns: int,
    rtol: float,
) -> BOrthonormalBasis:
    """Whiten a basis whose columns have unit B-norm (first and second pass)."""
    Gc = symmetrize(Vn.conj().T @ BVn)
    w, X = _eigh(Gc)
    eps = roundoff(np.dtype(Vn.dtype))
    if w[0] < -1e4 * eps * max(1.0, float(w[-1])):
        raise NotPositiveDefiniteError(
            "B is not positive semidefinite on the trial space: the normalised B-Gram matrix "
            f"has eigenvalue {w[0]:.3e} against a largest eigenvalue {w[-1]:.3e}"
        )
    w = np.clip(w, 0.0, None)
    retained = w >= rtol * w[-1]
    if not retained.any():
        raise InsufficientTrialSpaceError(0, 1)
    wr = w[retained]
    Q = Vn @ (X[:, retained] / np.sqrt(wr))
    BQ = BVn @ (X[:, retained] / np.sqrt(wr))
    # Second Lowdin pass: restores B-orthogonality lost to roundoff in the first.
    Gq = symmetrize(Q.conj().T @ BQ)
    wq, Xq = _eigh(Gq)
    if wq[0] <= 0:
        raise NumericalError(
            "B-orthonormalisation failed: the second Gram matrix is not positive definite "
            f"(smallest eigenvalue {wq[0]:.3e}). "
            "B may not be positive definite near the trial space"
        )
    T = (Xq / np.sqrt(wq)) @ Xq.conj().T
    Q = Q @ T
    BQ = BQ @ T
    rank = int(retained.sum())
    return BOrthonormalBasis(
        basis=Q,
        b_basis=BQ,
        rank=rank,
        input_columns=input_columns,
        zero_norm_columns=zero_columns,
        gram_eigenvalues=w,
        retained=retained,
        condition_number=float(w[-1] / wr[0]),
    )


def orthonormalize(
    basis: Any,
    *,
    rank_rtol: float | None = None,
    dtype: DTypeLike | None = None,
) -> BOrthonormalBasis:
    """Orthonormalise a basis in the Euclidean inner product (``B = I``).

    See :func:`b_orthonormalize`; ``B`` is the identity.
    """
    return b_orthonormalize(basis, None, rank_rtol=rank_rtol, dtype=dtype)


def gram(
    basis: Any,
    B: OperatorLike | None = None,
    *,
    dtype: DTypeLike | None = None,
    hermitian_tol: float | None = None,
) -> Array:
    """Return the Hermitian ``B``-Gram matrix ``V^H B V`` of a basis.

    The matrix is symmetrised, which removes roundoff asymmetry of order
    ``eps``. Shape ``(m, m)`` for a basis of shape ``(n, m)``.
    """
    V = as_matrix(basis, "basis")
    Bop = as_operator(B, V.shape[0], "B", hermitian_tol)
    work = resolve_dtype(dtype, V, Bop)
    V = V.astype(work, copy=False)
    return symmetrize(V.conj().T @ Bop.cast(work).apply(V))


def b_norm(basis: Any, B: OperatorLike | None = None) -> NDArray[np.float64]:
    """Return the ``B``-norm of every column of a basis, computed in double precision.

    Negative squared norms yield ``nan``, which indicates that ``B`` is not
    positive semidefinite on the basis.
    """
    V0 = as_matrix(basis, "basis")
    complex_input = np.iscomplexobj(V0) or (isinstance(B, np.ndarray) and np.iscomplexobj(B))
    work = np.dtype(np.complex128 if complex_input else np.float64)
    V = V0.astype(work, copy=False)
    Bop = as_operator(B, V.shape[0], "B", None).cast(work)
    BV = np.asarray(Bop.apply(V), dtype=work)
    squared = np.einsum("ij,ij->j", np.asarray(V, dtype=work).conj(), BV).real
    return np.sqrt(np.where(squared >= 0, squared, np.nan))


def b_orthogonality_error(
    basis: Any,
    B: OperatorLike | None = None,
    *,
    norm: str = "fro",
    dtype: DTypeLike | None = None,
    hermitian_tol: float | None = None,
) -> float:
    """Distance of a basis from being ``B``-orthonormal.

    With ``norm='fro'`` the result is ``||V^H B V - I||_F / sqrt(m)``, the
    root-mean-square deviation of the Gram entries from the identity, which
    does not grow with the number of columns. With ``norm='max'`` it is the
    largest absolute entry of ``V^H B V - I``.
    """
    if norm not in ("fro", "max"):
        raise InvalidInputError(f"norm must be 'fro' or 'max', got {norm!r}")
    G = gram(basis, B, dtype=dtype, hermitian_tol=hermitian_tol)
    E = G - np.eye(G.shape[0], dtype=G.dtype)
    if norm == "max":
        return float(np.abs(E).max()) if E.size else 0.0
    return float(np.linalg.norm(E) / np.sqrt(G.shape[0]))


@dataclass(frozen=True)
class GramAnalysis:
    """Spectral description of the ``B``-Gram matrix of a basis.

    Attributes
    ----------
    gram
        The matrix ``V^H B V``.
    eigenvalues
        Its eigenvalues, ascending.
    condition_number
        ``lambda_max / lambda_min`` of ``gram``; ``inf`` unless all
        eigenvalues are positive. This depends on how the basis is scaled.
    normalized_eigenvalues
        Eigenvalues of the column-normalised Gram matrix. When ``B`` is
        positive semidefinite these lie in ``[0, m]``; their spread measures
        linear dependence independently of column scaling.
    normalized_condition_number
        Ratio of the largest to the smallest *retained* normalised eigenvalue,
        where retained means at least ``rank_rtol`` times the largest; ``inf``
        when the Gram matrix is not positive semidefinite.
    rank
        Number of retained eigenvalues.
    positive_semidefinite
        Whether the normalised Gram matrix is positive semidefinite within
        roundoff.
    """

    gram: Array
    eigenvalues: Array
    condition_number: float
    normalized_eigenvalues: Array
    normalized_condition_number: float
    rank: int
    positive_semidefinite: bool

    def __post_init__(self) -> None:
        freeze_arrays(self)


def gram_analysis(
    basis: Any,
    B: OperatorLike | None = None,
    *,
    rank_rtol: float | None = None,
    dtype: DTypeLike | None = None,
    hermitian_tol: float | None = None,
) -> GramAnalysis:
    """Analyse the conditioning and numerical rank of the ``B``-Gram matrix.

    Unlike :func:`b_orthonormalize`, this function reports a basis whose
    Gram matrix is not positive semidefinite instead of raising. ``rank`` is
    then counted on the raw eigenvalues, which is only meaningful as a rough
    indication.
    """
    V = as_matrix(basis, "basis")
    Bop = as_operator(B, V.shape[0], "B", hermitian_tol)
    work = resolve_dtype(dtype, V, Bop)
    V = V.astype(work, copy=False)
    BV = Bop.cast(work).apply(V)
    G = symmetrize(V.conj().T @ BV)
    eig = _eigvalsh(G)
    positive = eig > 0
    condition = float(eig[-1] / eig[0]) if positive.all() else float("inf")
    rtol = _default_rank_rtol(work) if rank_rtol is None else float(rank_rtol)
    if not 0.0 < rtol < 1.0:
        raise InvalidInputError(f"rank_rtol must lie in (0, 1), got {rank_rtol}")
    if not positive.all():
        tol = 1e4 * roundoff(work) * max(1.0, float(np.abs(eig).max()))
        semidefinite = bool(eig[0] >= -tol)
        return GramAnalysis(
            gram=G,
            eigenvalues=eig,
            condition_number=condition,
            normalized_eigenvalues=np.empty(0),
            normalized_condition_number=float("inf"),
            rank=int((np.abs(eig) >= rtol * np.abs(eig).max()).sum()),
            positive_semidefinite=semidefinite,
        )
    corr = gram(_prescale_columns(V)[0], Bop, dtype=work)
    we = _eigvalsh(corr)
    we = np.clip(we, 0.0, None)
    retained = we >= rtol * we[-1]
    return GramAnalysis(
        gram=G,
        eigenvalues=eig,
        condition_number=condition,
        normalized_eigenvalues=we,
        normalized_condition_number=float(we[-1] / we[retained][0]),
        rank=int(retained.sum()),
        positive_semidefinite=True,
    )


def effective_rank(
    M: Any, rtol: float | None = None, *, return_singular_values: bool = False
) -> Any:
    """Numerical rank of a matrix from its singular values.

    A singular value counts when it exceeds ``rtol`` times the largest one.
    The default ``rtol`` is ``max(shape) * eps`` of the matrix dtype, as in
    ``numpy.linalg.matrix_rank``. This criterion is stated in singular values
    and is therefore stricter than the Gram-eigenvalue criterion used by
    :func:`b_orthonormalize`.
    """
    M = np.asarray(M)
    if M.dtype.kind not in "biufc":
        raise InvalidInputError(f"matrix has non-numeric dtype {M.dtype}")
    if M.ndim != 2:
        raise InvalidInputError(f"matrix must be two-dimensional, got shape {M.shape}")
    s = np.linalg.svd(M, compute_uv=False)
    if rtol is None:
        rtol = max(M.shape) * (
            np.finfo(float).eps if M.dtype.kind != "f" else np.finfo(M.dtype.type).eps
        )
    elif not 0.0 < rtol < 1.0:
        raise InvalidInputError(f"rtol must lie in (0, 1), got {rtol}")
    rank = int((s >= rtol * s[0]).sum()) if s.size and s[0] > 0 else 0
    if return_singular_values:
        return rank, s
    return rank


@dataclass(frozen=True)
class PrincipalAngles:
    """Principal angles between two subspaces in the ``B`` inner product.

    Attributes
    ----------
    angles
        Principal angles in radians, in nondecreasing order, one for each of
        the ``max(p, q)`` dimensions of the two subspaces. Angles beyond
        ``min(p, q)`` are ``pi/2``: the larger subspace has directions that
        the smaller one cannot contain.
    cosines, sines
        ``cos`` and ``sin`` of the first ``min(p, q)`` angles.
    left_rank, right_rank
        Numerical ranks of the two input bases.
    max_sin, rms_sin
        Largest and root-mean-square sine over all ``max(p, q)`` angles.
        This compares the two subspaces symmetrically: it equals one
        whenever they have different dimensions, even if the smaller lies
        inside the larger. To measure how well one space covers another,
        use :func:`lrrkit.analyze_representation`.
    distance
        Geodesic distance on the Grassmann manifold, ``sqrt(sum of angles²)``.
    """

    angles: Array
    cosines: Array
    sines: Array
    left_rank: int
    right_rank: int

    def __post_init__(self) -> None:
        freeze_arrays(self)

    @property
    def max_sin(self) -> float:
        return float(np.sin(self.angles).max())

    @property
    def rms_sin(self) -> float:
        return float(np.sqrt(np.mean(np.sin(self.angles) ** 2)))

    @property
    def distance(self) -> float:
        return float(np.linalg.norm(self.angles))


def principal_angles(
    left: Any,
    right: Any,
    B: OperatorLike | None = None,
    *,
    rank_rtol: float | None = None,
    dtype: DTypeLike | None = None,
    hermitian_tol: float | None = None,
) -> PrincipalAngles:
    """Principal angles between ``span(left)`` and ``span(right)``.

    Both bases are first orthonormalised in the ``B`` inner product, so the
    result depends only on the two subspaces: it is unchanged by any
    invertible change of basis, by column scaling, and by linear dependence
    among the columns. The cosines are the singular values of the cross-Gram
    matrix ``Q_left^H B Q_right`` of the orthonormalised bases.

    Singular values outside ``[0, 1]`` by more than ``100 * eps`` raise
    :class:`NumericalError`, because such a value means that an operator is
    not Hermitian or positive definite or that a basis is invalid; values
    within that tolerance are clipped. Sines are computed from the projection
    residual rather than from ``sqrt(1 - cos²)``, which keeps small angles
    accurate.

    ``B=None`` gives Euclidean principal angles.
    """
    U = as_matrix(left, "left")
    W = as_matrix(right, "right")
    if U.shape[0] != W.shape[0]:
        raise InvalidInputError(
            f"the two bases must live in the same space, got {U.shape[0]} and {W.shape[0]}"
        )
    Bop = as_operator(B, U.shape[0], "B", hermitian_tol)
    work = resolve_dtype(dtype, U, W, Bop)
    rtol = rank_rtol
    QU = b_orthonormalize(U, Bop, rank_rtol=rtol, dtype=work, hermitian_tol=hermitian_tol)
    QW = b_orthonormalize(W, Bop, rank_rtol=rtol, dtype=work, hermitian_tol=hermitian_tol)
    p, q = QU.rank, QW.rank
    M = QU.basis.conj().T @ QW.b_basis
    _, cos, _ = np.linalg.svd(M, full_matrices=False)
    tol = max(1e-12, 1e2 * roundoff(work))
    if cos.size and (cos[0] > 1.0 + tol or cos[-1] < -tol):
        raise NumericalError(
            f"cosine of a principal angle is outside [0, 1] by more than {tol:.1e} "
            f"(range [{cos[-1]:.6f}, {cos[0]:.6f}]). Check that B is Hermitian positive definite "
            "and that both bases are valid"
        )
    cos = np.clip(cos.real, 0.0, 1.0)
    shared = min(p, q)
    # Project one basis onto the other space. The B-norms of the singular
    # directions of the projection residual are the sines of all angles
    # between the two spaces. They are read from the residual as a whole
    # and not column by column, because the pairing of left and right
    # singular vectors of the cross-Gram matrix is not resolved once two
    # cosines differ by less than the roundoff.
    if p <= q:
        R = QU.basis - QW.basis @ M.conj().T
    else:
        R = QW.basis - QU.basis @ M
    BR = Bop.cast(work).apply(R)
    sin2, vectors = np.linalg.eigh(R.conj().T @ BR)
    # A Gram matrix has an absolute error of roundoff times its norm, which
    # leaves sines below sqrt(roundoff) meaningless whenever the residual
    # also contains directions of size one. Those are recomputed from the
    # residual restricted to them, where the same error is relative.
    if sin2.size:
        small = sin2 < 1e2 * np.sqrt(roundoff(work)) * sin2[-1]
        if small.any() and not small.all():
            Rs = R @ vectors[:, small]
            sin2[small] = _eigvalsh(Rs.conj().T @ Bop.cast(work).apply(Rs))
    sin = np.sqrt(np.clip(sin2[:shared].real, 0.0, None))
    angles = np.empty(max(p, q), dtype=np.float64)
    angles[:shared] = np.arctan2(sin, cos[:shared])
    angles[shared:] = np.pi / 2
    return PrincipalAngles(
        angles=angles,
        cosines=cos,
        sines=sin,
        left_rank=p,
        right_rank=q,
    )


__all__ = [
    "BOrthonormalBasis",
    "GramAnalysis",
    "PrincipalAngles",
    "b_norm",
    "b_orthogonality_error",
    "b_orthonormalize",
    "effective_rank",
    "gram",
    "gram_analysis",
    "orthonormalize",
    "principal_angles",
]
