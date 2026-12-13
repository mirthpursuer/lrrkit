"""Rayleigh--Ritz solvers for Hermitian eigenvalue problems."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import DTypeLike
from scipy.linalg import solve_triangular

from lrrkit._arrays import freeze_arrays
from lrrkit._operators import (
    Array,
    OperatorLike,
    as_matrix,
    as_operator,
    check_projected_hermitian,
    resolve_dtype,
    symmetrize,
)
from lrrkit.exceptions import (
    IllConditionedError,
    InsufficientTrialSpaceError,
    InvalidInputError,
    NumericalError,
)
from lrrkit.subspace import BOrthonormalBasis, b_orthonormalize


@dataclass(frozen=True)
class RitzResult:
    """Ritz pairs of ``A x = lambda B x`` restricted to a trial space.

    Attributes
    ----------
    eigenvalues
        The ``k`` requested Ritz values, in ascending order.
    eigenvectors
        Ritz vectors of shape ``(n, k)``, orthonormal in the ``B`` inner
        product, stored as columns.
    b_eigenvectors
        ``B @ eigenvectors``.
    coefficients
        Coordinates of the Ritz vectors in :attr:`basis`, shape ``(rank, k)``.
    basis
        The ``B``-orthonormal basis of the retained trial space.
    reduced_a, reduced_b
        Projected operators ``Q^H A Q`` and ``Q^H B Q`` on that basis, of
        shape ``(rank, rank)``. ``reduced_b`` equals the identity up to
        roundoff.
    k
        Number of Ritz pairs.
    dtype
        Floating type of all returned arrays.

    Notes
    -----
    With ``Q`` ``B``-orthonormal, the Ritz pairs solve the reduced problem
    ``reduced_a c = lambda reduced_b c`` and ``eigenvectors = basis @ coefficients``.
    A Ritz vector is an exact eigenvector of ``A`` only if the true
    eigenvector lies in the trial space; use
    :func:`lrrkit.diagnostics.analyze_ritz_pairs` to measure how far it is.
    """

    eigenvalues: Array
    eigenvectors: Array
    b_eigenvectors: Array
    coefficients: Array
    basis: BOrthonormalBasis
    reduced_a: Array
    reduced_b: Array
    k: int
    dtype: np.dtype[Any]

    def __post_init__(self) -> None:
        freeze_arrays(self)

    @property
    def rank(self) -> int:
        """Numerical rank of the retained trial space."""
        return self.basis.rank

    @property
    def condition_number(self) -> float:
        """Condition number of the column-normalised ``B``-Gram matrix."""
        return self.basis.condition_number

    @property
    def b_orthogonality_error(self) -> float:
        """``||U^H B U - I||_F / sqrt(k)`` of the Ritz vectors."""
        eye = np.eye(self.k, dtype=self.dtype)
        return float(
            np.linalg.norm(self.eigenvectors.conj().T @ self.b_eigenvectors - eye) / np.sqrt(self.k)
        )


def _validate_k(k: Any) -> int:
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise InvalidInputError(f"k must be an integer, got {k!r}")
    if k < 1:
        raise InvalidInputError(f"k must be at least 1, got {k}")
    return int(k)


def rayleigh_ritz(
    A: OperatorLike,
    B: OperatorLike | None,
    basis: Any,
    k: int,
    *,
    which: str = "smallest",
    rank_rtol: float | None = None,
    dtype: DTypeLike | None = None,
    hermitian_tol: float | None = None,
) -> RitzResult:
    """Compute the ``k`` smallest (or largest) Ritz pairs of ``A x = lambda B x``.

    ``A`` must be Hermitian and ``B`` Hermitian positive definite on the
    trial space. Given a trial basis ``V`` with ``n`` rows, the routine
    ``B``-orthonormalises the numerically independent part of ``V`` to
    ``Q``, forms ``A_r = Q^H A Q`` and ``B_r = Q^H B Q``, solves the reduced
    problem through a Cholesky factorisation of ``B_r``, and returns
    ``u = Q c``. No inverse of ``A`` or ``B`` is formed.
    A callable ``A`` or ``B`` is checked for Hermiticity through its projection
    ``Q^H M Q``.

    Parameters
    ----------
    A
        Hermitian operator as a dense array, a diagonal, a matrix-like
        object, or a callable ``A(X)`` returning ``A @ X``.
    B
        Hermitian positive definite mass operator in the same forms, or
        ``None`` for the standard problem ``A x = lambda x``.
    basis
        Trial basis of shape ``(n, m)`` with ``m >= k``, not necessarily
        orthogonal or of full rank. A :class:`BOrthonormalBasis` from a
        previous call is accepted as is: ``rank_rtol`` is then ignored, and
        the working dtype must equal the dtype of that basis.
    k
        Number of Ritz pairs; must satisfy ``1 <= k <= m``.
    which
        ``'smallest'`` (default) or ``'largest'`` Ritz values. The result is
        always in ascending order.
    rank_rtol, dtype, hermitian_tol
        See :func:`lrrkit.subspace.b_orthonormalize`.

    Returns
    -------
    RitzResult

    Raises
    ------
    InsufficientTrialSpaceError
        If the basis has fewer than ``k`` columns or its numerical rank is
        below ``k``. The solver then returns nothing instead of silently
        padding the result.
    NotHermitianError, NotPositiveDefiniteError, InvalidInputError
        If an input violates the assumptions above.
    IllConditionedError
        If the projected mass matrix has no Cholesky factorisation.
    NumericalError
        If the reduced eigensolver does not converge.

    Notes
    -----
    Each Ritz value is the Rayleigh quotient of its Ritz vector, and for a
    ``B``-orthonormal basis the Ritz values interlace the true eigenvalues
    from above: the ``i``-th smallest Ritz value is at least the ``i``-th
    smallest eigenvalue.
    """
    if which not in ("smallest", "largest"):
        raise InvalidInputError(f"which must be 'smallest' or 'largest', got {which!r}")
    k = _validate_k(k)
    reused = isinstance(basis, BOrthonormalBasis)
    if reused:
        Q = basis
        n = Q.basis.shape[0]
        V_for_dtype = Q.basis
    else:
        V = as_matrix(basis, "basis")
        if V.shape[1] < k:
            raise InsufficientTrialSpaceError(
                V.shape[1], k, f"the basis has only {V.shape[1]} column(s)"
            )
        n = V.shape[0]
        V_for_dtype = V
    Aop = as_operator(A, n, "A", hermitian_tol)
    Bop = as_operator(B, n, "B", hermitian_tol)
    work = resolve_dtype(dtype, V_for_dtype, Aop, Bop)
    if reused and work != Q.basis.dtype:
        raise InvalidInputError(
            "a BOrthonormalBasis is reused as is, but its dtype "
            f"{Q.basis.dtype} differs from the working dtype {work} implied by dtype, A, and B; "
            "orthonormalise the basis again in that dtype instead"
        )
    Aop = Aop.cast(work)
    Bop = Bop.cast(work)
    if not reused:
        Q = b_orthonormalize(V, Bop, rank_rtol=rank_rtol, dtype=work, hermitian_tol=hermitian_tol)
    if Q.rank < k:
        raise InsufficientTrialSpaceError(
            Q.rank,
            k,
            "directions below the rank threshold were removed; see basis.gram_eigenvalues",
        )
    AQ = Aop.apply(Q.basis)
    A_r = Q.basis.conj().T @ AQ
    B_r = Q.basis.conj().T @ Q.b_basis
    if not Aop.hermitian_checked:
        check_projected_hermitian(A_r, "A", work, hermitian_tol, Q.condition_number)
    if not Bop.hermitian_checked:
        check_projected_hermitian(B_r, "B", work, hermitian_tol, Q.condition_number)
    A_r = symmetrize(A_r)
    B_r = symmetrize(B_r)
    try:
        L = np.linalg.cholesky(B_r)
    except np.linalg.LinAlgError as exc:
        raise IllConditionedError(
            "the projected mass matrix Q^H B Q has no Cholesky factorisation; the trial basis is "
            f"too ill-conditioned (normalised Gram condition number {Q.condition_number:.3e}). "
            "Use a better conditioned basis or a larger rank_rtol",
            Q.condition_number,
        ) from exc
    # Standard form C = L^{-1} A_r L^{-H}, where B_r = L L^H.
    Y = solve_triangular(L, A_r, lower=True)
    C = symmetrize(solve_triangular(L, Y.conj().T, lower=True).conj().T)
    try:
        theta, Z = np.linalg.eigh(C)
    except np.linalg.LinAlgError as exc:
        raise NumericalError(f"the reduced eigenproblem did not converge: {exc}") from exc
    if which == "smallest":
        selection = slice(0, k)
    else:
        selection = slice(Q.rank - k, Q.rank)
    eigenvalues = theta[selection]
    coefficients = solve_triangular(L.conj().T, Z[:, selection], lower=False)
    U = Q.basis @ coefficients
    return RitzResult(
        eigenvalues=eigenvalues,
        eigenvectors=U,
        b_eigenvectors=Bop.apply(U),
        coefficients=coefficients,
        basis=Q,
        reduced_a=A_r,
        reduced_b=B_r,
        k=k,
        dtype=work,
    )
