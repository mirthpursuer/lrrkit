from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from lrrkit import InvalidInputError, NotHermitianError, b_norm, b_orthonormalize, rayleigh_ritz
from lrrkit._operators import resolve_dtype
from tests.conftest import random_generalized


def test_operator_forms_give_the_same_result():
    A, B = random_generalized(25, seed=3)
    n = A.shape[0]
    V = np.random.default_rng(1).standard_normal((n, 7))
    dense = rayleigh_ritz(A, B, V, 3)
    sparse = rayleigh_ritz(sp.csr_matrix(A), sp.csr_matrix(B), V, 3)
    callable_a = rayleigh_ritz(lambda X: A @ X, B, V, 3)
    diagonal_dense = rayleigh_ritz(A, np.diag(np.diag(B)), V, 3)
    diagonal = rayleigh_ritz(A, np.diag(B).copy(), V, 3)
    for reference, other in ((dense, sparse), (dense, callable_a), (diagonal_dense, diagonal)):
        np.testing.assert_allclose(other.eigenvalues, reference.eigenvalues, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            other.eigenvectors, reference.eigenvectors, rtol=1e-10, atol=1e-10
        )


def test_non_hermitian_operator_is_rejected_unless_tolerance_allows():
    A, B = random_generalized(12, seed=4)
    A[0, 1] += 1e-3
    V = np.random.default_rng(2).standard_normal((12, 5))
    with pytest.raises(NotHermitianError):
        rayleigh_ritz(A, B, V, 2)
    relaxed = rayleigh_ritz(A, B, V, 2, hermitian_tol=1e-2)
    assert relaxed.eigenvalues.shape == (2,)
    with pytest.raises(NotHermitianError):
        rayleigh_ritz(sp.csr_matrix(A), B, V, 2)


def test_input_validation():
    A, B = random_generalized(10, seed=5)
    rng = np.random.default_rng(6)
    V = rng.standard_normal((10, 4))
    with pytest.raises(InvalidInputError, match="at least 1"):
        rayleigh_ritz(A, B, V, 0)
    with pytest.raises(InvalidInputError, match="integer"):
        rayleigh_ritz(A, B, V, 1.5)
    with pytest.raises(InvalidInputError, match="integer"):
        rayleigh_ritz(A, B, V, True)
    with pytest.raises(InvalidInputError, match="which"):
        rayleigh_ritz(A, B, V, 2, which="middle")
    with pytest.raises(InvalidInputError, match="shape"):
        rayleigh_ritz(A[:9, :9], B, V, 2)
    with pytest.raises(InvalidInputError, match="shape"):
        rayleigh_ritz(A, B, V[:9, :], 2)
    with pytest.raises(InvalidInputError, match="two-dimensional"):
        rayleigh_ritz(A, B, V[:, 0], 2)
    with pytest.raises(InvalidInputError, match="NaN"):
        bad = V.copy()
        bad[0, 0] = np.nan
        rayleigh_ritz(A, B, bad, 2)
    with pytest.raises(InvalidInputError, match="non-numeric"):
        rayleigh_ritz(A.astype(object), B, V, 2)
    with pytest.raises(InvalidInputError, match="rank_rtol"):
        rayleigh_ritz(A, B, V, 2, rank_rtol=0.0)
    with pytest.raises(InvalidInputError, match="dtype"):
        rayleigh_ritz(A, B, V, 2, dtype=np.int64)
    with pytest.raises(InvalidInputError, match="NaN"):
        bad_a = A.astype(float).copy()
        bad_a[3, 3] = np.inf
        rayleigh_ritz(bad_a, B, V, 2)
    with pytest.raises(InvalidInputError, match="callable"):
        rayleigh_ritz("not an operator", B, V, 2)


def test_callable_output_is_validated():
    A, B = random_generalized(10, seed=7)
    V = np.random.default_rng(8).standard_normal((10, 4))
    with pytest.raises(InvalidInputError, match="returned an array of shape"):
        rayleigh_ritz(lambda X: X[:9, :], B, V, 2)
    with pytest.raises(InvalidInputError, match="NaN"):
        rayleigh_ritz(lambda X: np.full_like(X, np.nan), B, V, 2)


def test_dtype_policy():
    A, B = random_generalized(10, seed=9)
    V = np.random.default_rng(10).standard_normal((10, 4))
    assert resolve_dtype(None, V.astype(np.int64), A.astype(np.float32)) == np.dtype(np.float64)
    assert resolve_dtype(None, V.astype(np.float32), A, B) == np.dtype(np.float64)
    assert resolve_dtype(None, V.astype(np.float32), A.astype(np.float32)) == np.dtype(np.float32)
    assert resolve_dtype(None, V, A.astype(np.complex128)) == np.dtype(np.complex128)
    result = rayleigh_ritz(A, B, V, 2, dtype=np.float32)
    assert result.dtype == np.float32
    assert result.eigenvectors.dtype == np.float32


def test_b_norm_of_complex_columns():
    V = np.exp(1j * np.pi / 4) * np.eye(3)
    np.testing.assert_allclose(b_norm(V), np.ones(3), atol=1e-15)
    np.testing.assert_allclose(b_norm(V, np.diag([2.0, 3.0, 4.0])), np.sqrt([2, 3, 4]))


def test_reused_basis_rejects_a_mismatched_dtype():
    A, B = random_generalized(10, seed=11)
    rng = np.random.default_rng(12)
    Q = b_orthonormalize(rng.standard_normal((10, 4)), B)
    with pytest.raises(InvalidInputError):
        rayleigh_ritz(A, B, Q, 2, dtype=np.float32)
    arrays_read_only = all(
        not flags.writeable for flags in (Q.basis.flags, Q.b_basis.flags, Q.gram_eigenvalues.flags)
    )
    assert arrays_read_only
