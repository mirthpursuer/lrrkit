from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.linalg import eigh

from lrrkit import (
    IllConditionedError,
    InsufficientTrialSpaceError,
    NumericalError,
    b_orthonormalize,
    rayleigh_ritz,
)
from lrrkit.benchmarks import laplacian_2d, laplacian_2d_eigenpairs, weighted_laplacian_2d
from tests.conftest import random_generalized


def test_full_space_recovers_reference_pairs():
    A, B = random_generalized(40, seed=21)
    values, vectors = eigh(A, B)
    result = rayleigh_ritz(A, B, np.eye(40), 6)
    np.testing.assert_allclose(result.eigenvalues, values[:6], rtol=1e-12, atol=1e-12)
    # Eigenvectors of close eigenvalues are not unique; compare subspaces.
    overlap = np.abs(vectors[:, :6].conj().T @ B @ result.eigenvectors)
    np.testing.assert_allclose(overlap, np.eye(6), atol=1e-8)
    assert result.b_orthogonality_error < 1e-12
    assert result.basis.rank == 40


@pytest.mark.parametrize("complex", [False, True])
def test_subspace_containing_the_eigenvectors_is_exact(complex):
    A, B = random_generalized(30, seed=22, complex=complex)
    k = 4
    values, vectors = eigh(A, B, subset_by_index=[0, k - 1])
    rng = np.random.default_rng(23)
    V = np.hstack(
        [
            vectors,
            rng.standard_normal((30, 5)) + (1j * rng.standard_normal((30, 5)) if complex else 0),
        ]
    )
    result = rayleigh_ritz(A, B, V, k)
    np.testing.assert_allclose(result.eigenvalues, values, rtol=1e-11, atol=1e-11)
    assert result.eigenvectors.dtype == (np.complex128 if complex else np.float64)
    # Ritz vectors are eigenvectors: residual and B-orthogonality.
    residual = A @ result.eigenvectors - (B @ result.eigenvectors) * result.eigenvalues
    assert np.linalg.norm(residual) < 1e-10 * np.linalg.norm(A @ result.eigenvectors)


def test_ritz_values_interlace_from_above():
    A, B = random_generalized(50, seed=24)
    values = eigh(A, B, eigvals_only=True)
    rng = np.random.default_rng(25)
    V = rng.standard_normal((50, 12))
    result = rayleigh_ritz(A, B, V, 8)
    assert np.all(result.eigenvalues >= values[:8] - 1e-10 * np.abs(values[:8]))
    # Adding directions can only lower each Ritz value.
    bigger = rayleigh_ritz(A, B, np.hstack([V, rng.standard_normal((50, 6))]), 8)
    assert np.all(bigger.eigenvalues <= result.eigenvalues + 1e-10 * np.abs(result.eigenvalues))


def test_result_is_invariant_under_a_change_of_basis():
    A, B = random_generalized(24, seed=26)
    rng = np.random.default_rng(27)
    V = rng.standard_normal((24, 7))
    reference = rayleigh_ritz(A, B, V, 3)
    rotation = rng.standard_normal((7, 7)) + 7 * np.eye(7)
    for other in (
        V @ rotation,
        V @ np.diag(10.0 ** rng.uniform(-5, 5, 7)),
        np.hstack([V, V[:, :2]]),
    ):
        result = rayleigh_ritz(A, B, other, 3)
        np.testing.assert_allclose(
            result.eigenvalues, reference.eigenvalues, rtol=1e-10, atol=1e-10
        )
        # Ritz vectors of distinct Ritz values are unique up to a sign.
        np.testing.assert_allclose(
            np.abs(result.eigenvectors.conj().T @ B @ reference.eigenvectors), np.eye(3), atol=1e-8
        )


def test_largest_and_standard_problem():
    A, B = random_generalized(20, seed=28)
    values = eigh(A, B, eigvals_only=True)
    V = np.eye(20)[:, ::-1]
    largest = rayleigh_ritz(A, B, V, 3, which="largest")
    np.testing.assert_allclose(largest.eigenvalues, values[-3:], rtol=1e-12)
    assert np.all(np.diff(largest.eigenvalues) >= 0)
    standard = rayleigh_ritz(A, None, V, 3)
    np.testing.assert_allclose(standard.eigenvalues, eigh(A, eigvals_only=True)[:3], rtol=1e-12)
    # A precomputed orthonormal basis is accepted unchanged.
    Q = b_orthonormalize(V, B)
    reused = rayleigh_ritz(A, B, Q, 3)
    np.testing.assert_allclose(reused.eigenvalues, values[:3], rtol=1e-12)
    assert reused.basis is Q


def test_matrix_free_and_sparse_operators():
    problem = laplacian_2d(6, 5)
    n = problem.A.shape[0]

    def apply_laplacian(X):
        field = X.reshape(6, 5, -1)
        out = np.zeros_like(field)
        for axis, cells in ((0, 6), (1, 5)):
            left = np.zeros_like(field)
            right = np.zeros_like(field)
            if axis == 0:
                left[1:], right[:-1] = field[:-1], field[1:]
            else:
                left[:, 1:], right[:, :-1] = field[:, :-1], field[:, 1:]
            out += (2.0 * field - left - right) * (cells + 1) ** 2
        return out.reshape(n, -1)

    values, vectors = laplacian_2d_eigenpairs(5, 6, 5)
    rng = np.random.default_rng(29)
    V = np.hstack([vectors[:, :3], rng.standard_normal((n, 8))])
    sparse = rayleigh_ritz(problem.A, None, V, 4)
    matrix_free = rayleigh_ritz(apply_laplacian, None, V, 4)
    np.testing.assert_allclose(matrix_free.eigenvalues, sparse.eigenvalues, rtol=1e-12)
    # Three eigenvectors lie in the trial space; the fourth pair is only a
    # Ritz pair and its value lies above the fourth eigenvalue.
    np.testing.assert_allclose(sparse.eigenvalues[:3], values[:3], rtol=1e-12)
    assert sparse.eigenvalues[3] > values[3]
    assert matrix_free.rank == 11


def test_insufficient_trial_space_is_reported():
    A, B = random_generalized(10, seed=30)
    rng = np.random.default_rng(31)
    V = rng.standard_normal((10, 4))
    with pytest.raises(InsufficientTrialSpaceError) as info:
        rayleigh_ritz(A, B, V, 5)
    assert (info.value.rank, info.value.required) == (4, 5)
    dependent = np.hstack([V[:, [0]], V[:, [0]] + 1e-12 * V[:, [1]], V[:, [2]]])
    with pytest.raises(InsufficientTrialSpaceError) as info:
        rayleigh_ritz(A, B, dependent, 3, rank_rtol=1e-8)
    assert (info.value.rank, info.value.required) == (2, 3)


def test_solver_failures_map_to_distinct_exceptions(monkeypatch):
    A, B = random_generalized(10, seed=32)
    V = np.random.default_rng(33).standard_normal((10, 4))

    def failing(*args, **kwargs):
        raise np.linalg.LinAlgError("forced")

    real_cholesky, real_eigh = np.linalg.cholesky, np.linalg.eigh
    monkeypatch.setattr(np.linalg, "cholesky", failing)
    with pytest.raises(IllConditionedError):
        rayleigh_ritz(A, B, V, 2)
    monkeypatch.setattr(np.linalg, "cholesky", real_cholesky)
    monkeypatch.setattr(np.linalg, "eigh", failing)
    with pytest.raises(NumericalError, match="converge"):
        rayleigh_ritz(A, B, V, 2)
    monkeypatch.setattr(np.linalg, "eigh", real_eigh)


def test_single_precision_solve():
    problem = weighted_laplacian_2d(12, 12)
    A = sp.csr_matrix(problem.A).astype(np.float32)
    B = problem.B.astype(np.float32)
    rng = np.random.default_rng(34)
    V = rng.standard_normal((A.shape[0], 12)).astype(np.float32)
    single = rayleigh_ritz(A, B, V, 5, dtype=np.float32)
    double = rayleigh_ritz(problem.A, problem.B, V.astype(np.float64), 5)
    assert single.dtype == np.float32
    np.testing.assert_allclose(single.eigenvalues, double.eigenvalues, rtol=2e-5)
