"""Regression cases for behaviours that a plain implementation gets silently wrong.

Each test pins a decision that lrrkit makes explicitly: where the rank
threshold acts, what a regularised mass matrix must do, how small angles
are computed.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import eigh

from lrrkit import (
    NotHermitianError,
    NotPositiveDefiniteError,
    NumericalError,
    analyze_ritz_pairs,
    b_orthonormalize,
    gram_analysis,
    principal_angles,
    rayleigh_ritz,
)
from lrrkit.benchmarks import weighted_laplacian_2d
from tests.conftest import random_generalized, reference_cosines


def correlated_pair(c: float) -> np.ndarray:
    """Two unit columns with correlation ``c``."""
    return np.array([[1.0, c], [0.0, np.sqrt(1.0 - c * c)]])


def test_rank_threshold_is_interpretable_in_gram_eigenvalues():
    # Two unit columns with correlation c have Gram eigenvalues 1 + c and 1 - c,
    # so a threshold of 1e-8 on the normalised Gram matrix separates them.
    for c, rank in ((1.0 - 1e-8, 1), (1.0 - 4e-8, 2)):
        Q = b_orthonormalize(correlated_pair(c), None, rank_rtol=1e-8)
        assert Q.rank == rank
        eigenvalues = np.linalg.eigvalsh(correlated_pair(c).T @ correlated_pair(c))
        # The comparison itself is exact; only the eigenvalues carry roundoff.
        assert bool(eigenvalues[0] >= 1e-8 * eigenvalues[-1]) is (rank == 2)


def test_zero_columns_do_not_change_the_result():
    A, B = random_generalized(30, seed=101)
    rng = np.random.default_rng(102)
    V = rng.standard_normal((30, 8))
    padded = np.hstack([np.zeros((30, 2)), V, np.zeros((30, 1))])
    reference = rayleigh_ritz(A, B, V, 4)
    result = rayleigh_ritz(A, B, padded, 4)
    assert result.basis.zero_norm_columns == 3
    np.testing.assert_allclose(result.eigenvalues, reference.eigenvalues, rtol=1e-12)
    assert np.all(np.diff(result.basis.gram_eigenvalues) >= 0)


def test_result_depends_on_the_retained_space_only():
    A, B = random_generalized(40, seed=103)
    rng = np.random.default_rng(104)
    V = rng.standard_normal((40, 9))
    reference = rayleigh_ritz(A, B, V, 6)
    dependent = np.hstack([V, V[:, [0]] + 1e-3 * V[:, [1]], V[:, [2]] + V[:, [3]]])
    result = rayleigh_ritz(A, B, dependent, 6)
    assert result.basis.rank == 9 and result.basis.truncated
    np.testing.assert_allclose(result.eigenvalues, reference.eigenvalues, rtol=1e-10)
    report = analyze_ritz_pairs(A, B, result.eigenvalues, result.eigenvectors, dependent)
    assert report.galerkin_defects.max() < 1e-12
    # The B^{-1} residual is the natural norm of the generalised problem.
    assert report.relative_residuals_b is not None
    assert np.all(report.relative_residuals_b >= 0.0)


def test_lowdin_orthonormalisation_holds_for_badly_scaled_columns():
    A, B = random_generalized(40, seed=105)
    rng = np.random.default_rng(106)
    V = rng.standard_normal((40, 12)) @ np.diag(10.0 ** rng.uniform(-5, 5, 12))
    Q = b_orthonormalize(V, B)
    assert Q.rank == 12
    np.testing.assert_allclose(Q.basis.conj().T @ B @ Q.basis, np.eye(12), atol=1e-12)
    assert Q.b_orthogonality_error < 1e-12
    assert gram_analysis(V, B).normalized_condition_number < 100.0


@pytest.mark.parametrize("seed", [107, 108])
def test_principal_angles_match_an_independent_reference(seed):
    A, B = random_generalized(36, seed=seed)
    rng = np.random.default_rng(seed + 100)
    left = rng.standard_normal((36, 6))
    right = rng.standard_normal((36, 4)) @ rng.standard_normal((4, 4))
    result = principal_angles(left, right, B)
    expected = reference_cosines(left, right, B)
    np.testing.assert_allclose(result.cosines, expected, atol=1e-12)
    np.testing.assert_allclose(result.angles[:4], np.arccos(np.clip(expected, 0.0, 1.0)), atol=1e-7)
    # The larger space has two directions the smaller one cannot contain.
    np.testing.assert_allclose(result.angles[4:], np.pi / 2, atol=0.0)


def test_grassmann_distance_agrees_with_orthogonal_procrustes():
    # min_R ||Q_left R - Q_right||_F^2 = 4 * sum_i sin^2(theta_i / 2).
    rng = np.random.default_rng(109)
    Q_left = np.linalg.qr(rng.standard_normal((30, 5)))[0]
    Q_right = np.linalg.qr(rng.standard_normal((30, 5)))[0]
    angles = principal_angles(Q_left, Q_right).angles
    X, _, Yh = np.linalg.svd(Q_left.conj().T @ Q_right)
    rotation = X @ Yh
    procrustes = np.linalg.norm(Q_left @ rotation - Q_right) ** 2
    assert procrustes == pytest.approx(
        4.0 * np.sum(np.sin(angles / 2.0) ** 2), rel=1e-10, abs=1e-12
    )


def test_small_angles_survive_single_precision():
    # sqrt(1 - cos^2) is meaningless once cos rounds to one in float32.
    rng = np.random.default_rng(110)
    U = rng.standard_normal((200, 6)).astype(np.float32)
    same = (U @ (np.eye(6) + 1e-4 * rng.standard_normal((6, 6)))).astype(np.float32)
    result = principal_angles(U, same, None, dtype=np.float32)
    exact = principal_angles(U.astype(np.float64), same.astype(np.float64))
    assert result.sines.shape == exact.sines.shape
    np.testing.assert_allclose(result.sines, np.clip(exact.sines, 0.0, None), atol=2e-6)
    assert np.all(np.diff(result.angles) >= 0)


def test_indefinite_mass_is_rejected_instead_of_regularised():
    A = np.diag([2.0, 1.0])
    B = np.diag([1.0, -1.0])
    with pytest.raises(NotPositiveDefiniteError):
        rayleigh_ritz(A, B, np.eye(2), 1)
    assert not gram_analysis(np.eye(2), B).positive_semidefinite
    with pytest.raises(NotPositiveDefiniteError):
        b_orthonormalize(np.eye(2), B)
    # A zero eigenvalue of the mass on the trial space removes that direction.
    dropped = b_orthonormalize(np.eye(2), np.diag([1.0, 0.0]))
    assert dropped.rank == 1 and dropped.zero_norm_columns == 1
    with pytest.raises(NumericalError):
        principal_angles(np.array([[1.0], [0.0]]), np.array([[1.0], [1e-3]]), B)


def test_canonical_residuals_on_a_weighted_laplacian():
    # The B^{-1} relative residual of Ritz pairs is at roundoff level relative
    # to the operator scale.
    problem = weighted_laplacian_2d(24, 24, seed=111)
    rng = np.random.default_rng(112)
    A = problem.A.toarray()
    values, vectors = eigh(A, np.diag(problem.B))
    basis = np.hstack([vectors[:, :5], rng.standard_normal((problem.size, 40))])
    result = rayleigh_ritz(A, problem.B, basis, 8)
    np.testing.assert_allclose(result.eigenvalues[:5], values[:5], rtol=1e-11)
    report = analyze_ritz_pairs(A, problem.B, result.eigenvalues, result.eigenvectors, basis)
    assert report.galerkin_defects.max() < 1e-13
    np.testing.assert_allclose(report.relative_residuals[:5], 0.0, atol=1e-11)
    assert np.all(result.eigenvalues >= values[:8] - 1e-9 * np.abs(values[:8]))


def test_non_hermitian_callable_operators_are_rejected():
    rng = np.random.default_rng(113)
    n = 12
    B = np.diag(np.linspace(0.5, 2.0, n))
    V = rng.standard_normal((n, 5))
    skew = rng.standard_normal((n, n))
    skew = 1e-3 * (skew - skew.T) / 2
    with pytest.raises(NotHermitianError):
        rayleigh_ritz(lambda X: (np.diag(np.linspace(1.0, 3.0, n)) + skew) @ X, B, V, 3)
    with pytest.raises(NotHermitianError):
        rayleigh_ritz(np.diag(np.linspace(1.0, 3.0, n)), lambda X: (B + skew) @ X, V, 3)
    hermitian_part = np.diag(np.linspace(1.0, 3.0, n))
    reference = rayleigh_ritz(hermitian_part, B, V, 3)
    callable_result = rayleigh_ritz(lambda X: hermitian_part @ X, lambda X: B @ X, V, 3)
    np.testing.assert_allclose(callable_result.eigenvalues, reference.eigenvalues, rtol=1e-12)


def test_slightly_indefinite_mass_is_rejected():
    # B = diag(1, -1e-11) is indefinite although the negative entry is small.
    B = np.diag([1.0, -1e-11])
    V = np.array([[1.0, 1.0], [1.0, -1.0]])
    with pytest.raises(NotPositiveDefiniteError):
        b_orthonormalize(V, B)
    assert not gram_analysis(V, B).positive_semidefinite


def test_zero_norm_columns_follow_the_rank_threshold():
    B = np.diag([1.0, 1e-13, 1.0])
    dropped = b_orthonormalize(np.eye(3), B)
    assert dropped.rank == 2 and dropped.zero_norm_columns == 1
    kept = b_orthonormalize(np.eye(3), B, rank_rtol=1e-28)
    assert kept.rank == 3 and kept.zero_norm_columns == 0
