from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.linalg import eigh

from lrrkit import (
    analyze_conditioning,
    analyze_representation,
    analyze_ritz_pairs,
    b_orthonormalize,
    rayleigh_ritz,
)
from lrrkit.benchmarks import weighted_laplacian_2d
from tests.conftest import random_generalized


def test_conditioning_of_a_well_behaved_basis():
    A, B = random_generalized(20, seed=51)
    rng = np.random.default_rng(52)
    Q = b_orthonormalize(rng.standard_normal((20, 5)), B)
    report = analyze_conditioning(Q.basis, B)
    assert not report.rank_deficient and not report.ill_conditioned and report.positive_semidefinite
    assert report.b_orthogonality_error < 1e-12
    assert "Conditioning diagnostics" in report.summary()
    # A Euclidean-orthonormal basis is not B-orthonormal, and the report says so.
    euclidean = analyze_conditioning(np.linalg.qr(rng.standard_normal((20, 5)))[0], B)
    assert euclidean.b_orthogonality_error > 1.0


def test_column_scaling_and_near_dependence_are_distinguished():
    rng = np.random.default_rng(53)
    Q = np.linalg.qr(rng.standard_normal((20, 5)))[0]
    scaled = analyze_conditioning(Q * 10.0 ** np.arange(5), None)
    assert scaled.gram_condition_number > 1e3
    assert scaled.normalized_condition_number == pytest.approx(1.0, abs=1e-10)
    assert not scaled.ill_conditioned
    # A column that is almost a copy of another one. The small eigenvalue of
    # the normalised Gram matrix is about eps**2 / 2 for a offset of eps.
    ill = analyze_conditioning(np.hstack([Q[:, :4], Q[:, [0]] + 1e-4 * Q[:, [4]]]), None)
    assert ill.rank == 5 and not ill.rank_deficient and ill.ill_conditioned
    assert 1e8 < ill.normalized_condition_number < 1e10
    dependent = analyze_conditioning(np.hstack([Q[:, :4], Q[:, [0]] + 1e-6 * Q[:, [4]]]), None)
    assert dependent.rank == 4 and dependent.rank_deficient
    assert dependent.ill_conditioned is False
    np.testing.assert_allclose(dependent.normalized_gram_eigenvalues[0], 0.0, atol=1e-12)
    indefinite = analyze_conditioning(np.eye(2), np.diag([1.0, -1.0]))
    assert not indefinite.positive_semidefinite
    assert indefinite.gram_condition_number == np.inf
    with pytest.raises(ValueError):
        analyze_conditioning(Q, condition_threshold=0.0)


def test_representation_report():
    A, B = random_generalized(24, seed=54)
    values, vectors = eigh(A, B)
    target = vectors[:, :4]
    exact = analyze_representation(vectors[:, :8], target, B)
    assert exact.max_sin_theta < 1e-12
    assert exact.target_coverage == pytest.approx(1.0, abs=1e-12)
    assert exact.trial_rank == 8 and exact.target_rank == 4
    assert exact.angles.shape == (8,)
    # Only half of the target space is in the trial space.
    half = analyze_representation(vectors[:, [0, 1, 8, 9]], target, B)
    assert half.max_sin_theta == pytest.approx(1.0, abs=1e-12)
    assert half.target_coverage == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(np.sort(half.sines)[-2:], [1.0, 1.0], atol=1e-12)
    # A basis transformation of the target changes nothing.
    rng = np.random.default_rng(55)
    rotated = analyze_representation(
        vectors[:, [0, 1, 8, 9]], target @ (rng.standard_normal((4, 4)) + 4 * np.eye(4)), B
    )
    np.testing.assert_allclose(rotated.angles, half.angles, atol=1e-10)
    assert "Representation diagnostics" in half.summary()


def test_residuals_of_exact_pairs_and_of_perturbed_pairs():
    A, B = random_generalized(30, seed=56)
    values, vectors = eigh(A, B, subset_by_index=[0, 4])
    rng = np.random.default_rng(57)
    basis = np.hstack([vectors, rng.standard_normal((30, 4))])
    exact = analyze_ritz_pairs(A, B, values, vectors, basis)
    assert exact.max_relative_residual < 1e-12
    assert exact.galerkin_defects.max() < 1e-12
    assert exact.reduced_relative_residuals.max() < 1e-12
    assert exact.rayleigh_quotient_deviations.max() < 1e-12
    assert exact.b_orthogonality_error < 1e-12 and exact.normalization_error < 1e-12
    # The B^{-1} energy residual equals its definition.
    R = A @ vectors - (B @ vectors) * values
    energy = np.sqrt(np.real(np.einsum("ij,ij->j", R.conj(), np.linalg.solve(B, R))))
    expected = energy / (
        np.abs(values) * np.sqrt(np.real(np.einsum("ij,ij->j", vectors.conj(), B @ vectors)))
    )
    np.testing.assert_allclose(exact.relative_residuals_b, expected, rtol=1e-10)

    noisy = vectors + 0.05 * rng.standard_normal(vectors.shape)
    perturbed = analyze_ritz_pairs(A, B, values, noisy, basis)
    assert perturbed.max_relative_residual > 1e-3
    assert perturbed.galerkin_defects.max() > 1e-3
    assert perturbed.normalization_error > 1e-4
    assert "A small residual" in perturbed.summary()
    assert str(perturbed) == perturbed.summary()


def test_galerkin_defect_separates_residual_components():
    A, B = random_generalized(30, seed=58)
    values, vectors = eigh(A, B, subset_by_index=[0, 3])
    rng = np.random.default_rng(59)
    # An exact eigenpair has no residual at all, so no residual component can
    # lie in any trial space, whether or not the vector belongs to it.
    basis = rng.standard_normal((30, 6))
    exact = analyze_ritz_pairs(A, B, values, vectors, basis)
    np.testing.assert_allclose(exact.galerkin_defects, 0.0, atol=1e-12)
    assert exact.max_relative_residual < 1e-12
    # A perturbed vector has a residual. Its component in the trial space is
    # reported by the Galerkin defect and never exceeds the whole residual.
    noisy = vectors + 0.05 * rng.standard_normal(vectors.shape)
    report = analyze_ritz_pairs(A, B, values, noisy, np.hstack([vectors, basis]))
    assert np.all(report.galerkin_defects <= report.relative_residuals + 1e-12)
    # Ritz pairs of a trial space: the whole residual is orthogonal to it.
    result = rayleigh_ritz(A, B, basis, 4)
    ritz = analyze_ritz_pairs(A, B, result.eigenvalues, result.eigenvectors, basis)
    assert ritz.galerkin_defects.max() < 1e-12
    assert ritz.reduced_relative_residuals.max() < 1e-12
    without_basis = analyze_ritz_pairs(A, B, result.eigenvalues, result.eigenvectors)
    assert without_basis.galerkin_defects is None
    assert without_basis.reduced_relative_residuals is None
    assert "not available" in without_basis.summary()


def test_zero_eigenvalue_and_sparse_mass():
    A = np.diag(np.arange(10, dtype=float))
    values, vectors = A.diagonal()[:3].copy(), np.eye(10)[:, :3]
    assert values[0] == 0.0
    report = analyze_ritz_pairs(A, None, values, vectors)
    assert np.all(np.isfinite(report.relative_residuals))
    np.testing.assert_allclose(report.relative_residuals, 0.0, atol=1e-15)
    np.testing.assert_allclose(report.relative_residuals_b, 0.0, atol=1e-15)
    problem = weighted_laplacian_2d(10, 10)
    rng = np.random.default_rng(60)
    result = rayleigh_ritz(problem.A, problem.B, rng.standard_normal((problem.size, 10)), 4)
    sparse = analyze_ritz_pairs(
        problem.A, sp.diags(problem.B), result.eigenvalues, result.eigenvectors
    )
    assert sparse.relative_residuals_b is None
    with_solver = analyze_ritz_pairs(
        problem.A,
        sp.diags(problem.B),
        result.eigenvalues,
        result.eigenvectors,
        solve_b=lambda X: X / problem.B[:, None],
    )
    dense = analyze_ritz_pairs(problem.A, problem.B, result.eigenvalues, result.eigenvectors)
    np.testing.assert_allclose(
        with_solver.relative_residuals_b, dense.relative_residuals_b, rtol=1e-10
    )


def test_input_checks():
    A, B = random_generalized(10, seed=61)
    U = np.eye(10)[:, :3]
    with pytest.raises(ValueError, match="eigenvalues"):
        analyze_ritz_pairs(A, B, np.ones(2), U)
    with pytest.raises(ValueError, match="one-dimensional"):
        analyze_ritz_pairs(A, B, np.ones((1, 3)), U)
    with pytest.raises(ValueError, match="real"):
        analyze_ritz_pairs(A, B, np.ones(3, dtype=complex), U)
    with pytest.raises(ValueError, match="NaN"):
        analyze_ritz_pairs(A, B, np.array([1.0, np.nan, 2.0]), U)
    with pytest.raises(ValueError):
        analyze_ritz_pairs(A, B, np.ones(3), np.full((10, 3), np.nan))
