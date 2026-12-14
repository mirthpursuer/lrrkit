"""End-to-end workflows on benchmark problems, as a user would run them."""

from __future__ import annotations

import numpy as np
import pytest

from lrrkit import (
    IllConditionedError,
    InsufficientTrialSpaceError,
    NotHermitianError,
    NumericalError,
    analyze_conditioning,
    analyze_representation,
    analyze_ritz_pairs,
    compare_precisions,
    rayleigh_ritz,
)
from lrrkit.benchmarks import (
    ParametricSchrodinger2D,
    helmholtz_2d,
    reference_eigenpairs,
    scalar_elasticity_2d,
    schrodinger_2d,
    weighted_laplacian_2d,
)

K = 6


def parametric_schrodinger():
    problem = ParametricSchrodinger2D(16, 16, [[0.3, 0.4], [0.7, 0.6]])
    return schrodinger_2d(16, 16, problem.potential([0.5, 0.0]))


@pytest.mark.parametrize(
    "problem",
    [
        weighted_laplacian_2d(16, 16, seed=1),
        helmholtz_2d(16, 16, seed=2),
        scalar_elasticity_2d(16, 16, seed=3),
        schrodinger_2d(16, 16, np.full((16, 16), 2.0)),
        parametric_schrodinger(),
    ],
    ids=["weighted-laplacian", "helmholtz", "scalar-elasticity", "schrodinger", "parametric"],
)
def test_rich_basis_recovers_the_reference_and_is_diagnosed(problem):
    values, vectors = reference_eigenpairs(problem.A, problem.B, K)
    rng = np.random.default_rng(0)
    basis = np.hstack([vectors[:, : K - 2], rng.standard_normal((problem.size, 14))])
    result = rayleigh_ritz(problem.A, problem.B, basis, K)
    # The first K-2 eigenvectors lie in the trial space, so their Ritz pairs
    # are exact; the remaining two are only approximated.
    np.testing.assert_allclose(result.eigenvalues[: K - 2], values[: K - 2], rtol=1e-9, atol=1e-11)
    assert np.all(result.eigenvalues[K - 2 :] >= values[K - 2 :] - 1e-8 * np.abs(values[K - 2 :]))

    report = analyze_ritz_pairs(
        problem.A, problem.B, result.eigenvalues, result.eigenvectors, basis
    )
    # The exact pairs have no residual. Every pair is a genuine Ritz pair of
    # the trial space, so its residual is orthogonal to that space.
    np.testing.assert_allclose(report.relative_residuals[: K - 2], 0.0, atol=1e-10)
    assert report.galerkin_defects.max() < 1e-11
    assert report.b_orthogonality_error < 1e-10
    assert report.relative_residuals_b is not None
    assert np.all(report.relative_residuals[K - 2 :] > 1e-3)

    representation = analyze_representation(basis, vectors, problem.B)
    # The trial space is larger than the target; its surplus directions do not count.
    assert representation.max_sin_theta == pytest.approx(np.sin(representation.angles[:K]).max())

    conditioning = analyze_conditioning(basis, problem.B)
    assert not conditioning.rank_deficient and not conditioning.ill_conditioned

    text = report.summary() + representation.summary() + conditioning.summary()
    assert "Galerkin defect" in text and "max sin(theta)" in text and "numerical rank" in text


def test_poor_basis_is_detected_by_every_level():
    problem = weighted_laplacian_2d(16, 16, seed=4)
    values, vectors = reference_eigenpairs(problem.A, problem.B, K)
    rng = np.random.default_rng(5)
    basis = rng.standard_normal((problem.size, 8))
    result = rayleigh_ritz(problem.A, problem.B, basis, K)
    # Compatibility is fine: these are genuine Ritz pairs of the trial space.
    report = analyze_ritz_pairs(
        problem.A, problem.B, result.eigenvalues, result.eigenvectors, basis
    )
    assert report.galerkin_defects.max() < 1e-10
    # Representation is not: the reference eigenspace is largely outside.
    representation = analyze_representation(basis, vectors, problem.B)
    assert representation.max_sin_theta > 0.5
    assert np.all(result.eigenvalues > values * 1.05)


def test_ill_conditioned_basis_is_reported_and_can_be_made_usable():
    problem = weighted_laplacian_2d(12, 12, seed=6)
    vectors = reference_eigenpairs(problem.A, problem.B, K)[1]
    # The last column is almost a copy of the second but one.
    basis = np.hstack([vectors[:, : K - 1], vectors[:, [K - 2]] + 1e-6 * vectors[:, [K - 1]]])
    report = analyze_conditioning(basis, problem.B)
    # The retained directions are well separated, so the basis is rank
    # deficient rather than ill conditioned; both are reported.
    assert report.rank_deficient and not report.ill_conditioned
    assert report.rank == K - 1
    with pytest.raises(InsufficientTrialSpaceError):
        rayleigh_ritz(problem.A, problem.B, basis, K)
    # Keeping the near-dependent direction is possible, but the user asks
    # for it explicitly through a smaller threshold. The nearly dependent
    # direction is then mostly noise, and the last Ritz value loses accuracy.
    result = rayleigh_ritz(problem.A, problem.B, basis, K, rank_rtol=1e-20)
    reference = reference_eigenpairs(problem.A, problem.B, K)[0]
    assert result.rank == K
    assert result.condition_number > 1e11
    # The near-dependent direction is still close to an eigenvector here, so
    # all K Ritz values stay accurate; this is not guaranteed in general.
    np.testing.assert_allclose(result.eigenvalues, reference, rtol=1e-8)


def test_precision_comparison_on_a_parametric_problem():
    problem = ParametricSchrodinger2D(20, 20, [[0.3, 0.3], [0.6, 0.6], [0.4, 0.7]])
    A, B = problem.operators([0.6, 0.3, 0.9])
    values = reference_eigenpairs(A, B, K)[0]
    rng = np.random.default_rng(8)
    basis = np.hstack([reference_eigenpairs(A, B, K)[1], rng.standard_normal((A.shape[0], 20))])
    report = compare_precisions(A, B, basis, K, reference_eigenvalues=values)
    double = report.runs[1]
    assert double.error is None and double.max_eigenvalue_deviation < 1e-10
    single = report.runs[0]
    assert single.error is None
    assert single.b_orthogonality_error > double.b_orthogonality_error


def test_errors_never_degenerate_into_silent_results():
    problem = weighted_laplacian_2d(10, 10, seed=9)
    rng = np.random.default_rng(10)
    basis = rng.standard_normal((problem.size, 4))
    with pytest.raises(InsufficientTrialSpaceError):
        rayleigh_ritz(problem.A, problem.B, basis, 5)
    # Three columns within 1e-12 of a line: retained at a tiny rank_rtol, unsolvable.
    nearly_dependent = np.hstack(
        [
            np.eye(6)[:, :2],
            np.eye(6)[:, [0]] + 1e-12 * np.eye(6)[:, [1]],
            np.eye(6)[:, [0]] - 1e-12 * np.eye(6)[:, [1]],
        ]
    )
    # At a condition number near 1e16 the roundoff decides which of the two
    # explicit errors is raised; it never returns a result.
    with pytest.raises((IllConditionedError, NumericalError)):
        rayleigh_ritz(np.eye(6), None, nearly_dependent, 1, rank_rtol=1e-28)
    with pytest.raises(NotHermitianError):
        rayleigh_ritz(np.array([[0.0, 1.0], [0.0, 0.0]]), None, np.eye(2), 1)
