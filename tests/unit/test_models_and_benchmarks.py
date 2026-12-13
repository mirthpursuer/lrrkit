from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import eigh

from lrrkit import (
    InsufficientTrialSpaceError,
    InvalidInputError,
    analyze_representation,
)
from lrrkit.benchmarks import (
    ParametricWeightedLaplacian2D,
    helmholtz_2d,
    laplacian_1d,
    laplacian_1d_eigenpairs,
    laplacian_2d,
    laplacian_2d_eigenpairs,
    reference_eigenpairs,
    scalar_elasticity_2d,
    scalar_elliptic_2d,
    schrodinger_2d,
    smooth_field,
    weighted_laplacian_2d,
)
from lrrkit.models import LinearTrialSpaceModel, solve_parametric, solve_with_model
from tests.conftest import random_generalized


def test_laplacians_match_their_closed_form_spectra():
    n = 120
    problem = laplacian_1d(n)
    values = np.linalg.eigvalsh(problem.A.toarray())[:6]
    analytic, vectors = laplacian_1d_eigenpairs(n, 6)
    np.testing.assert_allclose(values, analytic, rtol=1e-11)
    np.testing.assert_allclose(problem.A @ vectors, vectors * analytic, rtol=1e-11, atol=1e-9)
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(6), atol=1e-12)
    # The discrete eigenvalues converge to (j pi / length)^2 from below.
    assert np.all(analytic < (np.arange(1, 7) * np.pi) ** 2)

    problem = laplacian_2d(9, 6, length_x=2.0)
    dense = np.linalg.eigvalsh(problem.A.toarray())[:8]
    analytic, vectors = laplacian_2d_eigenpairs(8, 9, 6, 2.0)
    np.testing.assert_allclose(dense, analytic, rtol=1e-12)
    np.testing.assert_allclose(problem.A @ vectors, vectors * analytic, rtol=1e-11, atol=1e-9)
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(8), atol=1e-12)
    with pytest.raises(ValueError):
        laplacian_2d_eigenpairs(55, 9, 6)


def test_reference_solver_dense_and_sparse_paths_agree():
    problem = weighted_laplacian_2d(14, 12)
    for B in (problem.B, None):
        A = problem.A if B is not None else laplacian_2d(14, 12).A
        dense = reference_eigenpairs(A, B, 6)
        sparse = reference_eigenpairs(A, B, 6, dense_limit=0)
        np.testing.assert_allclose(dense[0], sparse[0], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(
            np.abs(dense[1].T @ (np.eye(168) if B is None else np.diag(B)) @ sparse[1]),
            np.eye(6),
            atol=1e-8,
        )
    with pytest.raises(ValueError):
        reference_eigenpairs(problem.A, problem.B, 0)
    with pytest.raises(ValueError):
        reference_eigenpairs(problem.A, -np.abs(problem.B), 3)


def test_scalar_elliptic_operator_is_symmetric_and_scaled_correctly():
    constant_diffusion = np.full((8, 7), 2.5)
    constant_mass = np.full((6, 5), 0.4)
    problem = scalar_elliptic_2d(constant_diffusion, constant_mass, 6, 5)
    reference = laplacian_2d(6, 5).A
    assert abs(problem.A - reference * 2.5).max() == 0.0
    values, _ = reference_eigenpairs(problem.A, problem.B, 5)
    analytic, _ = laplacian_2d_eigenpairs(5, 6, 5)
    np.testing.assert_allclose(values, analytic * 2.5 / 0.4, rtol=1e-10)
    for builder in (
        lambda: weighted_laplacian_2d(15, 11, seed=3),
        lambda: helmholtz_2d(15, 11, seed=4),
        lambda: scalar_elasticity_2d(15, 11, density=np.full((15, 11), 1.3), seed=5),
    ):
        other = builder()
        assert abs(other.A - other.A.T).max() == 0.0
        values, vectors = reference_eigenpairs(other.A, other.B, 6)
        residual = other.A @ vectors - (other.B[:, None] * vectors) * values
        scale = np.linalg.norm(other.A @ vectors, axis=0)
        assert np.linalg.norm(residual, axis=0).max() < 1e-9 * scale.min()
        np.testing.assert_allclose(vectors.T @ (other.B[:, None] * vectors), np.eye(6), atol=1e-10)
        assert values.min() > 0


def test_helmholtz_and_schrodinger_closed_forms():
    speed = np.full((10, 10), 0.7)
    values, _ = reference_eigenpairs(*((lambda p: (p.A, p.B))(helmholtz_2d(10, 10, speed))), 4)
    analytic, _ = laplacian_2d_eigenpairs(4, 10, 10)
    np.testing.assert_allclose(values, analytic * speed[0, 0] ** 2, rtol=1e-10)
    shifted = reference_eigenpairs(schrodinger_2d(10, 10, np.full((10, 10), 5.0)).A, None, 4)[0]
    np.testing.assert_allclose(shifted, analytic + 5.0, atol=1e-8)
    with pytest.raises(ValueError):
        schrodinger_2d(10, 10, np.zeros((3, 3)))
    with pytest.raises(ValueError):
        scalar_elliptic_2d(np.zeros((3, 3)), None, 1, 1)


def test_smooth_field_is_reproducible_and_positive():
    field = smooth_field(20, 20, amplitude=0.6, seed=7)
    assert field.shape == (22, 22)
    assert field.min() >= 0.4 - 1e-12 and field.max() <= 1.6 + 1e-12
    np.testing.assert_array_equal(field, smooth_field(20, 20, amplitude=0.6, seed=7))
    assert not np.array_equal(field, smooth_field(20, 20, amplitude=0.6, seed=8))
    with pytest.raises(ValueError):
        smooth_field(20, 20, amplitude=1.5)


def test_parametric_problems():
    problem = ParametricWeightedLaplacian2D(8, 8, [[0.3, 0.3], [0.7, 0.7]], contrast=2.0)
    assert problem.n_parameters == 2
    A, B = problem.operators([0.0, 0.0])
    np.testing.assert_allclose(B, np.ones(64))
    assert np.all(problem.density([1.0, 1.0]) >= 1.0)
    assert problem.density([1.0, 0.0]).max() > 2.0
    reference = reference_eigenpairs(A, B, 3)[0]
    np.testing.assert_allclose(problem.reference([0.0, 0.0], 3)[0], reference, rtol=1e-12)
    for bad in ([0.5], [1.5], [-0.1]):
        with pytest.raises(InvalidInputError):
            problem.operators(bad)
    with pytest.raises(InvalidInputError):
        ParametricWeightedLaplacian2D(8, 8, [[0.3, 0.3]], width=0.0)


def test_linear_trial_space_model_is_fitted_exactly_when_possible():
    rng = np.random.default_rng(81)
    library = np.linalg.qr(rng.standard_normal((25, 8)))[0]
    truth = LinearTrialSpaceModel(
        library, 0.2 * rng.standard_normal((8, 4)), 0.3 * rng.standard_normal((2, 8, 4))
    )
    parameters = rng.uniform(0.0, 1.0, (9, 2))
    targets = [truth(mu) for mu in parameters]
    # These targets come from one model and share a gauge, so no alignment
    # is needed and the fit reproduces them column by column.
    fitted = LinearTrialSpaceModel.fit(parameters, targets, library=library, align_targets=False)
    np.testing.assert_allclose(fitted(parameters[3]), targets[3], atol=1e-10)
    # With d + 1 training samples and no library, the stacked aligned targets
    # form one and are reproduced exactly at the training parameters.
    default_library = LinearTrialSpaceModel.fit(parameters[:3], targets[:3])
    np.testing.assert_allclose(default_library(parameters[0]), targets[0], atol=1e-8)
    ridged = LinearTrialSpaceModel.fit(
        parameters, targets, library=library, ridge=1e-6, align_targets=False
    )
    np.testing.assert_allclose(ridged(parameters[0]), targets[0], atol=1e-4)
    with pytest.raises(InvalidInputError):
        LinearTrialSpaceModel.fit(parameters, targets[:3])
    with pytest.raises(InvalidInputError):
        LinearTrialSpaceModel.fit(parameters, targets, ridge=-1.0)
    with pytest.raises(InvalidInputError):
        LinearTrialSpaceModel.fit(parameters, targets + [targets[0][:, :2]])
    with pytest.raises(InvalidInputError):
        LinearTrialSpaceModel(library, np.zeros(7), np.zeros((1, 8, 1)))
    with pytest.raises(InvalidInputError):
        LinearTrialSpaceModel(library, np.zeros((8, 1)), np.zeros((1, 8, 2)))
    with pytest.raises(InvalidInputError):
        LinearTrialSpaceModel(library, np.zeros((8, 1)), np.zeros((1, 7, 1)))


def test_solve_with_model():
    A, B = random_generalized(25, seed=82)
    values, vectors = eigh(A, B, subset_by_index=[0, 3])
    library = np.hstack([vectors, np.random.default_rng(83).standard_normal((25, 4))])
    model = LinearTrialSpaceModel(library, np.eye(8), np.zeros((1, 8, 8)))
    result = solve_with_model(model, A, B, [0.5], 4)
    np.testing.assert_allclose(result.eigenvalues, values, rtol=1e-11)
    with pytest.raises(InvalidInputError, match="parameter"):
        model(np.zeros(2))
    with pytest.raises(InvalidInputError, match="non-numeric"):
        solve_with_model(lambda mu: np.ones((25, 4), dtype=object), A, B, [0.5], 2)
    with pytest.raises(InsufficientTrialSpaceError):
        solve_with_model(lambda mu: np.zeros((25, 3)), A, B, [0.5], 2)
    with pytest.raises(InvalidInputError):
        solve_with_model(model, A, B, [[0.5]], 2)


def test_solve_parametric_improves_over_a_fixed_basis():
    problem = ParametricWeightedLaplacian2D(10, 10, [[0.3, 0.3], [0.7, 0.7]], contrast=1.0)
    # Three training parameters in general position: the affine model
    # reproduces their eigenspaces exactly.
    parameters = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    targets = [problem.reference(mu, 4)[1] for mu in parameters]
    model = LinearTrialSpaceModel.fit(parameters, targets)
    mu = parameters[1]
    learned = solve_parametric(model, problem, mu, 4)
    true_values = problem.reference(mu, 4)[0]
    np.testing.assert_allclose(learned.eigenvalues, true_values, rtol=1e-9)
    # At a parameter that was not used for training the model is no longer
    # exact, but it still beats a fixed random basis by a wide margin.
    held_out = np.array([0.5, 0.5])
    true_values = problem.reference(held_out, 4)[0]
    learned = solve_parametric(model, problem, held_out, 4)
    fixed_basis = np.random.default_rng(85).standard_normal((100, 20))
    fixed = solve_with_model(lambda m: fixed_basis, *problem.operators(held_out), held_out, 4)
    learned_error = np.max(np.abs(learned.eigenvalues - true_values) / true_values)
    fixed_error = np.max(np.abs(fixed.eigenvalues - true_values) / true_values)
    assert learned_error < 1e-2 * fixed_error
    report = analyze_representation(model(mu), targets[1], problem.operators(mu)[1])
    assert report.max_sin_theta < 1e-6
