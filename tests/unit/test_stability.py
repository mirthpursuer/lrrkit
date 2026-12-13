from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import eigh

from lrrkit import InvalidInputError, compare_precisions
from lrrkit.benchmarks import laplacian_2d_eigenpairs, weighted_laplacian_2d
from tests.conftest import random_generalized


def test_single_and_double_precision_side_by_side():
    A, B = random_generalized(40, seed=71)
    values, vectors = eigh(A, B, subset_by_index=[0, 4])
    rng = np.random.default_rng(72)
    V = np.hstack([vectors, rng.standard_normal((40, 15))])
    report = compare_precisions(A, B, V, 5, reference_eigenvalues=values)
    assert report.reference == "supplied reference eigenvalues"
    assert [r.dtype for r in report.runs] == [np.dtype(np.float32), np.dtype(np.float64)]
    single, double = report.runs
    assert single.error is None and double.error is None
    assert double.max_eigenvalue_deviation < 1e-12
    assert 0 < single.max_eigenvalue_deviation < 1e-4
    assert single.eigenvalue_deviations.shape == (5,)
    assert "float32" in report.summary() and "float64" in report.summary()
    assert str(report) == report.summary()


def test_internal_reference_and_failed_runs():
    # Two columns that are distinct in double precision but collapse in single
    # precision: only the float64 run can return two pairs.
    V = np.array([[1.0, 1.0], [0.0, 1e-4], [0.0, 0.0]])
    A = np.diag([1.0, 2.0, 3.0])
    report = compare_precisions(A, None, V, 2)
    assert report.reference == "the float64 run"
    single, double = report.runs
    assert single.error == "InsufficientTrialSpaceError"
    assert single.eigenvalues is None and single.max_eigenvalue_deviation is None
    assert double.error is None
    np.testing.assert_allclose(double.eigenvalues, [1.0, 2.0], atol=1e-10)
    everything_fails = compare_precisions(A, None, V, 2, dtypes=(np.float32,))
    assert everything_fails.reference == "none, every run failed"
    with pytest.raises(InvalidInputError):
        compare_precisions(A, None, V, 2, dtypes=())
    with pytest.raises(InvalidInputError):
        compare_precisions(A, None, V, 2, reference_eigenvalues=np.ones(3))


def test_precision_on_a_benchmark_problem():
    problem = weighted_laplacian_2d(16, 16)
    rng = np.random.default_rng(73)
    V = rng.standard_normal((problem.size, 30))
    values, _ = laplacian_2d_eigenpairs(5, 16, 16)
    report = compare_precisions(problem.A, problem.B, V, 5, reference_eigenvalues=values)
    # A random subspace is a poor approximation: both precisions are far from
    # the reference, and the comparison says so instead of hiding it. The
    # computed pairs are still consistent Ritz pairs of that subspace.
    assert all(r.max_eigenvalue_deviation > 1e-2 for r in report.runs)
    assert all(r.rank == 30 for r in report.runs)
    assert all(r.b_orthogonality_error < 1e-5 for r in report.runs)
