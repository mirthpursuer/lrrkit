from __future__ import annotations

import numpy as np
import pytest

from lrrkit import (
    InsufficientTrialSpaceError,
    InvalidInputError,
    NotPositiveDefiniteError,
    b_norm,
    b_orthogonality_error,
    b_orthonormalize,
    gram,
    orthonormalize,
)
from lrrkit.subspace import effective_rank, gram_analysis
from tests.conftest import random_generalized


def test_b_orthonormalize_random_basis():
    A, B = random_generalized(30, seed=11)
    rng = np.random.default_rng(12)
    V = rng.standard_normal((30, 9)) @ np.diag(10.0 ** rng.uniform(-3, 3, 9))
    Q = b_orthonormalize(V, B)
    assert Q.rank == 9 and not Q.truncated and Q.zero_norm_columns == 0
    np.testing.assert_allclose(Q.basis.conj().T @ B @ Q.basis, np.eye(9), atol=1e-12)
    assert Q.b_orthogonality_error < 1e-12
    # The output spans exactly the input space.
    coefficients = np.linalg.lstsq(V, Q.basis, rcond=None)[0]
    np.testing.assert_allclose(V @ coefficients, Q.basis, atol=1e-10)
    assert b_orthogonality_error(Q.basis, B) < 1e-12


def test_output_depends_only_on_the_spanned_subspace():
    A, B = random_generalized(24, seed=13)
    rng = np.random.default_rng(14)
    V = rng.standard_normal((24, 6))
    Q = b_orthonormalize(V, B)
    rotation = rng.standard_normal((6, 6)) + 6 * np.eye(6)
    for transformed in (V @ rotation, V * 10.0 ** rng.uniform(-4, 4, 6)):
        other = b_orthonormalize(transformed, B)
        # Both bases span the same subspace, so their cross-Gram is unitary.
        cross = other.basis.conj().T @ B @ Q.basis
        np.testing.assert_allclose(cross.conj().T @ cross, np.eye(6), atol=1e-10)
    with pytest.raises(InvalidInputError):
        b_orthonormalize(V, B, rank_rtol=2.0)


def test_rank_deficient_basis_is_truncated():
    B = np.eye(6)
    V = np.hstack(
        [np.eye(6)[:, :3], np.eye(6)[:, [1]], np.zeros((6, 1)), np.eye(6)[:, [2]] * 1e-300]
    )
    Q = b_orthonormalize(V, B)
    assert Q.rank == 3 and Q.truncated
    assert Q.input_columns == 6
    # The zero column is dropped up front; the vanishing copy of e_3 is not,
    # the rank threshold treats it like any other dependent column.
    assert Q.zero_norm_columns == 1
    assert Q.basis.shape == (6, 3)
    assert np.all(np.diff(Q.gram_eigenvalues) >= 0)
    assert Q.gram_eigenvalues.shape == (5,)


def test_rank_threshold_is_a_gram_eigenvalue_ratio():
    # Two unit columns with correlation c have normalised Gram eigenvalues 1 +/- c.
    for c, truncated in ((1.0 - 1e-10, True), (1.0 - 1e-6, False)):
        V = np.array([[1.0, c], [0.0, np.sqrt(1.0 - c * c)], [0.0, 0.0]])
        Q = b_orthonormalize(V, None, rank_rtol=1e-8)
        assert Q.truncated is truncated
        assert Q.rank == (1 if truncated else 2)


def test_failures_are_explicit():
    B = np.eye(4)
    with pytest.raises(InsufficientTrialSpaceError) as info:
        b_orthonormalize(np.zeros((4, 3)), B)
    assert info.value.rank == 0
    with pytest.raises(NotPositiveDefiniteError):
        b_orthonormalize(np.eye(2), np.diag([1.0, -1.0]))
    with pytest.raises(InvalidInputError):
        b_orthonormalize(np.full((4, 2), np.nan), B)


def test_single_precision():
    A, B = random_generalized(40, seed=15)
    rng = np.random.default_rng(16)
    V = rng.standard_normal((40, 10)).astype(np.float32)
    Q = b_orthonormalize(V, B.astype(np.float32))
    assert Q.basis.dtype == np.float32
    assert Q.b_orthogonality_error < 1e-5


def test_euclidean_helpers():
    rng = np.random.default_rng(17)
    V = rng.standard_normal(20)[:, None] * np.array([[3.0, 3.0, 3.0]]) + rng.standard_normal(
        (20, 3)
    )
    Q = orthonormalize(V)
    np.testing.assert_allclose(Q.basis.T @ Q.basis, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(gram(Q.basis), np.eye(3), atol=1e-12)
    np.testing.assert_allclose(gram(V), V.T @ V)
    norms = b_norm(V * np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(norms, np.linalg.norm(V * np.array([1.0, 2.0, 3.0]), axis=0))
    assert np.isnan(b_norm(np.eye(2), np.diag([1.0, -1.0]))[1])


def test_gram_analysis_and_effective_rank():
    rng = np.random.default_rng(18)
    Q = np.linalg.qr(rng.standard_normal((20, 5)))[0]
    scaled = Q * 10.0 ** np.arange(5)
    analysis = gram_analysis(scaled)
    assert analysis.rank == 5 and analysis.positive_semidefinite
    assert analysis.condition_number > 1e3
    np.testing.assert_allclose(analysis.normalized_eigenvalues, np.ones(5), atol=1e-12)
    assert analysis.normalized_condition_number < 1 + 1e-12
    dependent = np.hstack([Q, Q[:, :2]])
    assert gram_analysis(dependent).rank == 5
    assert effective_rank(dependent) == 5
    rank, singular = effective_rank(dependent, return_singular_values=True)
    assert rank == 5 and singular.shape == (7,)
    with pytest.raises(InvalidInputError):
        effective_rank(dependent, rtol=1.0)
