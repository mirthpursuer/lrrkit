from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import eigh

from lrrkit import NumericalError, b_orthonormalize, principal_angles
from tests.conftest import random_generalized, reference_cosines


def test_matches_an_independent_cholesky_reference():
    A, B = random_generalized(30, seed=41)
    rng = np.random.default_rng(42)
    left = rng.standard_normal((30, 7)) @ np.diag(10.0 ** rng.uniform(-3, 3, 7))
    right = rng.standard_normal((30, 5)) @ np.diag(10.0 ** rng.uniform(-3, 3, 5))
    result = principal_angles(left, right, B)
    expected = reference_cosines(left, right, B)
    np.testing.assert_allclose(result.cosines, expected, atol=1e-12)
    np.testing.assert_allclose(
        result.sines, np.sqrt(np.clip(1.0 - expected**2, 0.0, None)), atol=1e-9
    )
    assert result.angles.shape == (7,)
    assert result.left_rank == 7 and result.right_rank == 5
    assert np.all(np.diff(result.angles) >= 0)


def test_identical_subspaces_in_different_bases():
    A, B = random_generalized(20, seed=43)
    rng = np.random.default_rng(44)
    U = rng.standard_normal((20, 4))
    same = U @ (rng.standard_normal((4, 4)) + 5 * np.eye(4))
    same = same @ np.diag(10.0 ** rng.uniform(-5, 5, 4))
    result = principal_angles(U, same, B)
    # Small angles come from the projection residual, not from arccos.
    assert result.angles.max() < 1e-7
    assert result.max_sin < 1e-7
    assert result.distance < 1e-6


def test_known_angle_and_orthogonal_subspaces():
    alpha = 0.3
    U = np.array([[1.0], [0.0], [0.0]])
    W = np.array([[np.cos(alpha)], [np.sin(alpha)], [0.0]])
    result = principal_angles(U, W)
    assert result.angles[0] == pytest.approx(alpha, abs=1e-12)
    assert result.sines[0] == pytest.approx(np.sin(alpha), rel=1e-10)
    orthogonal = principal_angles(U, np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
    np.testing.assert_allclose(orthogonal.angles, np.pi / 2, atol=1e-12)
    assert orthogonal.max_sin == pytest.approx(1.0, abs=1e-12)
    assert orthogonal.rms_sin == pytest.approx(1.0, abs=1e-12)


def test_unequal_dimensions_and_rank_deficiency():
    U = np.eye(6)[:, [0, 1, 2]]
    W = np.eye(6)[:, [0, 1, 2, 3, 4]]
    result = principal_angles(U, W)
    np.testing.assert_allclose(result.angles, [0, 0, 0, np.pi / 2, np.pi / 2], atol=1e-12)
    assert result.max_sin == pytest.approx(1.0)
    assert result.rms_sin == pytest.approx(np.sqrt(2.0 / 5.0))
    reverse = principal_angles(W, U)
    np.testing.assert_allclose(reverse.angles, result.angles, atol=1e-12)
    duplicated = principal_angles(
        np.hstack([U, U[:, [0]]]), np.hstack([W, W[:, :2], np.zeros((6, 1))])
    )
    np.testing.assert_allclose(duplicated.angles, result.angles, atol=1e-12)
    assert duplicated.left_rank == 3 and duplicated.right_rank == 5


def test_out_of_range_cosines():
    # An indefinite B lets a cosine exceed one; a material excess is an error.
    B = np.diag([1.0, 1.0, -1.0])
    left = np.array([[1.0], [0.0], [0.0]])
    for epsilon, raises in ((1e-3, True), (1e-9, False)):
        right = np.array([[1.0], [0.0], [epsilon]])
        if raises:
            with pytest.raises(NumericalError, match="cosine"):
                principal_angles(left, right, B)
        else:
            assert principal_angles(left, right, B).angles[0] < 1e-6
    with pytest.raises(ValueError, match="same space"):
        principal_angles(np.eye(3), np.eye(4))
    basis = b_orthonormalize(np.eye(3), None)
    assert basis.rank == 3


def test_sines_stay_accurate_when_cosines_cannot_be_told_apart():
    # All six cosines are 1 - O(1e-7): distinct in double precision, but
    # one and the same number in single precision. The sines must not
    # depend on separating the singular vectors of the cross-Gram matrix.
    rng = np.random.default_rng(140)
    U = rng.standard_normal((200, 6))
    W = U + 1e-3 * rng.standard_normal((200, 6))
    exact = principal_angles(U, W).sines
    assert np.all(np.diff(exact) > 0)
    single = principal_angles(U.astype(np.float32), W.astype(np.float32), None, dtype=np.float32)
    np.testing.assert_allclose(single.sines, exact, rtol=0.05)

    # The textbook route fails: cos has already rounded to one.
    Qu = np.linalg.qr(U.astype(np.float32))[0]
    Qw = np.linalg.qr(W.astype(np.float32))[0]
    cos = np.linalg.svd(Qu.T @ Qw, compute_uv=False)
    naive = np.sqrt(np.clip(1.0 - cos**2, 0.0, None))
    assert np.max(np.abs(single.sines - exact)) < 0.02 * np.max(np.abs(naive - exact))


def test_zero_sines_are_not_raised_to_the_square_root_of_roundoff():
    # Two directions coincide exactly while two others are orthogonal, so
    # the residual contains entries of size one. Forming its Gram matrix
    # alone would report sin = sqrt(roundoff) for the coinciding pair.
    A, B = random_generalized(24, seed=142)
    _, vectors = eigh(A, B)
    target = vectors[:, [0, 1, 8, 9]]
    result = principal_angles(vectors[:, :4], target, B)
    np.testing.assert_allclose(result.sines[:2], 0.0, atol=1e-13)
    np.testing.assert_allclose(result.sines[2:], 1.0, atol=1e-13)
