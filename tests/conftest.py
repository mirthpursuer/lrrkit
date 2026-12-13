from __future__ import annotations

import numpy as np


def random_generalized(n: int, seed: int = 0, complex: bool = False):
    """A symmetric ``A`` and a well-conditioned SPD ``B`` of size ``n``."""
    rng = np.random.default_rng(seed)
    if complex:
        X = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        B = X @ X.conj().T + n * np.eye(n)
        Y = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        A = Y + Y.conj().T
    else:
        X = rng.standard_normal((n, n))
        B = X @ X.T + n * np.eye(n)
        Y = rng.standard_normal((n, n))
        A = Y + Y.T
    return A, B


def reference_cosines(U, W, B):
    """Independent principal cosines through an explicit Cholesky square root.

    ``<u, w>_B = (L^H u)^H (L^H w)`` for ``B = L L^H``, so Euclidean principal
    angles between ``L^H U`` and ``L^H W`` are the ``B``-principal angles.
    This shares no code with lrrkit's own orthonormalisation.
    """
    L = np.linalg.cholesky(B)
    from scipy.linalg import qr

    Qu, _ = qr(L.conj().T @ U, mode="economic")
    Qw, _ = qr(L.conj().T @ W, mode="economic")
    return np.linalg.svd(Qu.conj().T @ Qw, compute_uv=False)
