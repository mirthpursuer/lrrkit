"""Programmatically generated benchmark eigenproblems.

Every problem here is built from a short closed-form definition, needs no
data file, and has a reference spectrum that is either known in closed form
or obtained from a full sparse eigensolve. The discretisations are kept
simple on purpose: second-order finite differences on a uniform grid.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh


@dataclass(frozen=True)
class Eigenproblem:
    """A generalised eigenproblem ``A x = lambda B x``.

    Attributes
    ----------
    A
        Hermitian operator, sparse or dense.
    B
        Mass operator as a length-``n`` positive diagonal, or ``None`` for
        the standard problem.
    name
        Short description.
    """

    A: Any
    B: NDArray[np.float64] | None
    name: str

    @property
    def size(self) -> int:
        """Number of degrees of freedom ``n``."""
        return self.A.shape[0]


def reference_eigenpairs(
    A: Any,
    B: Any | None = None,
    k: int = 10,
    *,
    dense_limit: int = 1500,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute the ``k`` smallest eigenpairs with SciPy.

    Dense problems are solved with ``scipy.linalg.eigh``. Larger sparse
    problems are solved in the symmetric form ``B^{-1/2} A B^{-1/2}`` with a
    shift-invert Lanczos step at zero, which requires ``A`` to be nonsingular
    (true for Dirichlet problems) and ``B`` to be a positive diagonal. The
    returned eigenvectors are orthonormal in the ``B`` inner product.

    This is the reference solver that lrrkit diagnostics are compared
    against; lrrkit does not try to replace it.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    n = A.shape[0]
    is_sparse = sp.issparse(A)
    if B is not None:
        d = np.asarray(B, dtype=np.float64)
        if d.ndim != 1 or d.shape[0] != n or np.any(d <= 0):
            raise ValueError("B must be a positive diagonal of length n")
    if n <= dense_limit:
        Ad = A.toarray() if is_sparse else np.asarray(A, dtype=np.float64)
        w, U = eigh(Ad, None if B is None else np.diag(d), subset_by_index=[0, k - 1])
        return w, U
    if not is_sparse:
        raise ValueError("dense operators are only supported up to dense_limit")
    inv_sqrt = np.ones(n) if B is None else 1.0 / np.sqrt(d)
    S = sp.diags(inv_sqrt)
    C = (S @ A @ S).tocsc()
    w, Z = eigsh(C, k=k, sigma=0.0, which="LM")
    order = np.argsort(w)
    return w[order], (inv_sqrt[:, None] * Z)[:, order]


# ---------------------------------------------------------------------------
# Laplacians with closed-form spectra
# ---------------------------------------------------------------------------
def laplacian_1d(n: int, length: float = 1.0) -> Eigenproblem:
    """``-u'' = lambda u`` on ``(0, length)`` with Dirichlet ends.

    Second-order differences on the ``n`` interior nodes. The eigenvalues of
    the discrete operator are ``2 (1 - cos(j pi / (n + 1))) / h^2`` with
    ``h = length / (n + 1)``; they converge to ``(j pi / length)^2`` at
    second order. See :func:`laplacian_1d_eigenpairs`.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    h = length / (n + 1)
    T = sp.diags([-np.ones(n - 1), 2.0 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1], shape=(n, n))
    return Eigenproblem((T / h**2).tocsr(), None, "1D Dirichlet Laplacian")


def laplacian_1d_eigenpairs(n: int, k: int, length: float = 1.0) -> tuple[NDArray, NDArray]:
    """Exact eigenpairs of the matrix of :func:`laplacian_1d`.

    Returns the ``k`` smallest eigenvalues and their eigenvectors of shape
    ``(n, k)``, orthonormal in the Euclidean inner product on the grid.
    These are eigenpairs of the discrete operator, not of the differential
    operator.
    """
    if k < 1 or k > n:
        raise ValueError("k must satisfy 1 <= k <= n")
    h = length / (n + 1)
    j = np.arange(1, k + 1)
    values = 2.0 * (1.0 - np.cos(j * np.pi / (n + 1))) / h**2
    vectors = np.sqrt(2.0 / (n + 1)) * np.sin(np.pi * np.outer(np.arange(1, n + 1), j) / (n + 1))
    return values, vectors


def laplacian_2d(nx: int, ny: int, length_x: float = 1.0, length_y: float = 1.0) -> Eigenproblem:
    """``-Delta u = lambda u`` on a rectangle with Dirichlet boundaries.

    Five-point differences on the ``nx * ny`` interior nodes, ordered
    x-major (index ``i * ny + j``). The eigenvalues are sums of two
    one-dimensional discrete eigenvalues and converge to
    ``pi^2 (a^2 / length_x^2 + b^2 / length_y^2)``; see
    :func:`laplacian_2d_eigenpairs`.
    """
    if nx < 1 or ny < 1:
        raise ValueError("nx and ny must be at least 1")
    Tx = laplacian_1d(nx, length_x).A
    Ty = laplacian_1d(ny, length_y).A
    A = (
        sp.kron(Tx, sp.identity(ny), format="csr") + sp.kron(sp.identity(nx), Ty, format="csr")
    ).tocsr()
    return Eigenproblem(A, None, "2D Dirichlet Laplacian")


def laplacian_2d_eigenpairs(
    k: int, nx: int, ny: int, length_x: float = 1.0, length_y: float = 1.0
) -> tuple[NDArray, NDArray]:
    """Exact eigenpairs of the matrix of :func:`laplacian_2d`.

    Returns the ``k`` smallest eigenvalues of the discrete operator and
    their eigenvectors of shape ``(nx * ny, k)``, orthonormal in the
    Euclidean inner product. Each is the product of two one-dimensional
    eigenpairs of :func:`laplacian_1d_eigenpairs`.
    """
    if not 1 <= k <= nx * ny:
        raise ValueError("k must satisfy 1 <= k <= nx * ny")
    vx_values, vx = laplacian_1d_eigenpairs(nx, min(nx, k), length_x)
    vy_values, vy = laplacian_1d_eigenpairs(ny, min(ny, k), length_y)
    values = vx_values[:, None] + vy_values[None, :]
    order = np.argsort(values, axis=None)[:k]
    ia, ib = np.unravel_index(order, values.shape)
    vectors = np.empty((nx, ny, k))
    for column, (i, j) in enumerate(zip(ia, ib, strict=True)):
        vectors[:, :, column] = np.outer(vx[:, i], vy[:, j])
    return values[ia, ib], vectors.reshape(nx * ny, k)


# ---------------------------------------------------------------------------
# Fields
# ---------------------------------------------------------------------------
def grid_points(
    nx: int, ny: int, length_x: float = 1.0, length_y: float = 1.0
) -> tuple[NDArray, NDArray]:
    """Coordinates ``X``, ``Y`` of the interior nodes of a uniform grid."""
    x = np.arange(1, nx + 1) * (length_x / (nx + 1))
    y = np.arange(1, ny + 1) * (length_y / (ny + 1))
    return x[:, None] + np.zeros((1, ny)), np.zeros((nx, 1)) + y[None, :]


def smooth_field(
    nx: int,
    ny: int,
    amplitude: float = 0.6,
    n_modes: int = 4,
    seed: int = 0,
    length_x: float = 1.0,
    length_y: float = 1.0,
) -> NDArray[np.float64]:
    """A positive random field on the full ``(nx + 2, ny + 2)`` grid.

    The field is ``1 + amplitude * g`` where ``g`` is a sum of
    ``n_modes**2`` random cosine modes, rescaled to ``[-1, 1]``. It lies in
    ``[1 - amplitude, 1 + amplitude]`` and is reproducible for a given seed.
    """
    if not 0.0 <= amplitude < 1.0:
        raise ValueError("amplitude must lie in [0, 1)")
    if n_modes < 1:
        raise ValueError("n_modes must be at least 1")
    rng = np.random.default_rng(seed)
    x = np.arange(nx + 2) * (length_x / (nx + 1))
    y = np.arange(ny + 2) * (length_y / (ny + 1))
    g = np.zeros((nx + 2, ny + 2))
    for p in range(1, n_modes + 1):
        for q in range(1, n_modes + 1):
            g += (
                rng.standard_normal()
                * np.cos(np.pi * p * x / length_x)[:, None]
                * np.cos(np.pi * q * y / length_y)[None, :]
            )
    g /= np.abs(g).max()
    return 1.0 + amplitude * g


# ---------------------------------------------------------------------------
# Variable-coefficient scalar elliptic operator
# ---------------------------------------------------------------------------
def scalar_elliptic_2d(
    diffusion: NDArray | None,
    mass: NDArray | None,
    nx: int,
    ny: int,
    length_x: float = 1.0,
    length_y: float = 1.0,
    name: str = "scalar elliptic operator",
) -> Eigenproblem:
    """``-div(a grad u) = lambda b u`` on a rectangle with Dirichlet boundaries.

    ``a`` is the diffusion coefficient and ``b`` the mass density. The
    operator is discretised with second-order conservative finite
    differences; the coefficient at a cell face is the harmonic mean of its
    two node values, which keeps the matrix symmetric. ``diffusion`` is an
    array on the full ``(nx + 2, ny + 2)`` grid (boundary values are used at
    Dirichlet faces) or ``None`` for ``a = 1``. ``mass`` is an array on the
    ``nx * ny`` interior nodes, or ``None`` for ``b = 1``. The mass matrix
    is the diagonal ``B = diag(b)``; the cell area is omitted because it
    cancels from the eigenproblem.
    """
    hx, hy = length_x / (nx + 1), length_y / (ny + 1)
    n = nx * ny

    def harmonic(u: NDArray, v: NDArray) -> NDArray[np.float64]:
        return 2.0 * u * v / (u + v)

    axp: NDArray[np.float64]
    axm: NDArray[np.float64]
    ayp: NDArray[np.float64]
    aym: NDArray[np.float64]
    if diffusion is None:
        axp = axm = ayp = aym = np.ones((nx, ny), dtype=np.float64)
    else:
        if diffusion.shape != (nx + 2, ny + 2) or np.any(diffusion <= 0):
            raise ValueError("diffusion must be a positive array of shape (nx + 2, ny + 2)")
        c = diffusion[1:-1, 1:-1]
        axp, axm = harmonic(c, diffusion[2:, 1:-1]), harmonic(c, diffusion[:-2, 1:-1])
        ayp, aym = harmonic(c, diffusion[1:-1, 2:]), harmonic(c, diffusion[1:-1, :-2])
    main = (axp + axm) / hx**2 + (ayp + aym) / hy**2
    # x-major ordering breaks the +-1 diagonals at every row boundary.
    lower_y = np.hstack([aym[:, 1:], np.zeros((nx, 1))]).ravel()[: n - 1]
    upper_y = np.hstack([ayp[:, :-1], np.zeros((nx, 1))]).ravel()[: n - 1]
    A = sp.diags(
        [
            -axm[1:, :].ravel() / hx**2,
            -lower_y / hy**2,
            main.ravel(),
            -upper_y / hy**2,
            -axp[:-1, :].ravel() / hx**2,
        ],
        [-ny, -1, 0, 1, ny],
        shape=(n, n),
    )
    if mass is None:
        B = None
    else:
        if mass.shape != (nx, ny) or np.any(mass <= 0):
            raise ValueError("mass must be a positive array of shape (nx, ny)")
        B = mass.ravel().astype(np.float64)
    return Eigenproblem(A.tocsr(), B, name)


def weighted_laplacian_2d(
    nx: int = 40, ny: int = 40, density: NDArray | None = None, seed: int = 0
) -> Eigenproblem:
    """``-Delta u = lambda rho u`` with Dirichlet boundaries.

    ``rho`` is a positive field on the interior ``nx * ny`` nodes. By default
    a reproducible random field from :func:`smooth_field` with values in
    ``[0.4, 1.6]``. The mass matrix is diagonal and non-constant.
    """
    if density is None:
        density = smooth_field(nx, ny, seed=seed)[1:-1, 1:-1]
    return scalar_elliptic_2d(None, density, nx, ny, name="weighted Laplacian")


def helmholtz_2d(
    nx: int = 40, ny: int = 40, wave_speed: NDArray | None = None, seed: int = 0
) -> Eigenproblem:
    """``-Delta u = lambda u / c^2`` with Dirichlet boundaries.

    ``c`` is a positive wave speed on the interior nodes and ``lambda`` the
    squared angular frequency. By default ``c`` is a random field in
    ``[0.4, 1.6]``. The mass matrix is ``diag(1 / c^2)``.
    """
    if wave_speed is None:
        wave_speed = smooth_field(nx, ny, seed=seed)[1:-1, 1:-1]
    if wave_speed.shape != (nx, ny) or np.any(wave_speed <= 0):
        raise ValueError("wave_speed must be a positive array of shape (nx, ny)")
    return scalar_elliptic_2d(
        None, 1.0 / wave_speed**2, nx, ny, name="Helmholtz, variable sound speed"
    )


def scalar_elasticity_2d(
    nx: int = 40,
    ny: int = 40,
    shear_modulus: NDArray | None = None,
    density: NDArray | None = None,
    seed: int = 0,
) -> Eigenproblem:
    """Anti-plane shear wave: ``-div(mu grad u) = lambda rho u``, Dirichlet.

    ``mu`` is the shear modulus on the full ``(nx + 2, ny + 2)`` grid and
    ``rho`` the density on the interior nodes (default ``1``). Both the
    stiffness and the mass matrix vary.
    """
    if shear_modulus is None:
        shear_modulus = smooth_field(nx, ny, seed=seed)
    return scalar_elliptic_2d(shear_modulus, density, nx, ny, name="scalar elasticity, shear wave")


def schrodinger_2d(
    nx: int = 40,
    ny: int = 40,
    potential: NDArray | None = None,
    length_x: float = 1.0,
    length_y: float = 1.0,
) -> Eigenproblem:
    """``(-Delta + V) psi = E psi`` in a box with Dirichlet boundaries.

    ``potential`` is an array on the interior nodes, or ``None`` for ``V = 0``.
    This is a standard eigenproblem; ``B`` is ``None``. With ``V = 0`` the
    eigenvalues are those of :func:`laplacian_2d`.
    """
    problem = laplacian_2d(nx, ny, length_x, length_y)
    if potential is not None:
        if potential.shape != (nx, ny):
            raise ValueError("potential must be an array of shape (nx, ny)")
        problem = Eigenproblem(
            (problem.A + sp.diags(potential.ravel())).tocsr(), None, "Schrodinger operator in a box"
        )
    else:
        problem = Eigenproblem(problem.A, None, "Schrodinger operator in a box")
    return problem
