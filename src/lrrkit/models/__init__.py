"""Plugging learned trial spaces into the Rayleigh--Ritz solver.

A trial space model is any callable that maps a parameter to a basis::

    model(mu) -> array of shape (n, m)

The model may be a neural network, an interpolation, or a hand-written
function. lrrkit does not care how it is built; it validates the output,
runs :func:`lrrkit.solvers.rayleigh_ritz`, and the usual diagnostics apply.
Architecture-specific code stays with the user.

The precision of the solve follows the common type of the model output and
the operators, unless ``dtype`` is passed. A single-precision network used
with double-precision operators therefore solves in double precision; pass
``dtype=numpy.float32`` to see what a fully single-precision pipeline does,
or use :func:`lrrkit.stability.compare_precisions`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import DTypeLike

from lrrkit._operators import Array, OperatorLike, as_matrix, as_vector
from lrrkit.exceptions import InvalidInputError, NumericalError
from lrrkit.solvers import RitzResult, rayleigh_ritz


class TrialSpaceModel(Protocol):
    """Maps a parameter vector to a trial basis with columns as vectors."""

    def __call__(self, mu: np.ndarray) -> Array: ...


class ParametricEigenproblem(Protocol):
    """Returns the operators ``(A, B)`` of ``A x = lambda B x`` at ``mu``."""

    def operators(self, mu: np.ndarray) -> tuple[OperatorLike, OperatorLike | None]: ...


def solve_with_model(
    model: TrialSpaceModel,
    A: OperatorLike,
    B: OperatorLike | None,
    mu: Any,
    k: int,
    *,
    which: str = "smallest",
    rank_rtol: float | None = None,
    dtype: DTypeLike | None = None,
    hermitian_tol: float | None = None,
) -> RitzResult:
    """Evaluate ``model(mu)`` and compute Ritz pairs from the returned basis.

    The output of the model is checked to be a finite two-dimensional array.
    All other arguments and exceptions are those of
    :func:`lrrkit.solvers.rayleigh_ritz`.
    """
    mu_array = as_vector(mu, "mu")
    basis = np.asarray(model(mu_array))
    if basis.dtype.kind not in "biufc":
        raise InvalidInputError(f"the model returned a non-numeric basis of dtype {basis.dtype}")
    return rayleigh_ritz(
        A, B, basis, k, which=which, rank_rtol=rank_rtol, dtype=dtype, hermitian_tol=hermitian_tol
    )


def solve_parametric(
    model: TrialSpaceModel,
    problem: ParametricEigenproblem,
    mu: Any,
    k: int,
    **kwargs: Any,
) -> RitzResult:
    """Solve a parametric problem with a trial space model at one parameter.

    ``problem.operators(mu)`` supplies ``A`` and ``B``; see
    :func:`solve_with_model` for the remaining arguments.
    """
    mu_array = as_vector(mu, "mu")
    A, B = problem.operators(mu_array)
    return solve_with_model(model, A, B, mu_array, k, **kwargs)


def _aligned_to(reference: Array, target: Array) -> Array:
    """Apply the unitary factor that brings the columns of ``target`` closest to ``reference``."""
    X, _, Yh = np.linalg.svd(reference.conj().T @ target)
    return target @ (Yh.conj().T @ X.conj().T)


@dataclass(frozen=True)
class LinearTrialSpaceModel:
    """Trial basis whose coefficients depend linearly on the parameter.

    The basis is ``library @ (intercept + sum_j mu_j weights[j])`` of shape
    ``(n, r)``: the coordinates of ``r`` basis vectors in a fixed library of
    ``m`` vectors are an affine function of the ``d`` parameters. This is
    the simplest learned trial space and a baseline for nonlinear models.

    Attributes
    ----------
    library
        Array of shape ``(n, m)``; columns need not be orthogonal.
    intercept
        Coordinates at ``mu = 0``, shape ``(m, r)``.
    weights
        Shape ``(d, m, r)``; ``weights[j]`` is the derivative with respect
        to ``mu_j``.
    """

    library: Array
    intercept: Array
    weights: Array

    def __post_init__(self) -> None:
        if self.library.ndim != 2:
            raise InvalidInputError("library must be a two-dimensional array")
        m = self.library.shape[1]
        if self.intercept.ndim != 2 or self.intercept.shape[0] != m:
            raise InvalidInputError(f"intercept must have shape ({m}, r)")
        r = self.intercept.shape[1]
        if self.weights.ndim != 3 or self.weights.shape[1:] != (m, r) or self.weights.shape[0] < 1:
            raise InvalidInputError(
                f"weights must have shape (d, {m}, {r}) with at least one parameter, "
                f"got {self.weights.shape}"
            )

    def __call__(self, mu: np.ndarray) -> Array:
        mu = as_vector(mu, "mu")
        if mu.shape[0] != self.weights.shape[0]:
            raise InvalidInputError(
                f"the model expects {self.weights.shape[0]} parameter(s), got {mu.shape[0]}"
            )
        coefficients = self.intercept + np.tensordot(mu, self.weights, axes=(0, 0))
        if not np.isfinite(coefficients).all():
            raise NumericalError("the linear trial space model produced non-finite coefficients")
        return self.library @ coefficients

    @classmethod
    def fit(
        cls,
        parameters: Any,
        targets: Any,
        library: Any | None = None,
        ridge: float = 0.0,
        align_targets: bool = True,
    ) -> LinearTrialSpaceModel:
        """Least-squares fit of the coordinate map on training samples.

        Parameters
        ----------
        parameters
            Training parameters, shape ``(N, d)``.
        targets
            One reference basis of shape ``(n, k)`` per training parameter,
            for example the ``k`` lowest eigenvectors of each training
            problem. All must have the same number of columns. Each target
            is aligned to the first one by a unitary factor before the fit,
            so the sign conventions of the eigensolver do not matter. The
            model reproduces a training target exactly when its library
            coordinates are an affine function of ``mu`` on the training
            set, which holds for example for ``d + 1`` training parameters
            in general position.
        library
            Fixed library of basis vectors. By default the training targets
            stacked column-wise, so that the library spans every target.
        ridge
            Nonnegative ridge parameter added to the normal equations.
        align_targets
            Align the columns of every target to those of the first one by
            a unitary factor before fitting. Eigensolvers return eigenvectors
            with arbitrary signs, which would otherwise cancel in the fitted
            averages. Pass ``False`` when the targets already share one sign
            convention and should be reproduced column by column.

        Returns
        -------
        LinearTrialSpaceModel
            The fitted model. Pass it to :func:`solve_with_model` to use it.
        """
        P = np.asarray(parameters, dtype=np.float64)
        if P.ndim != 2:
            raise InvalidInputError("parameters must be a two-dimensional array of shape (N, d)")
        if not np.isfinite(P).all():
            raise InvalidInputError("parameters contain NaN or infinite values")
        if ridge < 0:
            raise InvalidInputError("ridge must be nonnegative")
        target_list = [as_matrix(t, "target") for t in targets]
        if not target_list or len(target_list) != P.shape[0]:
            raise InvalidInputError(
                f"got {P.shape[0]} parameter(s) but {len(target_list)} target(s)"
            )
        widths = {Z.shape[1] for Z in target_list}
        if len(widths) != 1:
            raise InvalidInputError("all targets must have the same number of columns")
        # Eigensolvers fix eigenvectors only up to a unitary factor, which
        # differs between samples. Align every target to the first one so
        # that equal columns carry the same direction in every sample.
        if align_targets:
            first = target_list[0]
            target_list = [first] + [_aligned_to(first, Z) for Z in target_list[1:]]
        if library is None:
            library = np.hstack(target_list)
        L = as_matrix(library, "library").astype(np.float64, copy=False)
        if L.shape[0] != target_list[0].shape[0]:
            raise InvalidInputError("library and targets must have the same number of rows")
        # Coordinates of every target in the library, one row per sample.
        # One least-squares solve with every target as a block of right-hand sides.
        solved = np.linalg.lstsq(L, np.hstack(target_list), rcond=None)[0]
        Y = (
            solved.reshape(L.shape[1], len(target_list), -1)
            .transpose(1, 0, 2)
            .reshape(len(target_list), -1)
        )
        design = np.hstack([np.ones((P.shape[0], 1)), P])
        if ridge > 0:
            normal = design.T @ design + ridge * np.eye(design.shape[1])
            X = np.linalg.solve(normal, design.T @ Y)
        else:
            X = np.linalg.lstsq(design, Y, rcond=None)[0]
        shape = (L.shape[1], target_list[0].shape[1])
        return cls(library=L, intercept=X[0].reshape(shape), weights=X[1:].reshape(-1, *shape))


def torch_basis(module: Any, mu: np.ndarray) -> Array:
    """Evaluate a PyTorch module and return its output as a NumPy basis.

    ``module`` must map a tensor of shape ``(d,)`` to a tensor whose
    flattened leading axis enumerates the ``n`` degrees of freedom and whose
    last axis enumerates the ``m`` basis vectors; for example a module
    returning ``(n, m)`` or ``(sqrt(n), sqrt(n), m)``. The output is
    detached, moved to the CPU, and reshaped to ``(n, m)``. Requires
    ``lrrkit[torch]``.
    """
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "torch_basis requires PyTorch; install with 'pip install lrrkit[torch]'"
        ) from exc
    with torch.no_grad():
        tensor = torch.as_tensor(np.asarray(mu))
        out = module(tensor.to(next(module.parameters()).dtype))
    out = out.detach().cpu().numpy()
    return out.reshape(-1, out.shape[-1])


__all__ = [
    "LinearTrialSpaceModel",
    "ParametricEigenproblem",
    "TrialSpaceModel",
    "solve_parametric",
    "solve_with_model",
    "torch_basis",
]
