"""Internal representation of Hermitian operators.

Users never see this module. Public functions accept an operator as

* a dense ``(n, n)`` array,
* a length-``n`` real array, meaning a diagonal operator,
* any matrix-like object with ``shape`` and ``__matmul__`` (for example a
  SciPy sparse matrix), or
* a callable ``op(X)`` returning ``op @ X`` for an ``(n, m)`` array ``X``.

All operators are assumed Hermitian. Arrays and matrix-like objects are checked
for Hermiticity; callables cannot be checked and are trusted. ``lrrkit`` never
forms an inverse of an operator: it applies operators, and solves with ``B``
only through a Cholesky factorisation or a user-supplied solver.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
from numpy.typing import DTypeLike, NDArray

from lrrkit.exceptions import InvalidInputError, NotHermitianError

Array = NDArray[Any]
OperatorLike = Any


def default_hermitian_tolerance(dtype: np.dtype[Any], scale: float) -> float:
    """Roundoff-scaled tolerance for the Hermiticity check."""
    eps = (
        np.finfo(np.dtype(dtype)).eps if np.issubdtype(dtype, np.floating) else np.finfo(float).eps
    )
    return float(1e3 * eps * max(1.0, scale))


class Operator:
    """A Hermitian operator on ``C^n`` or ``R^n``."""

    def __init__(self, op: Any, n: int, name: str, hermitian_tol: float | None) -> None:
        self.name = name
        self.n = n
        self.hermitian_checked = False
        if isinstance(op, np.ndarray):
            if op.ndim == 1:
                self._kind = "diagonal"
            elif op.ndim == 2:
                self._kind = "dense"
            else:
                raise InvalidInputError(
                    f"operator {name!r} must be a matrix or a diagonal, got shape {op.shape}"
                )
            self._validate_array(op, hermitian_tol)
        elif callable(op):
            self._kind = "callable"
        elif hasattr(op, "shape") and hasattr(op, "__matmul__"):
            self._kind = "matrix"
            self._validate_matrix_like(op, hermitian_tol)
        else:
            raise InvalidInputError(
                f"operator {name!r} must be an array, a matrix-like object, or a callable, "
                f"got {type(op).__name__}"
            )
        self._op = op

    # -- validation ---------------------------------------------------------
    def _validate_array(self, op: Array, tol: float | None) -> None:
        if op.dtype.kind not in "biufc":
            raise InvalidInputError(f"operator {self.name!r} has non-numeric dtype {op.dtype}")
        if not np.isfinite(op).all():
            raise InvalidInputError(f"operator {self.name!r} contains NaN or infinite values")
        if self._kind == "diagonal":
            if op.shape[0] != self.n:
                raise InvalidInputError(
                    f"diagonal operator {self.name!r} has length {op.shape[0]}, expected {self.n}"
                )
            if np.iscomplexobj(op) and np.abs(op.imag).max(initial=0.0) > 0:
                raise InvalidInputError(
                    f"diagonal operator {self.name!r} must be real to be Hermitian"
                )
            self.hermitian_checked = True
            return
        if op.shape != (self.n, self.n):
            raise InvalidInputError(
                f"operator {self.name!r} has shape {op.shape}, expected ({self.n}, {self.n})"
            )
        scale = float(np.abs(op).max())
        deviation = float(np.abs(op - op.conj().T).max())
        limit = default_hermitian_tolerance(op.dtype, scale) if tol is None else tol
        if deviation > limit:
            raise NotHermitianError(self.name, deviation, limit)
        self.hermitian_checked = True

    def _validate_matrix_like(self, op: Any, tol: float | None) -> None:
        shape = tuple(op.shape)
        if shape != (self.n, self.n):
            raise InvalidInputError(
                f"operator {self.name!r} has shape {shape}, expected ({self.n}, {self.n})"
            )
        data = getattr(op, "data", None)
        if data is not None and not np.isfinite(data).all():
            raise InvalidInputError(f"operator {self.name!r} contains NaN or infinite values")
        try:
            scale = float(abs(op).max())
            deviation = float(abs(op - op.conj().T).max())
        except Exception:  # noqa: BLE001 - the check is best effort for foreign types
            return
        dtype = getattr(op, "dtype", np.dtype(float))
        limit = default_hermitian_tolerance(np.dtype(dtype), scale) if tol is None else tol
        if deviation > limit:
            raise NotHermitianError(self.name, deviation, limit)
        self.hermitian_checked = True

    # -- properties ---------------------------------------------------------
    @property
    def kind(self) -> str:
        """One of ``'dense'``, ``'diagonal'``, ``'matrix'``, ``'callable'``."""
        return self._kind

    @property
    def dtype(self) -> np.dtype[Any] | None:
        """Stored dtype, or ``None`` for callables whose precision is unknown."""
        if self._kind == "callable":
            return None
        return np.dtype(self._op.dtype)

    @property
    def can_solve(self) -> bool:
        """Whether ``solve`` is available without a user-supplied solver."""
        return self._kind in ("diagonal", "dense", "identity")

    # -- casting ------------------------------------------------------------
    def cast(self, dtype: np.dtype[Any]) -> Operator:
        """Return an operator whose stored data has ``dtype`` (callables unchanged)."""
        if self._kind == "identity" or self._kind == "callable":
            return self
        current = np.dtype(self._op.dtype)
        if current == dtype:
            return self
        casted = copy.copy(self)
        casted._op = self._op.astype(dtype)
        return casted

    # -- actions ------------------------------------------------------------
    def apply(self, X: Array) -> Array:
        """Return ``op @ X`` for ``X`` of shape ``(n, m)``."""
        if self._kind == "diagonal":
            Y = np.real(self._op)[:, None] * X
        else:
            Y = self._op(X) if self._kind == "callable" else self._op @ X
        Y = np.asarray(Y)
        if Y.shape != X.shape:
            raise InvalidInputError(
                f"operator {self.name!r} returned an array of shape {Y.shape}, expected {X.shape}"
            )
        if not np.isfinite(Y).all():
            raise InvalidInputError(f"operator {self.name!r} produced NaN or infinite values")
        return Y

    def solve(self, X: Array) -> Array:
        """Return ``op^{-1} @ X`` for an SPD stored operator."""
        if self._kind == "identity":
            return X
        if self._kind == "diagonal":
            d = np.real(self._op)
            if np.any(d <= 0):
                raise InvalidInputError(f"diagonal operator {self.name!r} is not positive definite")
            return X / d[:, None]
        if self._kind == "dense":
            d = self._op
            try:
                L = np.linalg.cholesky(d)
            except np.linalg.LinAlgError as exc:
                raise InvalidInputError(
                    f"operator {self.name!r} is not positive definite "
                    "(Cholesky factorisation failed)"
                ) from exc
            Y = np.linalg.solve(L, X)
            return np.linalg.solve(L.conj().T, Y)
        raise InvalidInputError(
            f"operator {self.name!r} cannot be solved with; pass solve_b explicitly "
            "for a sparse or callable mass operator"
        )


class IdentityOperator(Operator):
    _kind = "identity"

    def __init__(self, n: int, name: str = "I") -> None:
        self.name = name
        self.n = n
        self.hermitian_checked = True
        self._op = None
        self._kind = "identity"

    @property
    def dtype(self) -> np.dtype[Any] | None:
        return None

    def apply(self, X: Array) -> Array:
        return X

    def cast(self, dtype: np.dtype[Any]) -> Operator:
        return self


def as_operator(
    op: OperatorLike | None, n: int, name: str, hermitian_tol: float | None
) -> Operator:
    """Wrap ``op`` for a space of dimension ``n``; ``None`` means the identity."""
    if op is None:
        return IdentityOperator(n, f"identity ({name})")
    if isinstance(op, Operator):
        if op.n != n:
            raise InvalidInputError(f"operator {name!r} acts on dimension {op.n}, expected {n}")
        return op
    return Operator(op, n, name, hermitian_tol)


def as_matrix(basis: Any, name: str) -> Array:
    """Validate a basis-like argument with columns as vectors."""
    V = np.asarray(basis)
    if V.dtype.kind not in "biufc":
        raise InvalidInputError(f"{name!r} has non-numeric dtype {V.dtype}")
    if V.ndim != 2:
        raise InvalidInputError(
            f"{name!r} must be a two-dimensional array, got {V.ndim} dimension(s)"
        )
    if V.shape[0] < 1 or V.shape[1] < 1:
        raise InvalidInputError(
            f"{name!r} must have at least one row and one column, got shape {V.shape}"
        )
    if not np.isfinite(V).all():
        raise InvalidInputError(f"{name!r} contains NaN or infinite values")
    return V


def as_vector(values: Any, name: str) -> Array:
    """Validate a one-dimensional real-valued array."""
    x = np.asarray(values)
    if x.dtype.kind not in "iuf":
        raise InvalidInputError(f"{name!r} must be a real numeric array, got dtype {x.dtype}")
    if x.ndim != 1:
        raise InvalidInputError(f"{name!r} must be one-dimensional, got shape {x.shape}")
    if x.size == 0:
        raise InvalidInputError(f"{name!r} must not be empty")
    if not np.isfinite(x).all():
        raise InvalidInputError(f"{name!r} contains NaN or infinite values")
    return x


def resolve_dtype(dtype: DTypeLike | None, *parts: Array | Operator) -> np.dtype[Any]:
    """Return the working dtype: the common floating type of all inputs, or ``dtype``."""
    if dtype is not None:
        resolved = np.dtype(dtype)
        allowed = (
            np.float32,
            np.float64,
            np.longdouble,
            np.complex64,
            np.complex128,
            np.clongdouble,
        )
        if resolved.type not in allowed:
            raise InvalidInputError(
                f"dtype must be a single or double precision floating type, got {resolved}"
            )
        return resolved
    dtypes: list[np.dtype[Any]] = []
    for part in parts:
        d = part.dtype
        if d is None:
            continue
        if d.kind in "iub":
            d = np.dtype(np.float64)
        dtypes.append(d)
    return np.result_type(*dtypes) if dtypes else np.dtype(np.float64)


def roundoff(dtype: np.dtype[Any]) -> float:
    """Unit roundoff of ``dtype``."""
    return float(np.finfo(dtype).eps)


def check_projected_hermitian(
    M: Array, name: str, dtype: Any, tol: float | None, basis_condition: float = 1.0
) -> None:
    """Hermiticity check of ``Q^H M Q``, for operators whose full matrix is not seen.

    ``basis_condition`` is the condition number of the trial basis: the
    projection of a Hermitian operator inherits roundoff of that size.
    """
    scale = float(np.abs(M).max(initial=0.0))
    deviation = float(np.abs(M - M.conj().T).max(initial=0.0))
    limit = default_hermitian_tolerance(np.dtype(dtype), scale) if tol is None else tol
    limit *= max(1.0, float(basis_condition))
    if deviation > limit:
        raise NotHermitianError(name, deviation, limit)


def symmetrize(M: Array) -> Array:
    """Hermitian part of a square matrix."""
    return 0.5 * (M + M.conj().T)
