"""Optional Matplotlib plots for lrrkit results.

Every function takes ready-made numbers, draws on the given axes or on the
current ones, and returns the axes. The examples under ``examples/`` record
the configuration and seed that produced each figure.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike


def _pyplot() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "plotting requires Matplotlib; install with 'pip install lrrkit[viz]'"
        ) from exc
    return plt


def _axes(ax: Any):
    plt = _pyplot()
    if ax is None:
        _, ax = plt.subplots()
    return ax


def _as_dict(values: Mapping[str, ArrayLike] | ArrayLike, label: str) -> dict[str, ArrayLike]:
    if isinstance(values, Mapping):
        return dict(values)
    return {label: values}


def plot_eigenvalue_errors(
    reference: ArrayLike,
    approximations: Mapping[str, ArrayLike] | ArrayLike,
    *,
    ax: Any = None,
    label: str = "approximation",
) -> Any:
    """Plot the relative error of approximate eigenvalues against a reference.

    ``approximations`` maps a label to eigenvalues aligned with
    ``reference``. The error is ``|approx - ref| / max(1, |ref|)`` per
    eigenvalue index, on a symmetric logarithmic axis, so that an exactly
    reproduced eigenvalue is shown as zero rather than hidden.
    """
    ax = _axes(ax)
    ref = np.asarray(reference, dtype=np.float64)
    smallest = np.finfo(np.float64).tiny
    linthresh = np.inf
    for name, values in _as_dict(approximations, label).items():
        values = np.asarray(values, dtype=np.float64)
        if values.shape != ref.shape:
            raise ValueError(
                f"eigenvalues for {name!r} have shape {values.shape}, expected {ref.shape}"
            )
        error = np.abs(values - ref) / np.maximum(1.0, np.abs(ref))
        ax.plot(np.arange(1, ref.size + 1), error, marker="o", label=name)
        positive = error[error > 0]
        if positive.size:
            linthresh = min(linthresh, float(np.min(positive)))
    ax.set_yscale("symlog", linthresh=max(linthresh, smallest))
    ax.set_xlabel("eigenvalue index")
    ax.set_ylabel("relative eigenvalue error")
    ax.set_xticks(np.arange(1, ref.size + 1))
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    return ax


def plot_principal_angles(
    angles: Mapping[str, ArrayLike] | ArrayLike,
    *,
    ax: Any = None,
    degrees: bool = True,
    label: str = "basis",
) -> Any:
    """Plot principal angles in radians (or degrees) against their index."""
    ax = _axes(ax)
    for name, values in _as_dict(angles, label).items():
        theta = np.asarray(values, dtype=np.float64)
        if degrees:
            theta = np.degrees(theta)
        ax.plot(np.arange(1, theta.size + 1), theta, marker="o", label=name)
    ax.set_xlabel("principal angle index")
    ax.set_ylabel("principal angle [deg]" if degrees else "principal angle [rad]")
    ax.grid(True, alpha=0.3)
    ax.legend()
    return ax


def plot_residuals(
    residuals: Mapping[str, ArrayLike] | ArrayLike,
    *,
    ax: Any = None,
    label: str = "pairs",
) -> Any:
    """Plot relative residuals per pair on a logarithmic axis.

    Nonpositive entries cannot be shown on a log axis and are drawn at the
    smallest positive value in the data instead.
    """
    ax = _axes(ax)
    floor = np.inf
    for values in _as_dict(residuals, label).values():
        positive = np.asarray(values, dtype=np.float64)
        positive = positive[positive > 0]
        if positive.size:
            floor = min(floor, float(np.min(positive)))
    if not np.isfinite(floor):
        floor = 1.0
    for name, values in _as_dict(residuals, label).items():
        r = np.asarray(values, dtype=np.float64)
        ax.semilogy(np.arange(1, r.size + 1), np.where(r > 0, r, floor), marker="o", label=name)
    ax.set_xlabel("eigenpair index")
    ax.set_ylabel("relative residual")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    return ax


def plot_condition_numbers(
    condition_numbers: Mapping[str, float],
    *,
    ax: Any = None,
) -> Any:
    """Bar chart of condition numbers on a logarithmic axis.

    Infinite values are drawn as a hatched bar at the top of the axis and
    annotated with ``inf``.
    """
    ax = _axes(ax)
    labels = list(condition_numbers)
    values = np.array([condition_numbers[name] for name in labels], dtype=np.float64)
    finite = values[np.isfinite(values) & (values > 0)]
    top = float(finite.max() * 10.0) if finite.size else 1.0  # type: ignore[call-overload]
    drawn = np.where(np.isfinite(values) & (values > 0), values, top)
    bars = ax.bar(labels, drawn)
    for bar, value in zip(bars, values, strict=True):
        if not np.isfinite(value) or value <= 0:
            bar.set_hatch("//")
            ax.text(bar.get_x() + bar.get_width() / 2, top, "inf", ha="center", va="bottom")
    ax.set_yscale("log")
    ax.set_ylabel("Gram condition number")
    ax.grid(True, axis="y", which="both", alpha=0.3)
    return ax


__all__ = [
    "plot_condition_numbers",
    "plot_eigenvalue_errors",
    "plot_principal_angles",
    "plot_residuals",
]
