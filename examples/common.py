"""Shared helpers for the example scripts.

Each example writes one figure and one JSON record next to it. The record
holds the configuration, the seeds, and the numbers that the script prints,
so that a reported result can be traced back to the run that produced it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

FIGURE_DIR = Path(__file__).resolve().parent / "figures"


def encode(value: Any) -> Any:
    """Convert NumPy scalars and arrays to plain JSON types."""
    if isinstance(value, np.ndarray):
        return encode(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): encode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(item) for item in value]
    return value


def sine_modes(nx: int, ny: int, count: int) -> np.ndarray:
    """First ``count`` Dirichlet sine modes on an ``nx * ny`` interior grid."""
    x = (np.arange(nx) + 1) / (nx + 1)
    y = (np.arange(ny) + 1) / (ny + 1)
    modes = sorted(
        ((a, b) for a in range(1, nx + 1) for b in range(1, ny + 1)),
        key=lambda ab: (ab[0] ** 2 + ab[1] ** 2, ab[0]),
    )
    columns = [
        np.sin(a * np.pi * x)[:, None] * np.sin(b * np.pi * y)[None, :] for a, b in modes[:count]
    ]
    return np.array(columns).reshape(len(columns), nx * ny).T


def save_example(
    name: str, figure: Any, config: dict[str, Any], results: dict[str, Any], outdir: Path
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    png = outdir / f"{name}.png"
    figure.savefig(png, dpi=150, bbox_inches="tight")
    record = outdir / f"{name}.json"
    record.write_text(
        json.dumps(encode({"example": name, "config": config, "results": results}), indent=2) + "\n"
    )
    print(f"figure : {png}")
    print(f"record : {record}")
