"""An almost rank-deficient trial basis: reported, gated, and not regularised.

The trial basis consists of five exact eigenvectors and a sixth column that
is a copy of the fourth plus a perturbation of size ``delta``. For small
``delta`` the basis is numerically rank deficient.

Two perturbations are compared. In the first the perturbation points along
the sixth exact eigenvector, so the sixth column converges to an eigenvector
as ``delta`` shrinks. In the second it points in a random direction, so the
column converges to a duplicate of the fourth eigenvector and carries no new
information.

lrrkit never adds a regulariser or returns values from an ill-posed basis on
its own: it reports the numerical rank and, by default, solves on the
independent directions only. Forcing all six columns into the solve is
possible through ``rank_rtol``; the condition number then shows why that is
a decision the caller must make. Below ``delta`` of about ``1e-8`` the sixth
column is roundoff rather than information, and forcing it into the solve
gives anything from a refusal to an inaccurate sixth Ritz value.

Run:  python examples/03_ill_conditioned_basis.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from common import FIGURE_DIR, save_example
from lrrkit import (
    InsufficientTrialSpaceError,
    LRRKitError,
    analyze_conditioning,
    rayleigh_ritz,
)
from lrrkit.benchmarks import Eigenproblem, reference_eigenpairs, weighted_laplacian_2d

NX = NY = 24
SEED = 3
K = 6
DELTAS = (1e-1, 1e-3, 1e-5, 1e-7, 1e-9, 1e-11, 1e-13)


FORCED_RTOL = 1e-28


def solve(
    problem: Eigenproblem, basis: np.ndarray, values: np.ndarray, rank_rtol: float | None
) -> dict:
    """Solve on ``basis``; a refusal is an outcome like any other."""
    try:
        result = rayleigh_ritz(problem.A, problem.B, basis, K, rank_rtol=rank_rtol)
    except InsufficientTrialSpaceError as error:
        return {
            "outcome": "InsufficientTrialSpaceError",
            "rank": error.rank,
            "error": None,
            "condition_number": None,
        }
    except LRRKitError as error:
        return {
            "outcome": type(error).__name__,
            "rank": None,
            "error": None,
            "condition_number": None,
        }
    error = float(np.max(np.abs(result.eigenvalues - values) / values))
    return {
        "outcome": "solved",
        "rank": result.rank,
        "error": error,
        "condition_number": result.condition_number,
    }


def main(outdir: Path) -> None:
    problem = weighted_laplacian_2d(NX, NY, seed=SEED)
    values, vectors = reference_eigenpairs(problem.A, problem.B, K)
    rng = np.random.default_rng(SEED + 100)
    noise = rng.standard_normal((problem.size, 1))
    noise -= vectors[:, :K] @ (vectors[:, :K].T @ (problem.B[:, None] * noise))
    noise /= np.linalg.norm(noise)

    rows = {"eigenvector": [], "random": []}
    for label, direction in (("eigenvector", vectors[:, [K - 1]]), ("random", noise)):
        for delta in DELTAS:
            basis = np.hstack([vectors[:, : K - 1], vectors[:, [K - 2]] + delta * direction])
            conditioning = analyze_conditioning(basis, problem.B)
            rows[label].append(
                {
                    "delta": delta,
                    "reported_rank": conditioning.rank,
                    "rank_deficient": conditioning.rank_deficient,
                    "default": solve(problem, basis, values, None),
                    "forced": solve(problem, basis, values, FORCED_RTOL),
                }
            )

    def column(label: str, mode: str, key: str) -> list[float]:
        return [row[mode][key] if row[mode][key] is not None else np.nan for row in rows[label]]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for label, style in (("eigenvector", "o-"), ("random", "s--")):
        axes[0].loglog(
            DELTAS, column(label, "default", "error"), style, label=f"{label}: default rank gate"
        )
        axes[0].loglog(
            DELTAS,
            column(label, "forced", "error"),
            style,
            fillstyle="none",
            label=f"{label}: all 6 columns",
        )
        axes[1].loglog(DELTAS, column(label, "forced", "condition_number"), style, label=label)
    axes[0].set_xlabel(r"perturbation $\delta$")
    axes[0].set_ylabel("max relative eigenvalue error")
    axes[0].set_title(f"Six lowest Ritz values, $k = {K}$; no marker: refused")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel(r"perturbation $\delta$")
    axes[1].set_ylabel("condition number of the normalised Gram matrix")
    axes[1].set_title(f"Cost of keeping all six columns (rank_rtol = {FORCED_RTOL:g})")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend()

    def cell(row: dict, mode: str, key: str) -> str:
        entry = row[mode]
        if entry[key] is None:
            return entry["outcome"].removesuffix("Error")
        return f"{entry[key]:.2e}"

    columns = (
        ("direction", lambda row, label: label),
        ("delta", lambda row, label: f"{row['delta']:.0e}"),
        ("rank", lambda row, label: str(row["reported_rank"])),
        ("error, default", lambda row, label: cell(row, "default", "error")),
        ("error, forced", lambda row, label: cell(row, "forced", "error")),
        ("cond, forced", lambda row, label: cell(row, "forced", "condition_number")),
    )
    print(" ".join(f"{name:>22}" for name, _ in columns))
    for label in rows:
        for row in rows[label]:
            print(" ".join(f"{format(row, label):>22}" for _, format in columns))
    save_example(
        "03_ill_conditioned_basis",
        fig,
        {
            "nx": NX,
            "ny": NY,
            "seed": SEED,
            "k": K,
            "deltas": list(DELTAS),
            "forced_rank_rtol": FORCED_RTOL,
        },
        {"runs": rows, "reference_eigenvalues": values},
        outdir,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=FIGURE_DIR)
    main(parser.parse_args().outdir)
