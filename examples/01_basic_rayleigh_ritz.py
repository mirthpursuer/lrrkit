"""Rayleigh-Ritz on a generalized eigenproblem with a non-orthogonal trial basis.

Problem:  -Delta u = lambda rho(x) u  on the unit square with u = 0 on the
boundary, where rho is a fixed positive random field. This is A x = lambda B x
with a symmetric sparse A and a diagonal mass matrix B.

Trial space: tensor-product sine modes sin(a pi x) sin(b pi y). They are
eigenvectors of the unweighted Laplacian but not of this operator, so the Ritz
values converge as more modes are added. A random basis of the same size is
shown for comparison.

Run:  python examples/01_basic_rayleigh_ritz.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from common import FIGURE_DIR, save_example, sine_modes
from lrrkit import analyze_ritz_pairs, rayleigh_ritz
from lrrkit.benchmarks import reference_eigenpairs, weighted_laplacian_2d
from lrrkit.visualization import plot_eigenvalue_errors, plot_residuals

NX = NY = 40
SEED = 1
K = 6
SIZES = (6, 12, 20, 30, 42)
DETAILED_SIZE = 30


def main(outdir: Path) -> None:
    problem = weighted_laplacian_2d(NX, NY, seed=SEED)
    reference, _ = reference_eigenpairs(problem.A, problem.B, K)
    rng = np.random.default_rng(SEED + 100)
    n = problem.size

    rows = {"sine": [], "random": []}
    detailed = {}
    for m in SIZES:
        for label, basis in (
            ("sine", sine_modes(NX, NY, m)),
            ("random", rng.standard_normal((n, m))),
        ):
            result = rayleigh_ritz(problem.A, problem.B, basis, K)
            error = np.abs(result.eigenvalues - reference) / reference
            report = analyze_ritz_pairs(
                problem.A, problem.B, result.eigenvalues, result.eigenvectors, basis
            )
            rows[label].append(
                {
                    "size": m,
                    "max_eigenvalue_error": float(error.max()),
                    "max_relative_residual": report.max_relative_residual,
                    "condition_number": result.condition_number,
                }
            )
            if m == DETAILED_SIZE:
                detailed[label] = (result.eigenvalues, report)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), layout="constrained")
    for label, marker in (("sine", "o-"), ("random", "s--")):
        sizes = [row["size"] for row in rows[label]]
        axes[0].loglog(
            sizes, [row["max_eigenvalue_error"] for row in rows[label]], marker, label=label
        )
    axes[0].set_xscale("log")
    axes[0].set_xticks(list(SIZES), [str(m) for m in SIZES])
    axes[0].minorticks_off()
    axes[0].set_xlabel("number of trial vectors $m$")
    axes[0].set_ylabel("max relative eigenvalue error")
    axes[0].set_title(f"Convergence, $k = {K}$")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend()

    plot_eigenvalue_errors(
        reference,
        {label: detailed[label][0] for label in detailed},
        ax=axes[1],
    )
    axes[1].set_title(f"Error per eigenvalue, $m = {DETAILED_SIZE}$")

    plot_residuals(
        {label: detailed[label][1].relative_residuals for label in detailed},
        ax=axes[2],
    )
    axes[2].set_title(f"Relative residual, $m = {DETAILED_SIZE}$")

    print(f"{'basis':>8} {'m':>3} {'eigenvalue error':>18} {'relative residual':>18} {'cond':>10}")
    for label in rows:
        for row in rows[label]:
            print(
                f"{label:>8} {row['size']:>3} {row['max_eigenvalue_error']:>18.3e} "
                f"{row['max_relative_residual']:>18.3e} {row['condition_number']:>10.2e}"
            )
    save_example(
        "01_basic_rayleigh_ritz",
        fig,
        {"nx": NX, "ny": NY, "seed": SEED, "k": K, "sizes": list(SIZES)},
        {"convergence": rows, "reference_eigenvalues": reference},
        outdir,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=FIGURE_DIR)
    main(parser.parse_args().outdir)
