"""Principal angles: how much of a target eigenspace does a trial space cover?

Left:  the trial space is spanned by the first ``m`` Dirichlet sine modes and
       the target is the eigenspace of the six lowest modes of a weighted
       Laplacian. The angles are measured in the mass inner product, which is
       the one the eigenproblem is posed in, and for comparison in the
       Euclidean inner product.

Right: accuracy of the sines for nearly identical spaces. The naive formula
       ``sqrt(1 - cos^2)`` loses all accuracy once ``cos`` rounds to one,
       which happens early in single precision; lrrkit computes the sines from
       a projection residual instead.

Run:  python examples/02_principal_angles.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from common import FIGURE_DIR, save_example, sine_modes
from lrrkit import analyze_representation, principal_angles
from lrrkit.benchmarks import reference_eigenpairs, weighted_laplacian_2d

NX = NY = 30
SEED = 2
K = 6
SIZES = (6, 9, 12, 16, 20, 25, 30)
SEPARATIONS = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7)


def small_angle_errors(separations: tuple[float, ...]) -> dict[str, list[float]]:
    n, p = 200, 6
    rng = np.random.default_rng(SEED + 100)
    U = rng.standard_normal((n, p))
    perturbation = rng.standard_normal((n, p))
    exact, library_single, naive_single = [], [], []
    for eps in separations:
        W = U + eps * perturbation
        truth = principal_angles(U, W).sines
        single = principal_angles(
            U.astype(np.float32), W.astype(np.float32), dtype=np.float32
        ).sines
        # The textbook computation, carried out in single precision.
        Qu = np.linalg.qr(U.astype(np.float32))[0]
        Qw = np.linalg.qr(W.astype(np.float32))[0]
        cos = np.linalg.svd(Qu.T @ Qw, compute_uv=False)
        naive = np.sqrt(np.clip(1.0 - cos**2, 0.0, None))
        exact.append(float(np.max(truth)))
        library_single.append(float(np.max(np.abs(single - truth))))
        naive_single.append(float(np.max(np.abs(naive - truth))))
    return {
        "largest_exact_sine": exact,
        "lrrkit_float32_error": library_single,
        "naive_float32_error": naive_single,
    }


def main(outdir: Path) -> None:
    problem = weighted_laplacian_2d(NX, NY, seed=SEED)
    _, target = reference_eigenpairs(problem.A, problem.B, K)

    rows = {"mass": [], "euclidean": []}
    for m in SIZES:
        trial = sine_modes(NX, NY, m)
        for label, mass in (("mass", problem.B), ("euclidean", None)):
            report = analyze_representation(trial, target, mass)
            rows[label].append({"size": m, "max_sin_theta": report.max_sin_theta})

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for label, marker in (("mass", "o-"), ("euclidean", "s--")):
        axes[0].semilogy(SIZES, [row["max_sin_theta"] for row in rows[label]], marker, label=label)
    axes[0].set_xlabel("number of trial vectors $m$")
    axes[0].set_ylabel(r"$\max_j \sin\theta_j$ over the target space")
    axes[0].set_title(f"Coverage of the lowest {K} eigenvectors")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend()

    small = small_angle_errors(SEPARATIONS)
    axes[1].loglog(SEPARATIONS, small["largest_exact_sine"], "k:", label="true sine")
    axes[1].loglog(SEPARATIONS, small["lrrkit_float32_error"], "o-", label="lrrkit, float32")
    axes[1].loglog(
        SEPARATIONS, small["naive_float32_error"], "s--", label=r"$\sqrt{1-\cos^2}$, float32"
    )
    axes[1].set_xlabel(r"perturbation size $\varepsilon$ (relative to $\|U\|$)")
    axes[1].set_ylabel("largest error in the sines")
    axes[1].set_title("Sines of small angles")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend()

    print(f"{'metric':>10} {'m':>3} {'max sin(theta)':>16}")
    for label in rows:
        for row in rows[label]:
            print(f"{label:>10} {row['size']:>3} {row['max_sin_theta']:>16.3e}")
    for name, values in small.items():
        print(f"{name:>28}: " + " ".join(f"{value:.2e}" for value in values))
    save_example(
        "02_principal_angles",
        fig,
        {
            "nx": NX,
            "ny": NY,
            "seed": SEED,
            "k": K,
            "sizes": list(SIZES),
            "separations": list(SEPARATIONS),
        },
        {"coverage": rows, "small_angles": small},
        outdir,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=FIGURE_DIR)
    main(parser.parse_args().outdir)
