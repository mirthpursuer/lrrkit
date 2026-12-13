"""A learned trial space for a parametric eigenproblem.

Problem:  -Delta psi + V(x, mu) psi = E psi  on the unit square, where ``mu``
in ``[0, 1]^2`` opens one of two potential wells. The low eigenstates
localise in the open wells, so the eigenspace of interest moves with ``mu``.

A trial space model maps ``mu`` to a basis. The one used here is the simplest
possible: the coordinates in a fixed library are affine in ``mu``, fitted by
least squares to reference eigenspaces at three training parameters. No
neural network is involved; any callable with the same signature could be
used in its place.

Along the segment from ``mu = (0, 1)`` to ``mu = (1, 0)``, the model basis is
compared with two baselines of the same size: a fixed basis, optimal at
``mu = (0, 0)``, and a random basis.

Run:  python examples/04_learned_trial_space.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from common import FIGURE_DIR, save_example
from lrrkit import analyze_representation, rayleigh_ritz
from lrrkit.benchmarks import ParametricSchrodinger2D
from lrrkit.models import LinearTrialSpaceModel

NX = NY = 28
CENTERS = [[0.3, 0.3], [0.7, 0.6]]
SEED = 4
K = 4
TRAINING = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
PATH = np.linspace(0.0, 1.0, 9)


def main(outdir: Path) -> None:
    problem = ParametricSchrodinger2D(NX, NY, CENTERS)
    training = np.array(TRAINING)
    targets = [problem.reference(mu, K)[1] for mu in training]
    model = LinearTrialSpaceModel.fit(training, targets)
    rng = np.random.default_rng(SEED)
    random_basis = rng.standard_normal((NX * NY, model.intercept.shape[1]))
    fixed_basis = targets[0]

    rows = {label: [] for label in ("learned", "fixed", "random")}
    for t in PATH:
        mu = np.array([t, 1.0 - t])
        A, B = problem.operators(mu)
        reference, vectors = problem.reference(mu, K)
        for label, basis in (
            ("learned", model(mu)),
            ("fixed", fixed_basis),
            ("random", random_basis),
        ):
            result = rayleigh_ritz(A, B, basis, K)
            error = np.abs(result.eigenvalues - reference) / reference
            coverage = analyze_representation(basis, vectors[:, :K], B).max_sin_theta
            rows[label].append(
                {
                    "t": float(t),
                    "max_eigenvalue_error": float(error.max()),
                    "eigenvalue_errors": error,
                    "max_sin_theta": coverage,
                }
            )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for label, style in (("learned", "o-"), ("fixed", "s--"), ("random", "^:")):
        t = [row["t"] for row in rows[label]]
        axes[0].semilogy(
            t, [row["max_eigenvalue_error"] for row in rows[label]], style, label=label
        )
        axes[1].semilogy(t, [row["max_sin_theta"] for row in rows[label]], style, label=label)
    for ax, title, ylabel in (
        (axes[0], "Ritz values along the path", "max relative eigenvalue error"),
        (axes[1], "Coverage of the reference eigenspace", r"$\max_j \sin\theta_j$"),
    ):
        ax.set_xlabel(r"$t$, with $\mu = (t, 1 - t)$")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()

    print(f"{'basis':>8}  " + " ".join(f"{'t=' + format(row, '.2f'):>10}" for row in PATH))
    for label, runs in rows.items():
        print(f"{label:>8}  " + " ".join(f"{row['max_eigenvalue_error']:>10.2e}" for row in runs))
    save_example(
        "04_learned_trial_space",
        fig,
        {
            "nx": NX,
            "ny": NY,
            "centers": CENTERS,
            "depth": problem.depth,
            "width": problem.width,
            "seed": SEED,
            "k": K,
            "training_parameters": list(TRAINING),
            "path": PATH,
            "library_size": int(model.intercept.shape[0]),
        },
        {"runs": rows},
        outdir,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=FIGURE_DIR)
    main(parser.parse_args().outdir)
