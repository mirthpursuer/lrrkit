# lrrkit

**Learned Rayleigh–Ritz Toolkit** — numerical building blocks for approximating
eigenpairs of Hermitian eigenvalue problems from a trial space, and for
checking how far the result can be trusted.

`lrrkit` solves `A x = λ B x` by Rayleigh–Ritz projection on a trial basis that
you supply or learn: a set of columns that need not be orthogonal, well scaled,
or linearly independent. It reports what it did with that basis and what the
resulting Ritz pairs are worth. It is a small NumPy and SciPy library with no
machine-learning dependency; a learned trial space is simply a callable that
returns a basis.

## Why

Rayleigh–Ritz is a few lines of dense linear algebra, and those lines hide most
of the failure modes:

- a trial basis with nearly dependent columns, whose projected problem is
  solved but meaningless;
- a residual that is small because the Ritz pair is a genuine Ritz pair, which
  says nothing about how close it is to an eigenvector;
- a mass matrix that is inverted, regularised, or replaced by an absolute value
  to make a decomposition go through;
- a subspace distance computed from an unnormalised cross-Gram matrix, or a
  sine computed as `sqrt(1 - cos²)` once `cos` has rounded to one.

`lrrkit` implements each step so that these situations are either handled
correctly or reported, never silently regularised. SciPy (`scipy.linalg.eigh`,
`scipy.sparse.linalg.eigsh`) remains the right tool to solve a problem exactly.
`lrrkit` is for the case where you have a subspace — from coarse-grid solves,
from a reduced model, from a neural network, from a previous parameter value —
and want to know what it gives you and how reliable that is.

## Installation

```bash
python -m pip install -e ".[dev]"     # from a checkout; not yet on PyPI
```

Requires Python 3.10 or later, NumPy and SciPy. Plotting helpers need
`matplotlib` (`pip install ".[viz]"`); a PyTorch helper needs `torch`
(`pip install ".[torch]"`). The core runs on CPU without either.

## Quick start

```python
import numpy as np
from lrrkit import rayleigh_ritz, analyze_ritz_pairs, analyze_conditioning
from lrrkit.benchmarks import weighted_laplacian_2d

problem = weighted_laplacian_2d(40, 40, seed=1)  # -Δu = λ ρ u, A x = λ B x
rng = np.random.default_rng(0)
basis = rng.standard_normal((problem.size, 30))  # any (n, m) array, m >= k

report = analyze_conditioning(basis, problem.B)  # rank, conditioning, defects
print(report.summary())

result = rayleigh_ritz(problem.A, problem.B, basis, k=6)
pairs = analyze_ritz_pairs(problem.A, problem.B, result.eigenvalues, result.eigenvectors, basis)
print(pairs.summary())
```

`A` may be a dense array, a sparse matrix, a one-dimensional diagonal, or a
callable `A(X)` returning `A @ X`. `B` takes the same forms, or `None` for the
standard problem. No inverse of `A` or `B` is formed.

## What is checked, and at which level

Results are reported at three levels. Each answers a different question and
needs different inputs.

| Level | Question | Needs a reference? | Routine |
|---|---|---|---|
| **Representation** | Does the trial space contain the target eigenspace? | Yes | `analyze_representation` |
| **Conditioning** | Is the basis usable numerically? | No | `analyze_conditioning` |
| **Compatibility** | Are the pairs consistent with the equation and the trial space? | No | `analyze_ritz_pairs` |

The two reference-free levels are the ones available in a large problem.
A small residual shows that a pair is a genuine Ritz pair; for a `B`-normalised
vector it bounds the eigenvalue error through `|θ − λ| ≤ ‖r‖_{B⁻¹}` only when the right eigenvalue
is known to be the one being approximated, and it never bounds the eigenvector
error without a gap. `lrrkit` reports the residual and says nothing stronger.
See [docs/diagnostics.md](docs/diagnostics.md) for what each quantity means.

## Trial spaces from a model

A trial space model is any callable mapping a parameter to a basis. lrrkit
validates its output and runs the same solver and diagnostics.

```python
from lrrkit.models import LinearTrialSpaceModel, solve_parametric
from lrrkit.benchmarks import ParametricSchrodinger2D

problem = ParametricSchrodinger2D(28, 28, [[0.3, 0.3], [0.7, 0.6]])
training = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
targets = [problem.reference(mu, 4)[1] for mu in training]

model = LinearTrialSpaceModel.fit(training, targets)  # affine in mu, least squares
result = solve_parametric(model, problem, [0.5, 0.5], k=4)
```

`LinearTrialSpaceModel` is a baseline with no hidden layers. A PyTorch module
can be wrapped with `lrrkit.models.torch_basis`; lrrkit does not depend on
PyTorch and prescribes no architecture.

## Numerical behaviour

- **Rank is decided before anything is projected.** Columns are prescaled,
  the `B`-Gram matrix is formed, and eigenvalues below `rank_rtol` times the
  largest are discarded. The default is `max(1e-10, 1e3 * eps)`.
- **Orthonormalisation is symmetric (Löwdin)**, with a second pass after
  whitening, so that a badly scaled but independent basis stays usable.
- **Principal angles are computed in the `B` inner product** after
  orthonormalising both bases; they are invariant under invertible changes of
  either basis and defined for different dimensions and ranks. Sines come from
  the projection residual, which keeps small angles accurate when the cosines
  have already rounded to one.
- **Assumptions are checked, not repaired.** A non-Hermitian operator or a
  mass matrix that is not positive semidefinite on the trial space raises;
  nothing is symmetrised, shifted, or clamped. A callable operator, whose
  matrix is never seen, is checked through its projection on the trial space.
- **Precision is explicit.** The working type is the common type of the
  inputs unless `dtype` is given; `compare_precisions` runs the same solve in
  several types.

Errors are separated by cause:

| Exception | Meaning |
|---|---|
| `InvalidInputError` | An argument violates the documented assumptions (shape, finiteness, `k`). |
| `NotHermitianError` | An operator that must be Hermitian is not, within tolerance. |
| `NotPositiveDefiniteError` | `B` is not positive semidefinite on the trial space. |
| `InsufficientTrialSpaceError` | The numerical rank of the basis is below the number of Ritz pairs requested. |
| `IllConditionedError` | The projected problem is too ill-conditioned to solve reliably. |
| `NumericalError` | A floating-point result is inconsistent with exact arithmetic. |

All derive from `LRRKitError`.

## Examples

Each script in [`examples/`](examples) prints its configuration and results and
writes a figure together with a JSON record of the numbers shown.

```bash
python examples/01_basic_rayleigh_ritz.py        # convergence on a weighted Laplacian
python examples/02_principal_angles.py           # coverage in the mass inner product; small sines
python examples/03_ill_conditioned_basis.py      # a near rank-deficient basis, gated and forced
python examples/04_learned_trial_space.py        # an affine trial space model on a parametric problem
```

Recorded output is in [`examples/figures/`](examples/figures). Timings are
produced by `benchmarks/run_benchmarks.py` and written to
`benchmarks/RESULTS.md`.

## Relationship to SciPy

lrrkit calls `numpy.linalg` and `scipy.linalg` for the dense reduced problems
and `scipy.sparse.linalg.eigsh` for reference solutions of the benchmark
problems. It does not replace them. It adds the layer around the reduced
solve: orthonormalisation with a rank decision, diagnostics, and the interface
to trial space models.

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest
python -m ruff check .
python -m mypy
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow and
[docs/api.md](docs/api.md) for the API. Test and coverage numbers from the
last run are in [docs/development/validation_report.md](docs/development/validation_report.md).

## Status

Version 0.1.0, alpha. The core numerical routines are tested against closed-form
and SciPy references; the API may change before 1.0. The project has no public
release history yet.

## License

Released under the [MIT License](LICENSE). The provenance of the code is documented in [PROVENANCE.md](PROVENANCE.md).
