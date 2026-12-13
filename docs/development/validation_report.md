# Validation report

Numbers in this report come from runs executed on 2026-12-13 on one Linux
x86_64 machine (Python 3.12, NumPy 2.5.5, SciPy 1.18.1) with
`OPENBLAS_NUM_THREADS=8`. They are a record for that machine, not a
performance claim.

## Test suite

Command: `OPENBLAS_NUM_THREADS=8 python -m pytest`

| Run | Passed | Failed | Errors | Skipped | Wall time |
|---|---:|---:|---:|---:|---:|
| 1 | 84 | 0 | 0 | 0 | 22.2 s |
| 2 (repeated to check for flaky tests) | 84 | 0 | 0 | 0 | 10.1 s |

The suite contains unit, integration, and regression tests with fixed seeds,
plus two documentation checks: every exported name must appear in
`docs/api.md`, and the Python blocks of the README are executed.

## Coverage

Command: `python -m pytest` with the `--cov=lrrkit` option set in
`pyproject.toml` (branch coverage on).

| Module | Statements | Missed | Cover |
|---|---:|---:|---:|
| `lrrkit/_operators.py` | 186 | 16 | 89% |
| `lrrkit/benchmarks/_build.py` | 132 | 8 | 90% |
| `lrrkit/benchmarks/parametric.py` | 70 | 5 | 90% |
| `lrrkit/diagnostics/__init__.py` | 157 | 2 | 98% |
| `lrrkit/exceptions.py` | 23 | 0 | 96% |
| `lrrkit/models/__init__.py` | 86 | 13 | 84% |
| `lrrkit/solvers/__init__.py` | 90 | 2 | 98% |
| `lrrkit/stability/__init__.py` | 78 | 2 | 97% |
| `lrrkit/subspace/__init__.py` | 220 | 11 | 92% |
| `lrrkit/visualization/__init__.py` | 86 | 1 | 96% |
| **Total** | 1146 | 60 | **93%** |

The uncovered lines are mostly argument validation branches and the PyTorch
helper, which needs an optional dependency that was not installed.

## Static checks

| Command | Result |
|---|---|
| `python -m ruff check .` | All checks passed |
| `python -m ruff format --check .` | 50 files already formatted |
| `python -m mypy` | No issues found in 13 source files |

## Examples

The four scripts in `examples/` were executed; each exited with status 0 and
wrote a figure and a JSON record to `examples/figures/`.

## Benchmark

`benchmarks/run_benchmarks.py` was executed with 8 BLAS threads. The timings
are recorded in `benchmarks/RESULTS.md` and `benchmarks/results.json`.

## Build and clean installation

| Step | Result |
|---|---|
| `python -m build` | Wheel and source distribution built |
| Wheel installed in a new empty virtual environment | All subpackages import; `py.typed` present |
| Test suite from the unpacked source distribution, against the installed wheel | 84 passed |
| Examples from the unpacked source distribution, outside the checkout | All four exited with status 0 |

## What was not verified

- The continuous integration workflow was written but not executed on a
  hosted service.
- Only Python 3.12 was run locally. The other versions in the workflow
  (3.10, 3.11, 3.13) are untested.
- The PyTorch helper (`lrrkit.models.torch_basis`) was not exercised.
- Timing figures were measured on one machine only.
