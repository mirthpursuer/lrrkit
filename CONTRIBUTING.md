# Contributing

Thank you for considering a contribution. `lrrkit` is a small numerical
library, so correctness and clarity matter more than features.

## Before you start

- Open an issue for anything larger than a typo, so that the design can be
  discussed first.
- Reports of wrong numerical results are the most valuable kind of issue.
  Please include a minimal script, the expected value and its source (a
  closed form, an independent solver, or a reference in the literature), and
  the versions of Python, NumPy, and SciPy.
- The project has no license yet. Until one is chosen by the owner, no
  contribution can be merged into a released version; see
  `RELEASE_CHECKLIST.md`.

## Development setup

```bash
python -m pip install -e ".[dev]"
python -m pytest
python -m ruff check .
python -m ruff format .
python -m mypy
```

The test suite turns warnings into errors and reports coverage. It should
pass without network access and in a few minutes. If BLAS uses many
threads on a large shared machine, set `OPENBLAS_NUM_THREADS=4`; without it,
thread oversubscription can make the small dense test problems many times
slower.

## What a change should contain

- **Numerics.** A new or changed routine comes with a test against an
  independent reference: a closed form, a differently derived computation, or
  SciPy. A test that only checks a routine against itself does not count.
  State the assumptions the routine relies on in its docstring.
- **Errors.** Violated assumptions raise one of the exceptions in
  `lrrkit.exceptions`; nothing is regularised, clamped, or silently
  replaced to make a computation succeed.
- **Precision.** New routines accept `dtype` and carry it through, in the
  way the existing routines do.
- **Public API.** Every public name is exported in `__all__`, type
  annotated, documented in `docs/api.md`, and covered by a test. A test
  checks that the documentation lists every exported name.
- **Style.** Ruff and mypy pass. Docstrings follow NumPy's format. Avoid
  comments that restate the code; keep the ones that explain a constraint.
- **No new dependencies** in the core. Optional dependencies go into an
  extra in `pyproject.toml` and the code that needs them must import them
  lazily.

Do not add benchmark data, model checkpoints, or figures that you cannot
regenerate with a script in the repository.

## Pull requests

1. Fork, create a branch, and make the change with its tests.
2. Add a line to `CHANGELOG.md` under *Unreleased*.
3. Check that `python -m pytest`, `python -m ruff check .`, and
   `python -m mypy` pass.
4. Describe what the change does and how you convinced yourself that the
   numerics are right.

By contributing you agree that your contribution will be distributed under
the license the project owner chooses, once one is chosen. Do not include
code from other projects unless its license is compatible and its origin is
recorded in `PROVENANCE.md`.
