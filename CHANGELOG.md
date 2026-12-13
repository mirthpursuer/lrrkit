# Changelog

Changes follow [Semantic Versioning](https://semver.org/) and are grouped by
the kind of change.

## [Unreleased]

## [0.1.0] - unpublished

First coherent version of the library. It has not been released.

### Other

- The project is released under the MIT License.

### Added

- `rayleigh_ritz`: Ritz pairs of `A x = λ B x` from a trial basis with
  dense, sparse, diagonal, or callable operators, with a rank decision made
  before any projection and with no inverse of `A` or `B`.
- `b_orthonormalize`, `orthonormalize`, `gram`, `b_norm`,
  `b_orthogonality_error`, `gram_analysis`, `effective_rank`: symmetric
  orthonormalisation and Gram analysis in the `B` inner product.
- `principal_angles`: principal angles in the `B` inner product for bases of
  different dimension and rank, with sines computed from the projection
  residual.
- `analyze_representation`, `analyze_conditioning`, `analyze_ritz_pairs`:
  diagnostics at three levels, each returning a report with a summary.
- `compare_precisions`: the same solve in several floating types.
- `solve_with_model`, `solve_parametric`, `LinearTrialSpaceModel`,
  `torch_basis`: trial spaces produced by a callable model.
- Finite-difference benchmark problems with closed-form or reference
  solutions, including two parametric families.
- Plotting helpers for eigenvalue errors, principal angles, residuals, and
  condition numbers.
- Four example scripts with recorded figures and configurations, and a
  timing benchmark script.
