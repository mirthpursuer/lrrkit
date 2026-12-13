# API reference

Every name below is imported from `lrrkit` or one of its subpackages. All
routines accept bases as two-dimensional arrays with the vectors as columns
and return frozen dataclasses; nothing is modified in place.

## Operators

`A` and `B` can be given in four forms:

| Form | Example | Use |
|---|---|---|
| Dense array | `A` of shape `(n, n)` | small problems |
| Diagonal | one-dimensional array of length `n` | lumped mass matrices |
| Matrix-like | any object with `@` and `.shape`, such as a SciPy sparse matrix | large sparse problems |
| Callable | `A(X)` returning `A @ X` for `X` of shape `(n, m)` | matrix-free operators |

`B=None` denotes the standard problem `A x = λ x`. Hermiticity is checked
before use, and `B` must be Hermitian positive definite on the trial space.
No routine forms the inverse of `A` or `B`; the reduced problem is solved
through a Cholesky factorisation of `Qᴴ B Q`, which is the identity up to
roundoff.

Stored operators are checked for Hermiticity before use. A callable cannot
be checked directly, so the check is applied to the projected matrix
`Qᴴ M Q`: a callable whose projection is not Hermitian within `hermitian_tol`
(default `1e3 * eps * max(1, max |Qᴴ M Q|)`) raises `NotHermitianError`
instead of being replaced by its Hermitian part.

### Common keyword arguments

| Name | Meaning |
|---|---|
| `rank_rtol` | Relative threshold on the eigenvalues of the normalised `B`-Gram matrix. Eigenvalues below `rank_rtol * largest` are discarded. Default `max(1e-10, 1e3 * eps)` in the working type. |
| `dtype` | Working floating type. Default: the common type of the inputs. |
| `hermitian_tol` | Absolute tolerance for the Hermiticity check `‖M − Mᴴ‖`. Default depends on the norm of the operator. |

## Solver — `lrrkit.rayleigh_ritz`

```python
rayleigh_ritz(A, B, basis, k, *, which="smallest", rank_rtol=None,
              dtype=None, hermitian_tol=None) -> RitzResult
```

Computes the `k` smallest (`"smallest"`) or largest (`"largest"`) Ritz pairs.
`basis` has shape `(n, m)` with `m >= k`; a `BOrthonormalBasis` from an
earlier call is reused as is. The result is in ascending order.

`RitzResult` fields: `eigenvalues` `(k,)`, `eigenvectors` `(n, k)` and
`B`-orthonormal, `b_eigenvectors`, `coefficients` `(rank, k)`, `basis`,
`reduced_a`, `reduced_b`, `k`, `dtype`; properties `rank`,
`condition_number`, `b_orthogonality_error`.

Raises `InsufficientTrialSpaceError` when the numerical rank is below `k`,
`IllConditionedError` when the Cholesky factorisation of the projected mass
matrix fails, `NumericalError` when the reduced eigensolver does not converge.

## Subspaces — `lrrkit.subspace`

```python
b_orthonormalize(basis, B=None, *, rank_rtol=None, dtype=None,
                 hermitian_tol=None) -> BOrthonormalBasis
orthonormalize(basis, *, rank_rtol=None, dtype=None) -> BOrthonormalBasis
```

Symmetric (Löwdin) orthonormalisation. Columns are prescaled, columns with
zero `B`-norm are removed, the rank is decided, and the retained space is
whitened in two passes. `orthonormalize` is the Euclidean case.

`BOrthonormalBasis` fields: `basis` `Q`, `b_basis` `B Q`, `rank`,
`input_columns`, `zero_norm_columns`, `gram_eigenvalues` (ascending),
`retained` mask, `condition_number`; properties `truncated`,
`b_orthogonality_error`.

```python
gram(basis, B=None, *, dtype=None, hermitian_tol=None) -> Array        # Vᴴ B V
b_norm(basis, B=None) -> Array                                         # B-norm of each column
b_orthogonality_error(basis, B=None, *, norm="fro", dtype=None,
                      hermitian_tol=None) -> float                     # ‖Vᴴ B V − I‖ / sqrt(m)
gram_analysis(basis, B=None, *, rank_rtol=None, dtype=None,
              hermitian_tol=None) -> GramAnalysis
effective_rank(M, rtol=None, *, return_singular_values=False) -> int | tuple[int, Array]
```

`effective_rank` counts singular values above `rtol` times the largest, with
the `numpy.linalg.matrix_rank` default. It is stated in singular values and
is therefore stricter than the Gram-eigenvalue criterion used by
`b_orthonormalize`.

`GramAnalysis` fields: `gram`, `eigenvalues`, `condition_number`,
`normalized_eigenvalues`, `normalized_condition_number`, `rank`,
`positive_semidefinite`.

```python
principal_angles(left, right, B=None, *, rank_rtol=None, dtype=None,
                 hermitian_tol=None) -> PrincipalAngles
```

Principal angles in the `B` inner product. Both inputs are orthonormalised
first, so the result depends only on the two subspaces and holds for unequal
dimensions, non-orthogonal columns, and rank deficiency.

`PrincipalAngles` fields: `angles` in radians, ascending, one per dimension
of the larger space, with `π/2` for directions the smaller space cannot
contain; `cosines` and `sines` of the first `min(p, q)` angles;
`left_rank`, `right_rank`; properties `max_sin`, `rms_sin`,
`grassmann_distance`.

## Diagnostics — `lrrkit.diagnostics`

Each function returns a frozen report with a `summary()` method.

```python
analyze_representation(basis, target, B=None, *, rank_rtol=None,
                       dtype=None, hermitian_tol=None) -> RepresentationReport
```

How well `span(basis)` covers `span(target)`. `RepresentationReport`
fields: `angles`, `cosines`, `sines`, `max_sin_theta`, `rms_sin_theta`,
`target_coverage`, `subspace_distance`, `trial_rank`, `target_rank`,
`trial_dimension`, `target_dimension`. Requires a reference subspace.

```python
analyze_conditioning(basis, B=None, *, condition_threshold=1e8,
                     rank_rtol=None, dtype=None,
                     hermitian_tol=None) -> ConditioningReport
```

Usability of the basis. `ConditioningReport` fields: `gram`,
`gram_eigenvalues`, `gram_condition_number`, `normalized_gram_eigenvalues`,
`normalized_condition_number`, `rank`, `rank_deficient`, `ill_conditioned`,
`condition_threshold`, `b_orthogonality_error`, `positive_semidefinite`.

```python
analyze_ritz_pairs(A, B, eigenvalues, eigenvectors, basis=None, *,
                   solve_b=None, rank_rtol=None, dtype=None,
                   hermitian_tol=None) -> CompatibilityReport
```

Residuals and Galerkin consistency of `(θ, u)` pairs. `basis` enables the
Galerkin defect and the reduced residual; `solve_b(X)` returning `B⁻¹ X`
enables the `B⁻¹`-norm residual for sparse or callable `B`.
`CompatibilityReport` fields: `eigenvalues`, `residual_norms`,
`relative_residuals`, `relative_residuals_b`, `galerkin_defects`,
`reduced_relative_residuals`, `rayleigh_quotient_deviations`,
`b_orthogonality_error`, `normalization_error`; property
`max_relative_residual`.

## Precision — `lrrkit.stability`

```python
compare_precisions(A, B, basis, k, dtypes=(np.float32, np.float64),
                   reference_eigenvalues=None, *, rank_rtol=None,
                   hermitian_tol=None) -> PrecisionReport
```

Runs the same solve in each type of `dtypes`, casting every input first.
`PrecisionReport` holds `runs`, a tuple of `PrecisionRun`, and `reference`,
a description of the reference eigenvalues. A `PrecisionRun` has `dtype`,
`eigenvalues`, `rank`, `condition_number`, `max_relative_residual`,
`b_orthogonality_error`, `eigenvalue_deviations`, `max_eigenvalue_deviation`,
`error`.

## Trial space models — `lrrkit.models`

A model satisfies the `TrialSpaceModel` protocol (callable with `mu`) and a
parametric problem the `ParametricEigenproblem` protocol (`operators(mu)`).

```python
solve_with_model(model, A, B, mu, k, **kwargs) -> RitzResult
solve_parametric(model, problem, mu, k, **kwargs) -> RitzResult
LinearTrialSpaceModel(library, intercept, weights)
LinearTrialSpaceModel.fit(parameters, targets, library=None, ridge=0.0,
                         align_targets=True) -> LinearTrialSpaceModel
torch_basis(module, mu) -> Array
```

`model(mu)` returns an `(n, m)` array. `problem.operators(mu)` returns
`(A, B)`. `LinearTrialSpaceModel` evaluates
`library @ (intercept + Σⱼ muⱼ weights[j])`; `fit` solves a least-squares
problem for the coordinates, after aligning each target to the first by a
unitary factor unless `align_targets=False`. `torch_basis` detaches and
reshapes the output of a PyTorch module.

## Benchmarks — `lrrkit.benchmarks`

```python
laplacian_1d(n, length=1.0) -> Eigenproblem
laplacian_2d(nx, ny, length_x=1.0, length_y=1.0) -> Eigenproblem
laplacian_1d_eigenpairs(n, k, length=1.0)
laplacian_2d_eigenpairs(k, nx, ny, length_x=1.0, length_y=1.0)
weighted_laplacian_2d(nx=40, ny=40, density=None, seed=0) -> Eigenproblem
helmholtz_2d(nx=40, ny=40, wave_speed=None, seed=0) -> Eigenproblem
scalar_elasticity_2d(nx=40, ny=40, shear_modulus=None, density=None, seed=0)
schrodinger_2d(nx=40, ny=40, potential=None, length_x=1.0, length_y=1.0)
scalar_elliptic_2d(diffusion, mass, nx, ny, length_x=1.0, length_y=1.0)
smooth_field(nx, ny, amplitude=0.6, n_modes=4, seed=0,
               length_x=1.0, length_y=1.0)
grid_points(nx, ny, length_x=1.0, length_y=1.0)
reference_eigenpairs(A, B=None, k=10, *, dense_limit=1500)
ParametricSchrodinger2D(nx, ny, centers, width=0.1, depth=100.0)
ParametricWeightedLaplacian2D(nx, ny, centers, width=0.1, contrast=3.0)
```

Finite-difference problems on the unit box with Dirichlet boundaries, on the
interior nodes ordered x-major. `Eigenproblem` has `A` (sparse or dense),
`B` (a diagonal, a sparse matrix, or `None`), `name`, and the property
`size`, the number of degrees of freedom. The
Laplacians have closed-form discrete eigenpairs; every random field is
reproducible through `seed`. The parametric classes provide
`operators(mu)` and `reference(mu, k)`.

## Plotting — `lrrkit.visualization`

Requires `matplotlib`.

```python
plot_eigenvalue_errors(reference, approximations, *, ax=None, label=...)
plot_principal_angles(angles, *, ax=None, degrees=True, label=...)
plot_residuals(residuals, *, ax=None, label=...)
plot_condition_numbers(condition_numbers, *, ax=None)
```

`approximations`, `angles`, `residuals`, and `condition_numbers` accept one
array or a mapping from a label to an array. Each returns the axes.

## Exceptions — `lrrkit.exceptions`

`LRRKitError` is the base class. `InvalidInputError` (a `ValueError`) covers
violated assumptions, with `NotHermitianError` and
`NotPositiveDefiniteError` as subclasses. `InsufficientTrialSpaceError`
carries `rank` and `required`. `IllConditionedError` carries an optional
`condition_number`. `NumericalError` marks results inconsistent with exact
arithmetic.
