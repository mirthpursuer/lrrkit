# Diagnostics: what the three levels measure

A Rayleigh–Ritz solve turns a trial space into Ritz pairs. Whether those pairs
are good approximations of eigenpairs depends on two separate things: whether
the trial space contains the eigenvectors, and whether the computation on that
space was carried out accurately. A third question, whether the pairs returned
by a solver are Ritz pairs of the stated trial space at all, is a check on the
implementation.

lrrkit reports each with its own routine, because they need different inputs
and answer different questions.

| Level | Routine | Needs | Answers |
|---|---|---|---|
| Representation | `analyze_representation(basis, target, B)` | the trial basis and a reference subspace | Is the target subspace contained in the trial space? |
| Conditioning | `analyze_conditioning(basis, B)` | the trial basis | Can the trial space be used numerically? |
| Compatibility | `analyze_ritz_pairs(A, B, values, vectors, basis)` | the operator and the pairs | Are the pairs consistent with the equation and with the trial space? |

Only representation needs a reference. On a problem too large for a direct
solve it is unavailable, and the other two levels are all that can be
computed; neither of them is a substitute for it.

## Representation

`analyze_representation` computes the principal angles between the trial space
and a target subspace, typically the eigenvectors of interest, in the `B`
inner product. Both inputs are orthonormalised first, so the result does not
depend on how either subspace is presented: it is unchanged by invertible
changes of basis, by column scaling, and by linear dependence among columns,
and it is defined when the two subspaces have different dimensions.

`max_sin_theta` is the largest sine over the directions of the target space:
the relative size, in the `B` norm, of the part of the worst-represented
target direction that lies outside the trial space. A target direction that
the trial space is too small to contain counts as fully uncovered. Extra
directions of the trial space that are not needed to represent the target do
not enter.

Because it is stated for subspaces, the quantity remains meaningful when
eigenvalues are clustered and individual eigenvectors are not unique.

`principal_angles(left, right, B)` is the underlying routine and is also part
of the public API. Its `max_sin` is symmetric in the two spaces and equals one
whenever their dimensions differ, which is the correct statement about the two
subspaces but not the coverage of a target.

## Conditioning

`analyze_conditioning` examines the trial basis on its own.

- **Numerical rank.** Columns are prescaled and the eigenvalues of the
  normalised `B`-Gram matrix are compared with the largest one. The threshold
  `rank_rtol` is relative and has the default `max(1e-10, 1e3 * eps)`. A
  basis whose rank is below the number of requested Ritz pairs causes
  `InsufficientTrialSpaceError` in the solver; it is never padded.
- **Condition number.** The ratio of the largest to the smallest retained
  eigenvalue of the normalised Gram matrix. `ill_conditioned` is set when it
  exceeds `condition_threshold`, 1e8 by default. The value is a warning
  level, not a proof: the accuracy of the projected problem also depends on
  the operator.
- **Positive semidefiniteness.** A negative eigenvalue of the Gram matrix
  beyond roundoff means that `B` is not positive semidefinite on the trial
  space. The solver raises `NotPositiveDefiniteError`; it does not add a
  regulariser, shift the spectrum, or take an absolute value.

Lowering `rank_rtol` keeps nearly dependent columns in the solve. That is
allowed, and the condition number of the result then shows the price. The
decision belongs to the caller because a small eigenvalue can mean either
roundoff noise or a legitimately narrow direction, and lrrkit cannot tell
which.

## Compatibility

`analyze_ritz_pairs` measures how far each pair `(θ, u)` is from satisfying
the equation.

| Quantity | Definition | Comment |
|---|---|---|
| `residual_norms` | `‖A u − θ B u‖₂` | Has the unit of `A`; not comparable across problems. |
| `relative_residuals` | `‖A u − θ B u‖₂ / (‖A u‖₂ + |θ| ‖B u‖₂)` | Dimensionless; finite when `θ = 0`. |
| `relative_residuals_b` | `‖A u − θ B u‖_{B⁻¹} / (|θ| ‖u‖_B)` | The natural norm of the generalised problem. Needs `solve_b` for sparse or callable `B`. |
| `galerkin_defects` | `‖Qᴴ(A u − θ B u)‖₂ / (‖A u‖₂ + |θ| ‖B u‖₂)` | Zero for a genuine Ritz pair of the trial space. |
| `reduced_relative_residuals` | Relative residual of the reduced pair on `Q` | Zero when the reduced eigensolve was accurate. |
| `rayleigh_quotient_deviations` | `|uᴴ A u / uᴴ B u − θ| / max(1, |θ|)` | Zero when each value is the Rayleigh quotient of its vector. |
| `b_orthogonality_error`, `normalization_error` | `‖Uᴴ B U − I‖_F / √k`, `max |‖u_j‖_B − 1|` | Orthogonality of the returned vectors. |

A Ritz vector has no residual component inside the trial space, so
`galerkin_defects` is at roundoff level for a correct implementation. A large
value means the vectors were not obtained from that trial space.

## What a small residual does not say

For a `B`-normalised `u` with Rayleigh quotient `θ` and residual `r`, there
is an eigenvalue `λ` of the problem with `|θ − λ| ≤ ‖r‖_{B⁻¹}`. The statement
is about *some* eigenvalue. It bounds the error of the eigenvalue being
approximated only when that eigenvalue is known to be the nearest one, which
follows from the interlacing property for the lowest Ritz values of a problem
with `B` positive definite, and not otherwise.

No residual bounds the eigenvector error without a gap. If the eigenvalues
near `θ` are separated by `gap`, the sine of the angle between `u` and the
corresponding eigenvector is bounded by a constant times `‖r‖_{B⁻¹} / gap`;
inside a cluster, where the gap is small, any vector of the cluster's
eigenspace has a small residual and the individual eigenvector is not
determined.

For that reason lrrkit reports the residual and stops there. To know how far
the eigenvectors are, compute `analyze_representation` against a reference
eigenspace.

## Reading the three together

| Representation | Conditioning | Compatibility | Reading |
|---|---|---|---|
| good | good | good | The Ritz pairs approximate the target eigenpairs. |
| poor | good | good | The solve is correct; the trial space does not contain the target. Enrich it. |
| any | poor | good | The solve was carried out on an ill-conditioned or truncated space; check `rank` and the condition number. |
| any | any | large Galerkin defect | The pairs are not Ritz pairs of the stated trial space; the solver or the data is wrong. |
| unavailable | good | good | Consistent, and no more: the residual gives no eigenvector error. |
