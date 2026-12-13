# Provenance

This file records where the code in this repository comes from and which
questions about origin are open. It is a record, not a license.

## Origin

`lrrkit` was written for this repository. It is not a copy of any file of
the Learned Rayleigh–Ritz research project that motivated it. The research
project was audited to decide which capabilities to re-implement; the audit
is in `docs/development/source_audit.md`. No source file, test, dataset,
figure, or text of the research project is included here.

The benchmark problems implement standard finite-difference operators
(five-point Laplacian, harmonic-mean face coefficients for a variable
coefficient, second-order differences for elasticity) whose discrete
eigenpairs for the constant-coefficient Laplacian are textbook results.

## Algorithms

The numerical methods are classical and are described in the literature:
Rayleigh–Ritz projection, Löwdin symmetric orthogonalisation, principal
angles between subspaces, and the residual and Galerkin identities for Ritz
pairs. The library does not claim any of them. The documentation cites no
paper for them because the project has not yet decided how it will refer to
the literature; until then the docstrings state the properties that the
routines rely on without attributing them.

## Third-party code

None is included. The library depends on NumPy and SciPy at run time and on
PyTorch or matplotlib only through the optional helpers, which import them
lazily.

## Open questions for the project owner

These block a public release and are repeated in `RELEASE_CHECKLIST.md`.

1. **Ownership of the underlying research code.** The research repository
   has no license file and no per-file headers, and whether any of its files
   incorporate code written by collaborators was not determined. The owner
   should confirm that re-implementing its algorithms in a separate library
   is consistent with the agreements that apply to the research project.
2. **Institutional or funder conditions.** Whether an employer, a funding
   agency, or a collaboration agreement has a claim on software derived from
   the project.
3. **Related publications.** Whether an unpublished manuscript describes the
   methods re-implemented here. Nothing from it is reproduced, but the owner
   should decide whether the library's documentation may refer to it.
4. **License.** The owner chose the MIT License for `lrrkit` on 2026-12-13
   (`LICENSE`). It covers the code of this library only; it says nothing about
   the research project that motivated it.

## Practice

Every future contribution that includes or adapts code from another source
must record here the source, its license, and what was used.
