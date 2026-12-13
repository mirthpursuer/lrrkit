# Release checklist

Items marked **[owner]** need a decision or an action by the project owner.
Nothing on this list has been done on the owner's behalf.

## Before any publication

- [x] License: MIT, chosen by the owner on 2026-12-13. `LICENSE`,
      `pyproject.toml`, and the README state it.
- [x] The internal notes `docs/development/source_audit.md` and
      `docs/development/oss_application.md` are listed in `.gitignore` and
      excluded from the source distribution, so they are not published with
      the repository. Keep them out of any public copy.
- [ ] **[owner]** Confirm that re-implementing the research project's
      algorithms as a separate library is consistent with the agreements
      that apply to the research project, and that no employer, funder, or
      collaborator has a claim that rules it out (`PROVENANCE.md`).
- [ ] **[owner]** Decide whether the documentation may cite the unpublished
      manuscript, and if so add the citation once it is public.
- [ ] **[owner]** Fill in `CITATION.cff`: authors, identifiers, and the date
      of the release. The file contains placeholders.
- [ ] **[owner]** Add the security contact to `SECURITY.md` and the conduct
      contact to `CODE_OF_CONDUCT.md`.
- [ ] **[owner]** Choose the repository name and add the real repository
      URLs to the README, `CHANGELOG.md`, and `pyproject.toml`.
- [ ] Run `docs/development/validation_report.md` commands again on the
      commit to be released and update the report with the results.
- [ ] Run the continuous integration workflow on all supported Python
      versions. It has been written but not yet executed on a hosted service.
- [ ] Build and install in a clean environment without the development
      checkout, and run the examples from the installed package.
- [ ] **[owner]** Decide what happens to the internal development notes in
      `docs/development/` before the repository becomes public. They describe
      the unpublished research project that motivated the library and are
      excluded from the source distribution; remove them from a public tree or
      move them elsewhere.
- [ ] Build the release artifacts in a clean environment or in continuous
      integration, so that the source archive does not carry a local user
      name in its file headers.

## For a release on a package index

- [ ] **[owner]** Reserve the package name and publish. Publishing is done
      by the owner; no step in this repository publishes automatically.
- [ ] Tag the release as `vX.Y.Z` and add a release note with the changes
      from `CHANGELOG.md`.
- [ ] After the first release, set the *Supported versions* section of
      `SECURITY.md`.
