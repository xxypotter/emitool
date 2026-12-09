# Contributing to EMI Tool

Contributions are welcome: bug reports, verification cases, documentation and code. The project
keeps a few rules that make it an independent implementation of published methods and a
traceable engineering tool; a change that breaks one of them cannot be merged.

## Rules

1. **Published sources only.** Implement methods from public literature and consensus standards,
   and cite the source (authors, year, title, equation or section) in the docstring and in
   `docs/`. Do not contribute anything derived from proprietary software: no decompiled or
   disassembled code, no reverse-engineered file formats, no text, tables or command grammars
   copied from software manuals, and no output files of proprietary programs.
2. **File formats.** The code never reads or writes proprietary binary, database or output files of
   other programs. The plain-ASCII F05 grammar is supplied by each user in their own `specs/`
   folder, which is git-ignored; never commit a grammar transcribed from a program's documentation.
3. **No private data.** Examples and tests use invented or published values only. Real project
   data stays on your machine, for example in `tests/data/private/` (git-ignored).
4. **Traceability.** Every engineering value in the code, the examples and the tests traces to a
   cited source, a closed form, or an explicit input in the case file. Nothing is silently
   defaulted: a missing input is refused with a message that names the field.
5. **Tests first.** A feature comes with an acceptance test against a closed form or a published
   anchor (`tests/unit`, `tests/benchmark`), recorded in `docs/verification.md`. A literature
   value not yet checked against its primary document goes to `tests/needs_confirmation` as a
   non-strict xfail.

## Checks

```
uv sync --extra dev --extra fast
uv run ruff check .
uv run pytest -q
```

`scripts/ci_local.ps1` (or `.sh`) runs the steps of the GitHub workflow's test job, then builds
and smoke-tests the wheel. The workflow's boundary job also refuses a change that adds binary or
output file types of proprietary programs (the list is in the workflow), files under `specs/` other
than its README, anything under `tests/data/private/`, KMZ files, or any F05 deck other than
`examples/f05_demo/soil_demo.F05`.

AI-assisted changes are welcome on the same terms: say so in the pull request, and review and
test them yourself before you submit them.

## License of contributions

By submitting a contribution you agree that it is licensed under the project's MIT License
(`LICENSE`) and that you have the right to submit it.
