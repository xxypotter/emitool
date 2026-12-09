# Releases: version scheme, local CI and the checklist

## Version scheme

The version is derived from git tags by hatch-vcs (`[tool.hatch.version] source = "vcs"` in
`pyproject.toml`); nothing in the source tree states it. The forms are those of setuptools-scm's
`guess-next-dev` version scheme with the `node-and-date` local scheme:

| tree | version |
| --- | --- |
| tagged commit `vX.Y.Z`, clean | `X.Y.Z` |
| N commits after the tag, clean | `X.Y.(Z+1).devN+g<sha>` |
| N commits after the tag, uncommitted changes | `X.Y.(Z+1).devN+g<sha>.d<YYYYMMDD>` |
| tagged commit with uncommitted changes | `X.Y.(Z+1).dev0+g<sha>.d<YYYYMMDD>` (never `X.Y.Z`) |
| no git metadata (GitHub's automatic source archive) | `0.0.0.dev0` (the fallback) |

`<sha>` is the abbreviated commit hash and `.d<YYYYMMDD>` the date of a build from a tree with
uncommitted changes; there is no `.dirty` suffix. For example, a build one commit after `v0.3.0`
from a tree with uncommitted changes reads `0.3.1.dev1+g<sha>.d<YYYYMMDD>`. Install from a git
clone (with its tags), not from a source archive, or the version reads `0.0.0.dev0`.

`uv run emitool version` prints the version of the installed package, which uv computes when it
builds the editable install. uv rebuilds that install when `pyproject.toml` changes and, through
`[tool.uv] cache-keys` (`{ git = { commit = true, tags = true } }`), when the commit or the tags
change, on every sync and every `uv run`. Uncommitted edits made after the last rebuild do not
trigger one, so the version in `provenance.json` is only as fresh as the last sync:
`uv sync --extra dev --extra fast --reinstall-package emitool` forces the rebuild, and
`git describe --tags --long --dirty` is the check when a run has to be traced to a tree state.
Every run records the version in `provenance.json`, so a result is traceable to a commit once the
version is fresh.

Versions follow PEP 440 and the changelog follows Keep a Changelog: one `## [X.Y.Z]` section per
release with the date, filled from the `[Unreleased]` section.

## Local CI

`.github/workflows/ci.yml` runs on every push to `main` and on every pull request: a boundary job
that refuses files the repository must not carry (`CONTRIBUTING.md`), then ruff and the test suite
without the oracle tier on Ubuntu and Windows with Python 3.11 and 3.13. The same steps run locally
through `scripts/ci_local.ps1` (Windows) and `scripts/ci_local.sh` (POSIX shells), apart from the
boundary check, which checklist item 7 covers:

1. `uv sync --locked --extra dev` (the CI environment, no numba; `-Fast` / `--fast` adds the fast
   extra; `--locked` refuses a stale `uv.lock`, as the workflow does);
2. `uv run ruff check .`;
3. `uv run pytest -m "not oracle" --durations=10` with `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
   `MKL_NUM_THREADS` pinned to 1 and `PYTHONHASHSEED=0`, as the workflow does;
4. `uv build` into `dist/` (git-ignored; a wheel and an sdist);
5. a smoke test of the wheel in a fresh virtual environment: install the wheel with its
   dependencies from the index, then run the installed `emitool` console script
   (`Scripts/emitool.exe` on Windows, `bin/emitool` elsewhere, so the `[project.scripts]` entry
   point is exercised rather than `python -m`): `emitool version` and `emitool run
   examples/soil_wenner_demo.toml --out runs/ci_smoke`.

Launching the scripts. `sh scripts/ci_local.sh` (and `sh scripts/guide_walkthrough.sh`) runs under
Git Bash on Windows. The PowerShell scripts run under PowerShell 7 (`pwsh scripts/ci_local.ps1`)
or, under Windows PowerShell 5.1, through
`powershell -NoProfile -ExecutionPolicy Bypass -File scripts/ci_local.ps1` (`-Fast` after the file
name), because the default execution policy of desktop Windows refuses every `.ps1` file
("running scripts is disabled on this system").

The script stops at the first failing step and prints the step timings. The CI environment has to
be run before a release, not assumed from the compiled-kernel suite: the numpy path and the
compiled path can differ in the last bits (one bit-identity assert holds only on the compiled path
and is asserted to two ulp on numpy). Without numba the suite takes 8 to 15 minutes on a
16-thread machine, because the numpy path carries the grounding tests. A run without the fast
extra leaves the environment without numba; `uv sync --extra dev --extra fast` restores the
compiled kernels. The workflow's matrix is not reproduced locally; the local run covers the host's
Python.

## Tagging a release

```
git status                                   # clean tree on the main branch
uv run pytest -q -p no:cacheprovider          # whole suite green (about four minutes)
uv run ruff check .
git tag -a vX.Y.Z -m "EMI Tool X.Y.Z"
uv sync --extra dev --extra fast --reinstall-package emitool   # rebuild the editable install at the tag
uv run emitool version                        # prints X.Y.Z; anything else means a dirty tree or a stale install
uv build                                      # dist/emitool-X.Y.Z-py3-none-any.whl and the sdist
git push origin main
git push origin vX.Y.Z                        # push the one tag by name, never --tags
```

The git cache key makes a plain `uv sync` rebuild the install at the new tag as well; the explicit
`--reinstall-package emitool` is the form that does not depend on it. `uv build` reads git in an
isolated build and always carries the tag, so a wheel named `X.Y.Z` beside an `emitool version`
that prints something else is the sign of a stale editable install, not of a wrong tag. hatchling
builds from the working tree, so build release artifacts from a clean clone, never from a folder
that holds private fixtures or run outputs.

## Publishing

The repository is public at `https://github.com/xxypotter/emitool` under the MIT License
(`LICENSE`); bundled third-party data and the published data reproduced in examples and tests are
listed in `THIRD_PARTY_NOTICES.md`. The public history starts with one commit tagged `v0.3.0`, the
first public release; versions 0.1.0 and 0.2.0 were unpublished development releases. Without a
reachable tag the version falls back to a development version such as `0.0.0.dev1+g<sha>`, so
every clone and build needs the tags (`fetch-depth: 0` in the workflow). Releases are git tags
`vX.Y.Z` on `main`, optionally with a GitHub release that carries the wheel and the sdist built
from the tag. The package is not published on PyPI.

## Release checklist

1. `CHANGELOG.md`: move the `[Unreleased]` entries into a dated `## [X.Y.Z]` section; every item
   names its module notes and the measured numbers it changed.
2. `docs/index.md` lists every `docs/*.md` (checked by `tests/unit/test_docs.py`), and
   `README.md` points at the guide and carries the current command list.
3. Examples: every case file under `examples/` validates and converts
   (`tests/unit/test_examples.py`, which also checks that the guide names every shipped file and
   that both walkthrough scripts run every case file except the ones the test lists as named but
   not run, such as the 40 s `grid_harmonic_impedance.toml` sweep), and the walkthrough passes end
   to end (`sh scripts/guide_walkthrough.sh` under Git Bash, or `scripts/guide_walkthrough.ps1`
   through one of the launchers above).
4. Verification record: `docs/verification.md` names every test file and its tier counts match
   `uv run pytest --collect-only -q -p no:cacheprovider`.
5. Local CI passes (`sh scripts/ci_local.sh`, or `scripts/ci_local.ps1` through `pwsh` or the
   `powershell -NoProfile -ExecutionPolicy Bypass -File` form): sync, ruff, the suite without the
   oracle tier, the build and the wheel smoke test through the installed console script.
6. The whole suite is green with the compiled kernels (`uv run pytest -q -p no:cacheprovider`
   after `uv sync --extra dev --extra fast`); if you keep private oracle fixtures, run that tier
   too (`uv run pytest tests/oracle --run-oracle -q`).
7. Nothing private is tracked: `git ls-files` lists no file under `specs/` other than its README,
   nothing under `tests/data/private/`, no F05 deck other than the demo, no KMZ file and no other
   file type the workflow's boundary job refuses (the job runs only once the files are pushed).
8. Tag, rebuild the editable install (`uv sync --extra dev --extra fast --reinstall-package
   emitool`), check that `emitool version` prints the tag, build, push `main` and the tag by name,
   and confirm that the workflow passes on GitHub.
