# Changelog

All notable changes to EMI Tool are recorded here. The format follows Keep a Changelog; versions
follow PEP 440 and are derived from git tags (hatch-vcs). Method notes per module are in `docs/`
(`docs/index.md`).

## [Unreleased]

Nothing yet.

## [0.3.0] - 2026-12-09

First public release, under the MIT License. Versions 0.1.0 and 0.2.0 were unpublished
development releases; their features are summarized below.

### Added

- `LICENSE` (MIT) and `THIRD_PARTY_NOTICES.md`: the source and license of the bundled Hankel
  filter values (libdlf, values under CC BY 4.0) and the published data used in the examples and
  tests.
- `CONTRIBUTING.md` with the project rules (published sources only, no files of proprietary
  programs, no private data, traceability, tests first) and a pull request template.
- A boundary job in the CI workflow that refuses binary and output file types of proprietary
  programs, user grammars under `specs/`, private fixtures and KMZ files before the test matrix
  runs; the workflow runs with read-only permissions, job timeouts, uv pinned at 0.13.7 and
  `uv sync --locked` (the local CI scripts sync with `--locked` too).
- Limitation statement (`docs/reporting.md`): the HTML report header and the PDF cover print
  "Independent implementation of published methods. PASS/FAIL rows compare results with the
  limits in the case file; results require review by a qualified engineer. No warranty (MIT
  License)." (`emitool.results.report.LIMITATION_NOTE`), and the text summary of `run` prints the
  review note under its criteria table (`emitool.cli.main.CRITERIA_NOTE`).
- Package metadata for publication: license expression `MIT AND CC-BY-4.0` with `license-files`,
  author, project URLs and classifiers; the source distribution carries the scripts and
  `specs/README.md` that the tests and the guide refer to.

### Fixed

- `schema`, `f05-import` and `f05-export` create the folder named by `--out`, as the other
  commands do, so the README and guide commands that write under `runs/` work in a fresh clone.

## [0.2.0] - 2026-11-30

Unpublished development release.

### Added

- N-layer soil Green's function for the grounding solvers: digital-filter Hankel transforms of the
  layered-earth kernel with the direct, image and single-reflection paths in closed form, segments
  split at layer interfaces, compiled numba kernels (`fast` extra) and a tabulated grade kernel
  for surface grids (`docs/grounding.md`).
- Node detection for grounding networks (`analysis.junction_tolerance_m`, off by default):
  conductor ends within the tolerance are snapped together or onto another conductor, which is
  split there (T junction), and crossing conductors are connected (X crossing) unless
  `analysis.connect_crossings` is false (`docs/grounding.md`).
- Multi-conductor line constants: series impedance and potential coefficient matrices, bundle
  equivalents, Kron reduction of grounded shields and sequence values (`docs/line_constants.md`).
- Fault current distribution along a shield-wired line: ladder network of shield spans, tower
  footings and terminal grounds, the `fault_distribution` mode and
  `shield_model = "fault_ladder"` for the LEF engine (`docs/fault_ladder.md`).
- KMZ/KML import: ROW cases from route and conductor placemarks (`kmz-list`, `kmz-to-case`) and
  grounding networks from polygons, lines and points (`kmz-to-grounding`) (`docs/kmz.md`).
- AC corrosion current density at a coating holiday after AMPP SP21424 and ISO 18086
  (`[criteria] ac_corrosion`, `docs/accorrosion.md`).
- Mitigation elements in the LEF engine: distributed and coupled ribbons, bonds and decouplers
  (`[[mitigation]]`), addressable by name in `sweep` (`docs/mitigation.md`).
- Source model: voltage-and-impedance energization with the single-phase fault solved in the
  phase domain and the line charging current (`[energization.source]`, `docs/source_model.md`).
- Coupled conductive fault case: the pipe, the faulted footing, ribbons, rod electrodes and
  appurtenance grounds in one linear system (`analysis.coupling = "coupled"`, the default for
  `fault_combined`; `docs/combined.md`).
- Full-wave frequency-domain grounding in a homogeneous lossy earth with harmonic impedance
  sweeps (`analysis.mode = "em_fields"`, `docs/fullwave.md`).
- Transients by the frequency-domain method on the full-wave sweep: impulse impedance and
  coefficient, GPR, and touch and step at probes (`analysis.mode = "transient"`,
  `docs/transients.md`).
- User guide with walkthrough scripts, verification record, release procedure and local CI
  scripts (`docs/guide.md`, `docs/verification.md`, `docs/release.md`).

## [0.1.0] - 2026-11-06

Unpublished development release.

### Added

- Repository scaffold: pydantic case schema with JSON Schema export, TOML loader, Typer CLI
  (`validate`, `schema`, `run`, `sweep`, `version`), xarray/NetCDF result store with a provenance
  record, pytest tiers.
- Layered-earth soil resistivity inversion from Wenner, Schlumberger and general four-electrode
  soundings: digital-linear-filter forward model, log-domain inversion with multistart, Dar
  Zarrouk and uncertainty reporting, layer-count selection and Occam smooth inversion
  (`docs/soil.md`).
- Earth-return and internal impedances (modified and exact Carson, complex depth, Pollaczek, skin
  effect) and the inductive LEF engine for a pipeline sharing a right-of-way with power lines,
  with the IEEE 80 and NACE criteria (`docs/lef.md`).
- Conductive grounding: uniform and two-layer image-series Green's functions, Galerkin method of
  moments, surface potential, touch and step grids, IEEE Std 80 closed forms and the
  frequency-domain solve (`lf_grounding`, `freq_grounding`; `docs/grounding.md`).
- F05 interop through a user-supplied grammar (lossless reader, skeleton generator, template
  writer; `docs/f05.md`), HTML and PDF reports with VTK export (`docs/reporting.md`) and the
  combined fault mode by superposition (`fault_combined`, `docs/combined.md`).

[Unreleased]: https://github.com/xxypotter/emitool/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/xxypotter/emitool/releases/tag/v0.3.0
