# EMI Tool

Open-source Python suite for AC interference and grounding studies on pipelines and other linear
facilities that share a right-of-way with HV AC transmission lines: layered-earth soil
resistivity inversion, earth-return impedance kernels, inductive longitudinal-EMF coupling,
conductive coupling and grounding by the method of moments with IEEE Std 80 criteria, fault
current distribution, mitigation elements, full-wave harmonic impedance and lightning
transients, a results store with reports, and plain-ASCII F05 input interoperability driven by
a user-supplied grammar.

## Intended use

EMI Tool is engineering software published for study, research and independent cross-checks. It
is provided under the MIT License, without warranty of any kind. Its PASS/FAIL rows compare
results with the limits written in each case file and are not a safety assessment: a qualified
engineer must review the inputs and the results before they inform any design or safety
decision. `docs/verification.md` records every test with its source and tolerance;
`tests/needs_confirmation` lists the literature values still awaiting confirmation against
their primary documents, and limits marked `[confirm]` in the examples are unverified
placeholders.

## Boundary

Every method is implemented independently from public literature and consensus standards. The tool
never reads, writes, parses or reverse-engineers proprietary binary, database or output files of
other programs. The one proprietary format in scope is the plain-ASCII F05 input deck, and its
command grammar is loaded at runtime from files each user transcribes from their own documentation
into `specs/` (git-ignored; only grammars for invented decks ship here). An opt-in test tier
(`tests/oracle`) compares results against reference values that a user reads from their own runs of
other programs and keeps in `tests/data/private/` (git-ignored); none of those values are
distributed here. The benchmark tier uses values published in standards and the literature, cited in
each test and in `docs/verification.md`.

## About

EMI Tool is an independent personal project by Xiayu Xu. It is not affiliated with, endorsed by
or supported by any software vendor. Product names that appear in this repository, for example in
citations, belong to their respective owners.

## Install

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first (any of its
documented methods), then:

```
git clone https://github.com/xxypotter/emitool.git
cd emitool
uv sync --extra dev --extra fast
uv run emitool --help
```

The version comes from the git tags (hatch-vcs), so install from a clone: GitHub's automatic
source archives carry no git metadata and report `0.0.0.dev0`.

The `fast` extra installs numba for the compiled grounding kernels (`docs/grounding.md`);
without it the solvers run on the numpy reference path, which agrees with the compiled kernels
to about 1e-10 and is only slower on large grids.

## Use

```
uv run emitool version
uv run emitool validate examples/soil_wenner_demo.toml
uv run emitool schema --out runs/case.schema.json
uv run emitool run examples/soil_wenner_demo.toml --out runs
uv run emitool run examples/row_fault_demo.toml --out runs --report
uv run emitool run examples/row_steady_state_demo.toml --out runs --report
uv run emitool run examples/row_mitigation_demo.toml --out runs --report
uv run emitool sweep examples/row_mitigation_demo.toml mitigation.zn_ribbon.end_m 1000,2000,3000
uv run emitool run examples/row_source_model_demo.toml --out runs
uv run emitool kmz-to-grounding examples/substation_demo.kml --template examples/substation_demo_grounding.toml --mesh Yard --spacing-x 7 --spacing-y 7 --bars Lead --rods Rod --inject yard_perimeter --margin-m 12 --out runs/substation_demo/case.toml
uv run emitool run examples/fault_coupled_demo.toml --out runs --report
uv run emitool sweep examples/fault_coupled_demo.toml appurtenances.ts_250.resistance_ohm 0,1,10
uv run emitool run examples/fault_source_model_demo.toml --out runs
uv run emitool sweep examples/row_source_model_demo.toml energization.source.terminal_2.load_impedance_ohm.r 40,60,80
uv run emitool run examples/ieee80_b1_grid.toml --out runs
uv run emitool run examples/pole_ground_multilayer.toml --out runs --report
uv run emitool run examples/fault_combined_demo.toml --out runs
uv run emitool sweep examples/row_fault_demo.toml energization.fault.split_factor 0.4,0.6,0.8
uv run emitool run examples/rod_harmonic_impedance.toml --out runs --report
uv run emitool run examples/rod_lightning_demo.toml --out runs --report
uv run emitool sweep examples/rod_lightning_demo.toml transient.source.i0_a 5000,10000
uv run emitool report runs/<run_id> --pdf --vtk
uv run emitool f05-skeleton examples/f05_demo/soil_demo.F05 --out runs/f05/skeleton.toml
uv run emitool f05-import examples/f05_demo/soil_demo.F05 --specs examples/f05_demo/grammar --out runs/f05/imported.toml
uv run emitool f05-export runs/f05/imported.toml --template examples/f05_demo/soil_demo.F05 --specs examples/f05_demo/grammar --out runs/f05/new.F05
uv run emitool kmz-list examples/row_demo.kml
uv run emitool kmz-to-case examples/row_demo.kml --template examples/fault_ladder_demo.toml --pipe "P1 Demo 24in" --line "C1 Demo 345 kV" --cross-section examples/row_cross_section_demo.toml --towers vertices --fault-tower 3 --out runs/row_demo/case.toml
```

The F05 commands run here on the invented demo deck and its grammar; for your own decks,
transcribe a grammar into `specs/` first (`specs/README.md`, `docs/f05.md`).

Analysis modes: `soil_inversion`, `inductive_lef`, `lf_grounding`, `freq_grounding`,
`fault_combined`, `fault_distribution`, `em_fields` (full-wave harmonic impedance sweep of an
electrode in a homogeneous lossy earth, `docs/fullwave.md`) and `transient` (the sweep taken into
the time domain for a lightning-type current by the frequency-domain method: transient GPR,
touch and step at probes, impulse impedance and coefficient, `docs/transients.md`; the
`[transient]` block holds the time grid, the waveform and the probes). Method notes per module
live in `docs/`. Mitigation
elements (zinc ribbons as a distributed conductance or as a coupled second line, decouplers)
are declared in `[[mitigation]]` and apply to `inductive_lef` and `fault_combined`
(`docs/mitigation.md`); phase currents can come from a source model (`[energization.source]`,
`docs/source_model.md`). Surface grids in N-layer soils go through a tabulated grade-level
kernel; `EMITOOL_SURFACE_METHOD=direct` forces the direct kernel. The layered Green's function
keeps every single-reflection path in closed form and is good to a few 1e-9 near interfaces.
Grounding sites come from KMZ polygons, bar lines and rod points through `kmz-to-grounding`.

Cases are TOML files validated by a pydantic schema (`emitool schema` prints the JSON
Schema an agent can use for tool-calling). Every run writes a NetCDF result plus a JSON
provenance record (tool version, case SHA-256, dependency versions, platform, solver settings).

## Guide

`docs/guide.md` walks through a study step by step, from the soil survey to the reports, with the exact command and the case fields of every step; `scripts/guide_walkthrough.ps1` (or `.sh`) runs all of its commands on the shipped examples. `docs/verification.md` is the verification record of the test suite and `docs/release.md` the release procedure; `scripts/ci_local.ps1` (or `.sh`) runs the CI steps locally.

## Tests

```
uv run pytest                 # unit, benchmark and roundtrip tiers (needs_confirmation as xfails)
uv run pytest --run-oracle    # also the opt-in comparisons against your own reference values
```

Tiers: `tests/unit` (closed forms and consistency checks, documented tolerances), `tests/benchmark`
(values published in standards and the literature), `tests/needs_confirmation`
(literature-anchored asserts awaiting primary documents, non-strict xfail), `tests/roundtrip`
(F05 byte identity on invented decks, and on your own decks in `tests/data/private/f05/`
when present), `tests/oracle` (comparisons against reference values you keep in
`tests/data/private/`).

## Layout

`src/emitool/engine` is the pure numerical library; `io`, `results` and `cli` are thin shells
around it. Section numbers cited as "design X.Y" in docstrings refer to the project's design
notes, which are not part of this repository; each method is also cited to its published source
in the code and in `docs/`.

## Contributing

Contributions are welcome under the rules in `CONTRIBUTING.md`: published sources only, no
material derived from proprietary software or its documentation, no private or project data, and
an acceptance test for every feature.

## License

MIT License, Copyright (c) 2026 Xiayu Xu (`LICENSE`). The bundled Hankel filter tables come
from libdlf and are licensed under CC BY 4.0 by their authors; they and the published data
reproduced in examples and tests are listed in `THIRD_PARTY_NOTICES.md`.
