# User guide: an AC interference study step by step (Phase 10)

This guide walks through a study the way it is run in practice: soil survey, route and circuits,
energization, steady state with AC corrosion, fault with the current distribution and the IEEE 80
criteria, mitigation sizing, the combined fault case with its coupled conductive solve, a
substation or pole ground and the full-wave harmonic impedance of an electrode, the reports, and
the opt-in oracle tier that compares the tool with reference results kept in private fixtures.
Every step gives the exact command and the case fields it needs. Every command below runs on the
shipped examples; `scripts/guide_walkthrough.sh` and `scripts/guide_walkthrough.ps1` run them in
this order and leave the outputs under `runs/guide/` (git-ignored).

Traceability rule. The tool never invents an engineering number. Every resistance, length,
voltage, current, threshold, soil value, depth, radius and permittivity comes from the case file,
and the case file states where it came from (`source` fields, comments). In the field tables of
this guide such inputs are marked **project data**: the shipped examples carry invented values or
values taken from published sources (cited in their headers), none of them project data, and a
study replaces every one of them with the project's own. Fields marked *control* are numerical or
modelling switches with a documented default that a case may override; fields marked *name* are
labels.

Units are SI in the case files (metres, ohm m, amperes, volts). Imperial field data is converted
in the case file with the factor stated next to it (1 ft = 0.3048 m exactly), as the Malagash
sounding does (`examples/soil_malagash_telford.toml`); an imperial F05 deck is converted by the
import.

Output of every `run`: `<out>/<run_id>/result.json` (the headline summary), `result.nc` (the full
dataset) and `provenance.json` (step 9), where `--out` names the directory that receives the run
folder (`runs/` by default). The text printed by `run` is the summary.

## Step 0: install and check

```bash
uv sync --extra dev --extra fast
uv run emitool version
uv run emitool --help
uv run emitool schema --out runs/guide/case.schema.json
uv run emitool validate examples/row_fault_demo.toml
```

`schema` writes the JSON Schema of the case file for an editor or an agent; `validate` runs the
schema and the engine conversion on a case without solving it and lists every error with its
location. The `fast` extra installs the compiled grounding kernels (`docs/grounding.md`); without
it the same numbers come from the numpy path, slower on large grids.

## Step 1: soil resistivity survey to a layered model

The field crew's Wenner (or Schlumberger) readings become a layered soil model by inversion
(`docs/soil.md`). The example is a published sounding with a published two-layer interpretation.

```bash
uv run emitool validate examples/soil_wenner_demo.toml
uv run emitool run examples/soil_wenner_demo.toml --out runs/guide/soil --report
uv run emitool run examples/soil_malagash_telford.toml --out runs/guide/soil_malagash
```

| field | meaning | status |
| --- | --- | --- |
| `[sounding] array` | `wenner`, `schlumberger` or `general` | project data |
| `spacing_m` | Wenner a or Schlumberger AB/2 per reading, metres | project data |
| `rho_a_ohm_m` or `v_over_i_ohm` | apparent resistivity, or the raw V/I converted with the array's geometric factor | project data |
| `mn_m` | Schlumberger MN length (omit for the ideal limit) | project data |
| `rel_error_pct` | the readings' relative standard error, per point or uniform | project data |
| `label`, `source` | where the readings come from (report, date, traverse) | name |
| `[sounding.inversion] n_layers`, `max_layers` | fixed layer count or `"auto"` (BIC selection up to `max_layers`) | control |
| `method`, `occam_layers`, `data_error_pct`, `multistart`, `seed` | `trf` (bounded trust region) or `lm` (Levenberg-Marquardt) least squares on the fixed or BIC-selected layer count, or `occam`, the smooth many-layer inversion over `occam_layers` layers for a sounding without a sharp interface; the assumed data error when the sounding carries none; the deterministic multistart | control |

The summary prints the method, the layer count, the curve type, the fit (`rms_log`, relative rms,
chi-square, BIC) and the layer table with 95 % confidence factors on every resistivity and
thickness. Read it as `docs/soil.md` says: a conductive layer is resolved through its conductance
`h / rho`, a resistive one through its transverse resistance `h rho`, and a wide confidence factor
with a correlation near +/-1 in `result.json` means the two parameters trade off along the
equivalence valley. Prefer the BIC-selected layer count (`n_layers = "auto"`); more layers always
fit better. On the example the published model (2026.6 / 92.91 ohm m, 1.76 m) lies inside the
confidence region of the fit (`tests/benchmark/test_soil_benchmarks.py`). The second example is a
published field sounding (Malagash, Nova Scotia, Telford et al. 1990, spacings converted from
feet) with the layer count left to the BIC: it selects two layers, 28.6 ohm m over 3.7 ohm m at
38 m, with a relative rms of 3.0 %; the published interpretation is not transcribed yet
(`tests/needs_confirmation`).

F05 decks. A sounding that already exists as an F05 input deck is imported through the F05 reader
and a grammar each user transcribes from their own licensed documentation into `specs/`
(`docs/f05.md`, `specs/README.md`; the grammar is never committed).
The shipped demonstration uses an invented deck syntax (`examples/f05_demo/soil_demo.F05`, module
keyword `DEMOSOIL`) and the matching grammar (`examples/f05_demo/grammar/soil.toml`); every
keyword, field layout and value in them is made up, so the commands run without any licensed
material. The deck carries Wenner readings in feet and V/I in ohm, which the import converts.

```bash
uv run emitool f05-skeleton examples/f05_demo/soil_demo.F05 --out runs/guide/f05/skeleton.toml
uv run emitool f05-import examples/f05_demo/soil_demo.F05
uv run emitool f05-import examples/f05_demo/soil_demo.F05 --specs examples/f05_demo/grammar --out runs/guide/f05/imported.toml
uv run emitool run runs/guide/f05/imported.toml --out runs/guide/f05
uv run emitool f05-export runs/guide/f05/imported.toml --template examples/f05_demo/soil_demo.F05 --specs examples/f05_demo/grammar --out runs/guide/f05/exported.F05
```

`f05-skeleton` lists the keyword paths of a deck with every meaning left as TODO (the start of a
grammar); `f05-import` without a grammar prints the deck's structure, and with one writes a
`soil_inversion` case holding the sounding (and the deck's layer model as `[soil]`, when the deck
has one); `run` inverts it; `f05-export` writes a case's sounding and layers back into a template
deck, rewriting only those lines and the method line (comment and blank lines that directly
follow a rewritten line go with it; every other line keeps its bytes), which is how the same
sounding is run in another program for the oracle tier of step 10. With your own decks the
commands are the same with the deck path and `--specs specs` (the default):

```text
uv run emitool f05-skeleton path/to/your_deck.F05
uv run emitool f05-import path/to/your_deck.F05 --out runs/soil/imported.toml
```

Binary, database and output files are refused at the boundary; only the ASCII input deck is
read.

## Step 2: route and circuits from KMZ to a right-of-way case

The pipeline route and the powerline centrelines come from the project's Google Earth files
(`docs/kmz.md`). `kmz-list` shows what a file holds; `kmz-to-case` builds the case.

```bash
uv run emitool kmz-list examples/row_demo.kml
uv run emitool kmz-to-case examples/row_demo.kml --template examples/fault_ladder_demo.toml --pipe "P1 Demo 24in" --line "C1 Demo 345 kV" --cross-section examples/row_cross_section_demo.toml --towers vertices --fault-tower 3 --out runs/guide/row/case.toml
uv run emitool validate runs/guide/row/case.toml
uv run emitool run runs/guide/row/case.toml --out runs/guide/row --report
```

The inputs of `kmz-to-case`:

| input | meaning | status |
| --- | --- | --- |
| the KMZ or KML | pipeline route (line placemark), one centreline per circuit, structure points, an `Origin` pin shared by every file of the corridor | project data |
| `--pipe NAME`, `--line NAME` | placemark names (exact, or a unique substring); repeat `--line` with one `--cross-section` each, in the same order | name |
| cross-section TOML, `[[conductors]]` | per conductor: `name`, `kind` (`phase`, `shield`, `neutral`), `lateral_m` (left of the direction of travel positive), `height_m` above grade, `radius_m`, `gmr_m`, `material = { sigma_c, mu_r }` | project data |
| `--towers vertices` or `--towers REGEX` | every centreline vertex is a structure (for centrelines drawn with one vertex per structure), or the point placemarks matching the pattern; they become the `[fault_ladder]` span lengths and ladder origin | project data |
| `--fault-tower N` | the faulted intermediate structure (1-based) | project data |
| `--depth-m` | pipe depth; default taken from the template pipe geometry | project data |
| `--template` | a project case file: its `soil`, `frequency`, `energization`, `terminations`, `fault_ladder`, `analysis`, `observation`, `criteria` are copied, and its pipe conductor supplies radius, gmr, material, coating | project data |
| `--projection`, `--origin` | UTM through pyproj (default `auto`) or the equirectangular fallback; the `Origin` pin as local (0, 0) | control |

Nothing is defaulted: a value missing from the template or the cross-section stops the command
with its name. The output case holds one `x,y,z` CSV sidecar per conductor next to it, and the
command validates it through the schema and the engine before it returns. Several pipelines are
several cases (the LEF engine models one pipe). Sag is not modelled; the engine sees the average
heights of the cross-section, as is usual in right-of-way studies.

The generated case runs the fault of the template on the real geometry. On the demo corridor
(1.9 km, six structures, the fault at the third) the ladder puts 0.065 of the fault current into
the faulted footing and the pipe reaches about 530 V at its start, which fails the IEEE 80 touch
limit of the template's 0.5 s clearing time; that is the kind of result steps 5 to 7 then work on.

## Step 3: energization, from the source model or from given currents

Phase currents are either entered (`[[energization.currents]]`, magnitude and angle per phase
conductor) or solved from the circuit (`[energization.source]`, `docs/source_model.md`): terminal
sources behind their sequence impedances, a load or a second source at the far end, the line
length, and for a fault the fault impedance and position. The source model is a different way of
stating the currents; the LEF engine runs identically afterwards (checked to 1e-12 in
`tests/benchmark/test_source_benchmarks.py`).

```bash
uv run emitool run examples/row_source_model_demo.toml --out runs/guide/energization
uv run emitool sweep examples/row_source_model_demo.toml energization.source.terminal_2.load_impedance_ohm.r 40,60,80
```

| field | meaning | status |
| --- | --- | --- |
| `[energization] mode` | `steady_state` or `fault` | project data |
| `shield_model` | `computed` (continuously grounded shield, current from the induced EMF), `given`, `split_factor` (IEEE 367 factor on the faulted phase), `fault_ladder` (per-span ladder currents, step 5) | project data |
| `[[energization.currents]] conductor`, `magnitude_a`, `angle_deg` | the given phase (and shield) currents | project data |
| `[energization.source] model = "voltage_impedance"` | the circuit solve | project data |
| `line_length_m` | terminal to terminal; omitted, the first phase polyline length is used and recorded | project data |
| `terminal_1`, `terminal_2` | `kind = "source"` with `voltage_kv_ll`, `angle_deg` and `z1_ohm`, `z0_ohm` (or `z_source_ohm`), `kind = "load"` with `load_impedance_ohm`, or `kind = "open"`; two sources need both angles | project data |
| `fault_impedance_ohm`, `fault_chainage_m` or `fault_at` | fault mode only; the chainage may come from the `[fault_ladder]` fault tower | project data |
| `charging`, `fault_solve` | nominal pi charging current (default on) and the coupled fault solve (default `full`): modelling switches with physically complete defaults | control |

The summary line `source model: ...` names the terminals, the solved currents and the charging
current; `summary["source"]` in `result.json` holds the terminal voltages and currents, the
charging shares, the Kron shield currents and, for a fault, I_1, I_2 and the fault voltage. On the
example (138 kV, 30 km, load 60 + 40j ohm per phase) the solve gives about 910 to 928 A per phase
and 3.2 V on the pipe; the sweep over the load resistance shows how the exposure follows the load.

## Step 4: steady state with the AC corrosion assessment

```bash
uv run emitool validate examples/row_steady_state_demo.toml
uv run emitool run examples/row_steady_state_demo.toml --out runs/guide/steady --report
```

| field | meaning | status |
| --- | --- | --- |
| `[soil] model`, `rho_ohm_m`, `thickness_m` | the step 1 model (`uniform`, `two_layer`, `multilayer`) | project data |
| `[frequency] fundamental_hz` | 60 or 50 Hz | project data |
| `[[conductors]]` pipe: `radius_m`, `gmr_m`, `material = { sigma_c, mu_r }`, `coating = { resistance_ohm_m2, thickness_m, eps_r }`, `geometry` or `geometry_file` | pipe steel, coating and route; `mu_r` of the steel is a calibration parameter the case states | project data |
| `[[terminations]]` | pipe ends: `ground` with `shunt_resistance_ohm`, `open`, or an insulating joint | project data |
| `[analysis] mode = "inductive_lef"` | the coupling engine (`docs/lef.md`) | project data |
| `earth_return`, `row_sectioning`, `line_rho_ohm_m` | kernel choice (`carson_clem`, `deri`, `exact`), the sectioning rule, and the homogeneous earth the line kernels use when the soil is layered | control, except `line_rho_ohm_m` which is project data |
| `[[observation]] along = "pipe"`, `spacing_m` | the profile chainage step | control |
| `[criteria] steady_state_touch_v` | the steady-state touch limit the project applies (NACE/AMPP SP0177 figures are the usual reference) | project data |
| `[criteria] ac_corrosion = { holiday_area_m2, current_density_limit_a_per_m2, voltage_limit_v, rho_ohm_m }` | the AC corrosion assessment of `docs/accorrosion.md`: holiday area, density and voltage thresholds (AMPP SP21424 / ISO 18086 figures), and optionally the local resistivity at pipe depth (otherwise the soil model's top layer, recorded as the source) | project data |

The summary prints the pipe per-unit-length parameters, the profile extremes (`|V|max` and its
chainage, `|E|max`), the currents with the shield current and shielding factor, the AC corrosion
line (`i_ac = 8 V / (pi rho d)` at the peak, with the resistivity source) and the criteria table
with PASS or FAIL and the margin. On the example the 500 m exposure gives 3.6 V and 8.1 A/m2 at a
1 cm2 holiday, both under the example thresholds.

## Step 5: fault with the current distribution and the IEEE 80 criteria

A single-phase fault puts the fault current on one phase. Two ways to state what the pipe faces:

```bash
uv run emitool run examples/row_fault_demo.toml --out runs/guide/fault --report
uv run emitool sweep examples/row_fault_demo.toml energization.fault.split_factor 0.4,0.6,0.8
uv run emitool run examples/fault_ladder_demo.toml --out runs/guide/fault_ladder --report
uv run emitool run examples/fault_source_model_demo.toml --out runs/guide/fault_source
```

The first case scales the total fault current by an IEEE 367 split factor (`shield_model =
"split_factor"`); the second solves the ladder of shield spans, tower footings and terminal
grounds (`docs/fault_ladder.md`) so that the faulted-phase and shield currents of every span the
pipe faces come from the line itself; the third lets the source model solve the fault current and
its two contributions and feeds them to the ladder.

| field | meaning | status |
| --- | --- | --- |
| `[energization.fault] faulted_phase`, `total_fault_a`, `split_factor` | the faulted conductor, the total fault current (absent with a source model) and the IEEE 367 earth-return portion | project data |
| `[fault_ladder] shields`, `span_m` and `n_spans` (or `span_lengths_m`), `tower_resistance_ohm` (or `tower_resistances_ohm`), `terminal_resistances_ohm`, `fault_tower`, `i_from_terminal_1_a`, `i_from_terminal_2_a`, `origin_chainage_m` | the ladder: shield wires, span lengths (from the KMZ structures in step 2), footing resistances, station grounds, the faulted tower, the contributions of the two terminals (solved by a source model when present) and where node 0 sits along the phase polyline | project data |
| `[criteria] fault_coating_stress_v`, `fault_structural_v` | the coating stress and structural limits the project applies | project data |
| `[criteria] fault_clearing_s`, `body_mass_kg`, `surface_layer_rho_ohm_m`, `surface_layer_thickness_m` | the IEEE 80 body model: clearing time, 50 or 70 kg body, crushed-rock layer (resistivity and thickness) that sets C_s; the touch and step limits are computed from them | project data |

The summary adds the ladder line (`fault current distribution: 100 spans, fault at tower 50,
split factor 0.097, fault-tower GPR 1.949e+04 V` on the example) and the criteria rows
`fault_coating_stress_v`, `fault_structural_v` and `fault_touch_v_ieee80`, the last one against
the IEEE 80 touch limit at the stated clearing time. On the example the split-factor case gives
410 V on the pipe (over the 255 V touch limit of a 0.5 s clearing with no surface layer) and the
ladder case 89 V, because the shield wire carries most of the fault current back along the line
and the exposure faces only the share of the span it sits on.
`analysis.mode = "fault_distribution"` runs the ladder alone (tower GPRs, shield currents, split
factor) without a pipe.

## Step 6: mitigation sizing with sweeps

Mitigation elements (`docs/mitigation.md`) are declared in `[[mitigation]]`: a zinc ribbon or
gradient control wire as a distributed conductance over a chainage range (or as a coupled second
line with bonds), and decouplers (solid-state decouplers, polarization cells) as discrete grounds.
The example stretches the steady-state exposure to 3 km, where the unmitigated pipe exceeds both
thresholds (21.6 V, 48.7 A/m2), and adds a ribbon over the exposure with decouplers at both ends.

```bash
uv run emitool validate examples/row_mitigation_demo.toml
uv run emitool run examples/row_mitigation_demo.toml --out runs/guide/mitigation --report
uv run emitool sweep examples/row_mitigation_demo.toml mitigation.zn_ribbon.end_m 1000,2000,3000
uv run emitool sweep examples/row_mitigation_demo.toml mitigation.ssd_east.resistance_ohm 0.5,2,10
```

| field | meaning | status |
| --- | --- | --- |
| `[[mitigation]] name`, `kind = "ribbon"`, `model = "distributed"` or `"coupled"` | the element and its model | name, control |
| `start_m`, `end_m` | the pipe chainage range the ribbon covers | project data |
| exactly one of `conductance_s_per_m`, `resistance_to_earth_ohm`, or `radius_m` + `depth_m` (+ optional `rho_ohm_m`) | the ribbon conductance to earth: given, from the element resistance, or from Sunde's horizontal-wire formula with the soil resistivity at the ribbon depth (the source is recorded) | project data |
| coupled model: `offset_m`, `material = { sigma_c, mu_r }`, `bond_resistance_ohm`, `bond_spacing_m` or `bond_chainages_m` | the ribbon as a conductor beside the pipe with its bonds | project data |
| `kind = "decoupler"`, `chainage_m`, `resistance_ohm` | a discrete ground at a chainage with the resistance of its electrode to remote earth | project data |

The sweep table reports `v_max_v`, `e_max_v_per_km` and `j_ac_max_a_per_m2` per value, so the
ribbon extent and the decoupler resistance are sized against the touch voltage and the corrosion
density together. Two things the sweeps show on the example: a ribbon grown from one end sits
above the unmitigated value at its first step (24.6 V at 1000 m against 21.6 V), because grounding
one end moves the potential zero there and lifts the far end, and falls below it only as the
ribbon extends (18.6 V at 2000 m); only the ribbon over the whole exposure (3000 m) brings the pipe
to 9.1 V and 20.6 A/m2. And a decoupler helps only when its resistance is small against the
pipe's own series impedance over the exposure (0.5 ohm against 10 ohm moves the result from 8.9 to
10.4 V here). The element currents to earth are in the summary (`mitigation ... I_earth`), so the
decoupler and ribbon ratings follow from the same run. A ribbon given by its geometry is swept
through `radius_m` or `depth_m` (Sunde recomputed), a ribbon given by `conductance_s_per_m` through
that field; `sweep` only changes keys that exist in the case.

## Step 7: the combined fault case

`analysis.mode = "fault_combined"` puts the inductive pipe potential and the earth potential of
the faulted structure's footing, through which the earth-return portion of the fault enters the
soil, into one case (`docs/combined.md`; `docs/reporting.md` for the outputs, `docs/grounding.md`
for the electrode solve). By default (`analysis.coupling = "coupled"`) the pipe, its distributed
ribbons, the rod electrodes of decouplers and appurtenances and the footing all leak into one
earth potential field and are solved as one conductive system together with the pipe's
transmission-line network. `coupling = "superposition"` is the comparison switch: the inductive
pipe potential plus the footing's field, the pipe collecting no current conductively. Every
coupled run solves the superposition first and reports it beside its own values (the
`superposed:` line, `summary["superposition"]`, the report's headline table and figure), so a
coupled result always shows what the coupling changed. Coating stress is
`|V_pipe - phi_earth(pipe depth)|`, touch `|V_pipe - phi_earth(grade)|`.

```bash
uv run emitool run examples/fault_combined_demo.toml --out runs/guide/combined --report
uv run emitool run examples/fault_coupled_demo.toml --out runs/guide/coupled --report
uv run emitool sweep examples/fault_coupled_demo.toml appurtenances.ts_250.resistance_ohm 0,1,10
```

| field | meaning | status |
| --- | --- | --- |
| a `ground_electrode` conductor (`radius_m`, `geometry`, `material`) | the footing or counterpoise of the faulted structure, placed in the pipe's frame | project data |
| `[energization.fault] split_factor` | the portion of the fault current entering the footing (and the inducing current), unless the fault ladder (`shield_model = "fault_ladder"`) supplies the footing current | project data |
| `[analysis] coupling` | `coupled` (the default, the complete model) or `superposition` (the comparison model) | control |
| `[analysis] max_segment_m`, `gauss_points` | footing and rod segmentation of the conductive solve | control |
| `[analysis] pipe_segment_m` | the longest pipe piece of the coupled solve (the pipe leaks uniformly per piece); the default 5 m against 2.5 m moves the example's coating stress maximum by 3e-4 and a rod test station's touch by 1 % (`docs/combined.md`) | control |
| `[[appurtenances]] name`, `chainage_m` | touchable metal bonded to the pipe (test station, valve) at a chainage, assessed in the appurtenance touch row | name, project data |
| `resistance_ohm` | alone: a lumped ground to remote earth (> 0); omitted: an ungrounded appurtenance with touch `\|V_pipe(x) - phi(grade)\|` | project data |
| `rod = { length_m, radius_m, depth_m, offset_m }` | a vertical rod beside the pipe: length, radius, depth of its top below grade, horizontal offset (positive to the left of the pipe direction, never 0); with a rod `resistance_ohm` is the lead and device resistance between the pipe and the rod and must be stated, `0` meaning a direct bond | project data |
| `[[mitigation]] kind = "decoupler"` with `rod = { ... }` | a decoupler on a rod electrode: `resistance_ohm` is then the device and lead resistance (0 allowed) and the rod leaks into the field; without a rod the decoupler is the lumped ground of step 6 | project data |
| distributed ribbon `radius_m`, `depth_m`, `offset_m` | the ribbon's position beside the pipe, required by the coupled solve (a bare wire in the field) | project data |
| `[criteria]` as in step 5 | coating stress, structural and IEEE 80 touch limits; the appurtenance touch is held to the same touch limit | project data |

The summary gives the inductive extreme, the conductive part (earth current, resistance and GPR
of the footing alone, earth potential at the pipe and its chainage), the coupled coating stress and
touch maxima with the superposed values beside them, the pipe leakage and solve line, one line per
ribbon and per appurtenance (coupled and superposed touch) and the criteria rows. On the combined
demo a 5 m x 5 m footing 12.5 m from the pipe at mid-exposure raises the coating stress from 410 V
(inductive alone) to 6587 V coupled against 7653 V superposed: the well-coated 500 m pipe acts as
a short floating electrode that collects current where the footing's field is high and sheds it
along its length, which puts its metal at about 1.2 kV and takes 13.9 % off the superposed stress
at the footing while the footing GPR moves by about 1e-4. The conductive part dominates near
faulted structures and the footing distance is a project datum of the first rank. The coupled demo
(`examples/fault_coupled_demo.toml`) is the same case with a 200 m zinc ribbon around the footing,
a rod test station at 250 m bonded directly and an ungrounded one at 400 m: the ribbon collects
the footing's field (gross 1863 A, net 55 A) and bonds it to the pipe, the coating stress maximum
falls from 7653 V (superposed, at the footing) to 2393 V (coupled, now at the pipe ends where the
earth potential is small), the rod station's touch falls from 7712 V to 1898 V, and the ungrounded
station 150 m away rises from 730 V to 1952 V because the pipe carries the collected potential
there. A bare conductor bonded to the pipe near a faulted footing is a conductive path from the
fault into the pipe system, which is why the ribbon current and the appurtenance touch values
stand beside the coating stress. The sweep over the rod station's lead resistance (0, 1, 10 ohm)
moves the worst appurtenance touch from 1952 V to 1985 V and the coating stress by 8 V, the kind
of question an isolated test station or a decoupler raises. With `shield_model = "fault_ladder"` the
ladder's footing current replaces `split_factor x total_fault_a`; `[[mitigation]]` elements apply
here as well, the coupled-model ribbon (`model = "coupled"`) only with
`coupling = "superposition"`.

## Step 8: a substation or pole ground from KMZ, LF and frequency-domain modes

Grounding grids and pole grounds are drawn in Google Earth (a yard polygon, lead bars, rods, an
`Origin` pin) and become a grounding case with `kmz-to-grounding` (`docs/kmz.md`, grounding
section): polygons become rings, line placemarks bars, point placemarks rods, and `--mesh` fills a
polygon with a grid of the given spacings clipped to it. The template supplies the soil, the
injection, the criteria, the surface grid and the electrode data.

```bash
uv run emitool kmz-list examples/substation_demo.kml
uv run emitool kmz-to-grounding examples/substation_demo.kml --template examples/substation_demo_grounding.toml --mesh Yard --spacing-x 7 --spacing-y 7 --bars Lead --rods Rod --inject yard_perimeter --margin-m 12 --out runs/guide/substation/case.toml
uv run emitool run runs/guide/substation/case.toml --out runs/guide/substation --report
uv run emitool kmz-to-grounding examples/substation_demo.kml --template examples/substation_demo_grounding_freq.toml --mesh Yard --spacing-x 7 --spacing-y 7 --bars Lead --rods Rod --inject yard_perimeter --margin-m 12 --out runs/guide/substation_freq/case.toml
uv run emitool run runs/guide/substation_freq/case.toml --out runs/guide/substation_freq --report
uv run emitool run examples/pole_ground_multilayer.toml --out runs/guide/pole --report
uv run emitool run examples/ieee80_b1_grid.toml --out runs/guide/b1
```

| input | meaning | status |
| --- | --- | --- |
| the KMZ | site polygon(s), bar lines, rod points, `Origin` pin | project data |
| `--mesh NAME --spacing-x --spacing-y`, `--ring`, `--bars`, `--rods` | which placemarks become which elements, and the mesh spacings | project data |
| template `ground_electrode` conductors | burial depth, radius and material of bars, rings and mesh (the horizontal one); rod length, radius and material (the vertical one); `--depth-m`, `--radius-m`, `--rod-length-m`, `--rod-radius-m` override | project data |
| template `[soil]` | the step 1 model, `uniform`, `two_layer` or `multilayer` (N layers through the digital-filter kernel) | project data |
| template `[[energization.injections]] magnitude_a`, `--inject NAME` | the grid current (the fault current share entering the grid) and the element that receives it | project data |
| template `[analysis] mode` | `lf_grounding` (equipotential metal, the resistance and GPR) or `freq_grounding` (longitudinal impedance of the conductors at `[frequency]`, one injection point) | project data |
| `max_segment_m`, `gauss_points`, `junction_tolerance_m`, `connect_crossings` | segmentation and node detection; the tolerance joins mesh pieces, lead ends and rod tops, and must be above 0 in `freq_grounding` | control |
| template `[[observation]] along = "surface_grid"`, `spacing_m`, `stride_m`, `--margin-m` | the touch and step grid: spacing, the step stride (1 m), and the bounds as the polygon's box plus the margin | control (bounds are a modelling choice the case states) |
| template `[criteria]` | clearing time, body mass, surface layer, as in step 5 | project data |

The summary prints the resistance (or the complex impedance and the far-node potential ratio in
the frequency-domain mode), the GPR, the soil kernel, each grid's touch and step maxima with their
positions, and the IEEE 80 touch and step rows. The two modes agree on the demo yard (5.27 ohm,
touch maximum 7.05 kV at the grid corner 12 m outside the mesh, where touching a structure bonded to
the grid is assessed); the pole example in its invented five-layer soil shows the frequency-domain
summary with a 36.5 ohm impedance. The IEEE 80 Annex B.1 grid is the reference case of the
grounding module: 2.65 ohm and a mesh voltage of 952 V against the standard's closed forms
(2.78 ohm, 1002 V) and the EPRI numerical cross-check (2.67 ohm, 984 V), see
`docs/verification.md`. `EMITOOL_GREENS_BACKEND=numpy` reproduces a run without numba and
`EMITOOL_SURFACE_METHOD=direct` sends layered-soil surface grids through the direct kernel.

### Step 8b: the full-wave harmonic impedance of an electrode

`analysis.mode = "em_fields"` solves a grounding electrode with the retarded thin-wire kernels of
a homogeneous lossy earth (`docs/fullwave.md`): the impedance seen by the injected current over an
explicit frequency sweep, from power frequency to the MHz range, with the surface potential, touch
and step at grade at every frequency. It is the harmonic-impedance study of the full-wave
grounding literature (the Grcev-type curves) for a rod, a counterpoise or a small grid.

```bash
uv run emitool run examples/rod_harmonic_impedance.toml --out runs/guide/fullwave --report
```

| field | meaning | status |
| --- | --- | --- |
| `[soil] model = "uniform"`, `rho_ohm_m`, `eps_r` | the homogeneous earth: resistivity and relative permittivity (`eps_r` is required here and refused in every other mode) | project data |
| `[frequency] sweep_hz` | the explicit list of frequencies of the sweep (required here, refused elsewhere); `fundamental_hz` stays the power frequency | project data |
| `ground_electrode` conductors, one `[[energization.injections]]` | thin-wire conductors buried or at grade and the one injection whose node reads the impedance | project data |
| `[analysis] max_segment_m`, `gauss_points` | segmentation, as in the other grounding modes | control |
| `[analysis] segments_per_wavelength` | every segment must be shorter than the complex wavelength `2 pi / \|k\|` of the earth at the highest sweep frequency divided by this number (default 10, the rule of thumb of the literature); an under-resolved case is refused with the limit in the message | control |

Limits, stated in `docs/fullwave.md`: the soil is homogeneous (a two-layer or multilayer soil is
refused in this mode, there is no layered full-wave kernel), the conductors are thin wires buried
or at grade (conductors in air are not modelled), and one electrode system with one injection is
solved per case. At power frequency the resistive part tends to the quasi-static solve of
`freq_grounding` (the summary prints the raw `Z(f)` of the full-wave literature and the static
reference without the uniform Lorenz-gauge term, which is the quantity the quasi-static solve
tends to), while the inductance of horizontal conductors follows the modified image theory of the
earth-air interface rather than the quasi-static mode's image at infinity; `docs/fullwave.md`
states the comparison and its limits. On the example the 10 m rod reads 11.88 ohm at 50 Hz
(Dwight's closed form gives 11.98 ohm), stays resistive to about 100 kHz and rises to 58 ohm at
10 MHz with a 17.5 degree angle; the sweep of 17 frequencies takes well under a second.
`examples/grid_harmonic_impedance.toml` is the same study on a 20 m square grid with 5 m meshes
(400 segments); its sweep takes about 40 s single-threaded, so the walkthrough names it without
running it.

### Step 8c: transient GPR of an electrode (lightning-type current)

`analysis.mode = "transient"` takes the harmonic impedance sweep of step 8b into the time domain
by the frequency-domain method (`docs/transients.md`): the injected current i(t) of
`[transient.source]` is sampled on a uniform grid, transformed, multiplied by the harmonic
transfer functions of the sweep interpolated onto the FFT grid, and transformed back. The result
is the transient GPR at the feed, the crest of the potential at every node, the potential, touch
and step at the probe points (touch and step are the quantities to use; the probe potential is a
Lorenz-gauge potential whose crest and time depend on the convention, `docs/transients.md`), the
transient impedance z(t) = v(t) / i(t), the impulse impedance Z_imp = v_max / i_max and the
impulse coefficient A = Z_imp / R_LF.

```bash
uv run emitool run examples/rod_lightning_demo.toml --out runs/guide/transient --report
```

| field | meaning | status |
| --- | --- | --- |
| `[soil]`, `[frequency] sweep_hz`, the conductors, one injection, `[analysis]` | as in step 8b; the injection is `magnitude_a = 1.0` (per ampere), the waveform carries the current | project data |
| `[transient] time_step_s`, `window_s` | the time step dt (f_nyq = 1 / (2 dt) must carry the current spectrum) and the window T (the current must have decayed within it); the grid takes the next power of two of samples | project data |
| `[transient.source]` | the current: `double_exponential` (i0_a, alpha_per_s, beta_per_s), `heidler` (i0_a, tau1_s, tau2_s, n) or `sampled` (a CSV sidecar `time_s,current_a`), with an optional `delay_s`; no standard waveform is defaulted | project data |
| `[[transient.probes]]` | points at grade followed in time, each with an optional `step_to_m` partner for the step voltage | project data |
| `[transient] tail_cutoff`, `spectrum_cutoff`, `store_node_potentials` | numerical controls of the tail and spectrum checks (1e-3) and the output switch for the full node histories | control |

The engine refuses a window too short for the current (naming the time at which it falls below
the cutoff), a time step too coarse (naming the spectrum ratio at the Nyquist frequency), a sweep
that starts above the FFT frequency step or ends below the highest frequency the current spectrum
reaches, and a phase step of 90 degrees or more between neighbouring sweep points; every ratio the
checks used is in the summary. On the example (the 10 m rod of step 8b, an illustrative Heidler
current of 10 kA with tau1 = 1 us, tau2 = 50 us and n = 10) R_LF is 11.90 ohm, the GPR crest
149.7 kV at 1.14 us against the current crest of 9985 A at 1.76 us, so Z_imp = 14.99 ohm and
A = 1.26 (the rod is inductive at a microsecond front); the touch voltage 1 m from the rod crests
at 117 kV and the step over the next metre at 14.2 kV. The run takes a few seconds (the interpreter
start-up, the report's figures and 0.4 s in the engine). `docs/transients.md` gives the measured
interpolation band, the ringing of the double-exponential waveform and the Lorenz-gauge tail of
the response.

## Step 9: reports and the provenance record

```bash
uv run emitool report runs/guide/steady/<run_id> --pdf --vtk
```

`run --report` writes `report.html` into the run directory; `report` rebuilds it from the run's own
files and adds `report.pdf` and the VTK files (`conductors.vtk`, `surface_grid<k>.vtk`,
`pipe_profile.vtk` for ParaView or PyVista) on request (`docs/reporting.md`). The report opens
with the limitation statement (independent implementation of published methods; PASS/FAIL rows
compare results with the limits in the case file; results require review by a qualified
engineer; no warranty), which the PDF cover repeats, and holds the headline tables of the run
kind, the criteria table, the notes the solver recorded, the figures, the solver settings and the
provenance record. The text summary of `run` prints the sentence on review by a qualified
engineer under its criteria table.

`provenance.json` is what makes a run reproducible and reviewable. It holds the tool version (from
the git tag, `docs/release.md`), the case name, the absolute path of the case file (also printed
in the report's provenance table, so both show the folder names of the machine that ran the case)
and the SHA-256 of the canonical case content (so a changed input is a changed hash), the schema
version, the analysis mode, the run id and UTC timestamp, the Python version, platform and
machine, the versions of numpy, scipy, pydantic and xarray, the BLAS and OpenMP thread pins, and
the solver settings of the run: the earth-return and internal-impedance kernels, the line
resistivity, the shield model, the ROW sectioning rule, the observation spacing, the
`[fault_ladder]` summary, the mitigation elements, the AC corrosion inputs with the resistivity
source, the source model block, and for grounding runs the segmentation, Gauss points, node
detection and injections. A sweep adds the swept parameter and value. Nothing in it is read from
another program's files.

The tool version in `provenance.json` is the version of the installed package, which uv computes
when it builds the editable install: on every sync and every `uv run` when `pyproject.toml`, the
commit or the tags change (`[tool.uv] cache-keys` in `pyproject.toml`, `docs/release.md`). It is
therefore only as fresh as the last sync, and uncommitted edits made after that sync are not
reflected in it; when a run has to be traced to a tree state, compare `uv run emitool version`
with `git describe --tags --long --dirty`, and force a rebuild with
`uv sync --extra dev --extra fast --reinstall-package emitool` when they disagree.

## Step 10: the oracle tier and a private fixture

The suite has four tiers that always run (`tests/unit`, `tests/benchmark`,
`tests/needs_confirmation` as non-strict xfails, `tests/roundtrip`) and an opt-in oracle tier that
compares the tool with reference results the user obtained for the same case with another program
and typed into a private fixture. The tool never opens or parses an output or database file of
another program, the fixtures (`tests/data/private/`) are git-ignored, and no oracle reference
values or oracle results ship with the repository.

```bash
uv run pytest -q -p no:cacheprovider
uv run pytest tests/oracle --run-oracle -q -p no:cacheprovider
```

Without a fixture the oracle tests skip and name the fixture they looked for. To add one:

1. Soil inversion: run the same sounding in both programs (`f05-export`, step 1, writes the case's
   sounding into one of your own F05 decks) and write `tests/data/private/soil_oracle.toml` with
   the `[sounding]` block of the case and a `[reference]` block holding the reference layer
   resistivities and thicknesses, optionally the reference apparent resistivities at the readings,
   and `tolerance_pct` (`tests/oracle/test_soil_oracle.py` documents the keys). The test checks
   that the tool's forward response of the reference model matches the reference curve, and that
   the tool's inversion with the same layer count fits the readings as well as the reference
   model to within the band and reproduces its top and bottom layer resistivities within the band.
2. Frequency-domain grounding: write `tests/data/private/grounding_oracle_<name>.toml` with the
   soil, the frequency and injection, the conductors (coordinates, radii, conductor type codes or
   the material), and a `[reference]` block with the reference GPR, the number of segments of the
   reference solve, its observation points and potentials, its node detection distance and the
   tolerance bands (`tests/oracle/test_grounding_oracle.py` documents the format, imperial units
   included). The tests check the Green's function against the reference potentials for
   single-conductor, single-segment cases, the GPR with a fine segmentation (for a single
   conductor also with the reference segment count), and every off-conductor observation
   potential.
3. Keep the comparison (fixture name, bands, measured deviations) with your private fixtures; the
   repository publishes no oracle results.

F05 round trips of your own decks run in `tests/roundtrip` when decks are present under
`tests/data/private/f05/` (byte identity of the lossless reader).

## Running everything

```bash
sh scripts/guide_walkthrough.sh
pwsh scripts/guide_walkthrough.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/guide_walkthrough.ps1
```

Both scripts clear `runs/guide/`, run the commands of steps 0 to 9 in order (the test commands of
step 10 are left to you, and its oracle tier needs private fixtures; the 40 s grid sweep of step 8b
is named, not run) and stop at the first failure. `sh scripts/guide_walkthrough.sh` under Git Bash
is the tested route on Windows; the walkthrough takes four to five minutes on a 16-thread machine
with the compiled kernels. The PowerShell script runs under PowerShell 7 (`pwsh`) or, under
Windows PowerShell 5.1, through the `powershell -NoProfile -ExecutionPolicy Bypass -File` form,
because the default execution policy of desktop Windows refuses every `.ps1` file and `pwsh` is
not installed on Windows by default. `tests/unit/test_docs.py` checks that every command block of
this guide names existing example files and CLI commands and that the scripts carry the guide's
commands in order and nothing else; `tests/unit/test_examples.py` checks that every shipped case
file validates and converts, that this guide names every shipped file and that the scripts run
every case file except the one named above.
