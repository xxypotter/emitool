# Mitigation elements in the inductive LEF engine (Phase 8 part 2)

Module `emitool.engine.lines.mitigation` (elements, conductance sources, checks, results),
`emitool.engine.lines.network.solve_coupled_lines` and `emitool.engine.lines.tl.CoupledSegment`
(two coupled lines); case block `[[mitigation]]`; consumed by `run_inductive_lef(..., mitigation=)`,
so by `analysis.mode = "inductive_lef"` (steady state and fault, every `shield_model` including
`fault_ladder`) and by `fault_combined`. The AC corrosion assessment of `docs/accorrosion.md` runs
on the mitigated profile and its density is the metric of a mitigation sweep.

Public sources: Sunde, Earth Conduction Effects in Transmission Systems (1949), for the horizontal
wire resistance (also IEEE Std 80 Table 7 and Dwight 1936); Wedepohl (1963) and Paul, Analysis of
Multiconductor Transmission Lines, chapter 4, for the modal two-port of coupled lines; Dabkowski and
Taflove / EPRI EL-904 (1978) and NACE/AMPP SP0177 for the mitigation practice (gradient control wires,
grounding of the pipe ends through decouplers).

## Elements

All chainages are pipe chainages in metres from the pipe start and are checked against the pipe
length; element names must be unique; nothing is defaulted except the switches named below.

### Ribbon, model = "distributed" (zinc ribbon, gradient control wire)

The ribbon is continuously bonded to the pipe over `[start_m, end_m]` and its own series impedance
is neglected: it adds a conductance per metre to the coating admittance of the pieces it covers,

    Y'(x) = Y_coating + g_m          for start_m <= x <= end_m

(segments are cut at `start_m` and `end_m`). `g_m` comes from exactly one source; the summary
records which one (`conductance_source`):

| source | case fields | formula |
|---|---|---|
| `conductance_s_per_m` | `conductance_s_per_m` | given |
| `resistance_to_earth_ohm` | `resistance_to_earth_ohm` (whole element) | `g_m = 1 / (R L)`, `L = end_m - start_m` |
| `sunde` | `radius_m`, `depth_m`, optional `rho_ohm_m` | `R = rho / (pi L) (ln(2 L / sqrt(2 a h)) - 1)`, `g_m = 1 / (R L)` |

With the Sunde source the soil resistivity at the ribbon depth is taken from the case soil model
(the layer that contains `depth_m`, an interface belonging to the layer below) unless `rho_ohm_m`
is given. The element current to earth is `int g_m V(x) dx` over the range, evaluated exactly from
the segment shunt currents (each piece leaks `I_start - I_end` through its total shunt admittance,
the fraction `g_m / Y'` through the ribbon).

What the model leaves out, by construction: the ribbon as a conductor. A real bare ribbon runs in
the same field as the pipe, carries longitudinal current and couples back to the pipe; the
distributed model is the limit in which the ribbon carries no longitudinal current and sits at the
pipe potential everywhere (the coupled model below reproduces it in that limit, see the tests).

### Ribbon, model = "coupled"

The ribbon is a second bare line parallel to the pipe over `[start_m, end_m]` at horizontal offset
`offset_m` (signed, positive to the left of the pipe direction, the convention of the ROW
sections' `lateral_offset_m`) and depth `depth_m`, of radius `radius_m` and `material`
(`sigma_c` and `mu_r`, both stated in the case: zinc about 1.67e7 S/m and mu_r 1; a galvanized
steel gradient control wire has a steel core with mu_r well above 1, so no default is offered).
The ribbon centre must lie outside the pipe steel, `hypot(offset_m, depth_m - pipe depth) >
pipe radius + radius_m`, because the pipe to ribbon mutual impedance below is the thin-wire value
at the centre-to-centre distance; a ribbon 1 m beside the axis of a 34-in pipe is a typical
position. Per metre:

- series impedance `Z_r = Z_int(solid round conductor, sigma_c, mu_r, f) + Z_earth(depth, radius)`
  with the case `analysis.earth_return` method (`impedance.self_impedance`, the same construction
  as the pipe's `pul.pipe_pul`);
- pipe to ribbon mutual impedance `Z_pr = mutual_impedance(f, rho, z_pipe, -depth_m, |offset_m|)`;
- shunt conductance `g_r` from the same three sources as above (the geometry is always required
  for the position and the series impedance, so a given conductance may still override Sunde);
- driving field `E_r = -sum_k Z_rk I_k` per ROW section from the ribbon's own position relative to
  every phase and shield conductor (horizontal distance `|lateral_k - offset_m|`, conductor heights
  from the section), with the same per-section currents as the pipe.

Pipe and ribbon form a 2 x 2 transmission line on every piece inside the range:

    dV/dx = -Z I + E,   dI/dx = -Y V,   Z = [[Z_p, Z_pr], [Z_pr, Z_r]],   Y = diag(Y_coating, g_r)

solved exactly by modal decomposition `Z Y = T diag(gamma_k^2) T^-1`: the particular solution is
`I = Z^-1 E` (the Norton injection `J = Z^-1 E` generalises the scalar `E / Z`), the homogeneous
part gives the multiconductor pi equivalent

    [I1; -I2] = [[Y_c coth(Gamma l), -Y_c csch(Gamma l)], [-Y_c csch(Gamma l), Y_c coth(Gamma l)]] [V1; V2] + [-J; +J],
    Gamma = T diag(gamma_k) T^-1,   Y_c = Z^-1 Gamma,

stamped on the four nodes (pipe start, ribbon start, pipe end, ribbon end). Ribbon nodes exist at
every pipe node inside the range; bonds are conductances `1 / bond_resistance_ohm` between the pipe
node and the ribbon node at `bond_chainages_m` (or every `bond_spacing_m` from `start_m`, both ends
included); `bond_resistance_ohm = 0` merges the two nodes (a direct bond). Both ribbon ends are
open. Pieces inside the range are subdivided by the largest modal attenuation constant. The
mutual coupling between pipe and ribbon is therefore exact, not iterated; `mutual_coupling = false`
is a diagnostic switch that drops `Z_pr` (the two lines then interact through the bonds only).
Coupled ribbons must not overlap each other (a three-conductor piece is not built); a ribbon may
cross an insulating joint of the pipe (its node stays single there) but a bond may not sit on one.

Results per coupled ribbon: the ribbon potential profile (on the pipe observation chainages inside
the range plus the ribbon nodes), the bond currents (pipe to ribbon, `(V_p - V_r) / R`, or from the
ribbon's KCL at a merged node) and the current to earth `int g_r V_r dx` from the ribbon segment
currents.

Two physical points the coupled model makes visible and the distributed model hides:

- a grounded bare conductor beside the pipe shields it even without bonds (it carries induced
  current that opposes the field), and
- the ribbon is itself induced: a well bonded ribbon close to the pipe (offset small against the
  depth of the Carson earth return) has nearly the pipe's EMF and earth-return impedance, so the
  pair behaves as one conductor with the summed admittance, which is why the two models agree
  within a few percent in that configuration (unit test: 1.1 % at 1 m offset, stated band 3 %;
  the difference grows slowly with the offset, 1.5 % at 2 m in the same case).

### Decoupler

`kind = "decoupler"`: a shunt branch of `resistance_ohm` (the resistance of its grounding
electrode to remote earth) at `chainage_m`; solid-state decoupler, polarization cell or any
discrete ground, all conducting at power frequency. It goes through the `grounds` path of the
network solve, so a decoupler at the pipe start or end gives the same result as a `Termination`
ground of the same resistance (unit test, 1e-12), and `chainage_m` may be 0 or the pipe length.
Its current to earth is `V(chainage) / R`. With a `rod` (length, radius, top depth, offset from
the pipe) `resistance_ohm` becomes the device and lead resistance (0 allowed) and the rod's LF MoM
resistance in the case soil is added for the inductive solve; the coupled conductive solve of
`fault_combined` keeps the rod in the earth potential field (docs/combined.md).

### Position of a distributed ribbon, appurtenances (Phase 9b item C)

A distributed ribbon may state `radius_m`, `depth_m` and `offset_m` beside a given conductance
(or take them as its Sunde geometry); the coupled conductive solve of `fault_combined` needs the
position because the ribbon is then a bare wire in the footing's earth potential field, bonded to
the pipe, collecting conductive current. `[[appurtenances]]` (test stations and other touchable
metal bonded to the pipe, with a lumped ground, a rod, or ungrounded) belong to the same mode.
Both are described in docs/combined.md; the inductive part treats a grounded appurtenance as a
discrete ground like a decoupler.

## Case file

```toml
[[mitigation]]
name = "zn_ribbon"
kind = "ribbon"
model = "distributed"            # or "coupled"
start_m = 0.0
end_m = 3000.0
radius_m = 0.008                 # Sunde source: radius_m + depth_m (+ optional rho_ohm_m)
depth_m = 1.2
# conductance_s_per_m = 3.2e-3   # or this
# resistance_to_earth_ohm = 0.1  # or this (whole element)

[[mitigation]]
name = "zn_coupled"
kind = "ribbon"
model = "coupled"
start_m = 0.0
end_m = 3000.0
radius_m = 0.008
depth_m = 1.2
offset_m = 1.0                   # left of the pipe direction; negative = right; outside the pipe steel
material = { sigma_c = 1.67e7, mu_r = 1.0 }   # both required (zinc)
bond_resistance_ohm = 0.05       # 0 = direct bond (merged nodes)
bond_spacing_m = 100.0           # or bond_chainages_m = [0.0, 1500.0, 3000.0]
# mutual_coupling = true         # diagnostic switch, default true

[[mitigation]]
name = "ssd_west"
kind = "decoupler"
chainage_m = 0.0
resistance_ohm = 2.0
```

Validation: a ribbon needs exactly one conductance source (a coupled ribbon needs the geometry
in any case), `end_m > start_m`, a coupled ribbon needs a non-zero `offset_m`, `material` with
`sigma_c` and `mu_r`, `bond_resistance_ohm` and exactly one of `bond_chainages_m` /
`bond_spacing_m` with every bond inside the range, a positive conductance (with `g = 0` the
pipe-ribbon admittance matrix is singular; the distributed model keeps `g = 0` as the unmitigated
limit) and a centre at least the pipe radius plus the ribbon radius away from the pipe axis over the
pipe depths inside its range (the message names the computed distance and the required one); a
decoupler needs `chainage_m` and `resistance_ohm` and no ribbon fields; names unique;
`[[mitigation]]` applies to `inductive_lef` and `fault_combined`. The clearance is checked by the
schema for a pipe with inline geometry and by the loader for every pipe (sidecar geometries
included); chainages against the pipe length and the soil resistivity at the ribbon depth are
resolved in the loader (`loader.to_mitigation`), so `emitool validate` reports them all.

## Outputs

- `LefResult.mitigation`: `MitigationElementResult` per element; summary entries under
  `mitigation` in `result.json` (`name`, `kind`, `model`, range or chainage, `resistance_ohm` (the
  decoupler's, or `1 / (g L)` for a ribbon), `conductance_s_per_m`, `conductance_source`,
  `current_to_earth_a` as magnitude and angle, `current_to_earth_gross_a`, and for coupled ribbons
  `ribbon_profile`, `ribbon_v_max_v`, `bonds` with their currents, `bond_current_max_a`). The net
  current to earth of a ribbon is a phasor integral: it cancels for an antisymmetric profile
  (open pipe, symmetric exposure), which is why the gross value (sum of the piece magnitudes) is
  reported beside it.
- `result.nc`: `element` dimension with `mitigation_current_a`, `mitigation_current_angle_deg`,
  `mitigation_start_m`, `mitigation_end_m`, `mitigation_resistance_ohm`; attributes
  `mitigation_names` and `mitigation_json` (summaries without profiles); `ribbon_v_mag_<name>` on
  the pipe chainage (NaN outside the range) for coupled ribbons.
- CLI text summary: one `mitigation <name> (<kind>)` line per element; HTML report: the
  "Mitigation elements" table and, with a coupled ribbon, the figure "Ribbon potential against pipe
  potential" with the bonds marked.
- `sweep`: `mitigation.<name>.<field>` addresses an element by name
  (`mitigation.zn_ribbon.end_m`, `mitigation.zn_ribbon.conductance_s_per_m`,
  `mitigation.ssd_east.resistance_ohm`); the table reports `v_max_v`, `e_max_v_per_km` and, with
  `[criteria] ac_corrosion`, `j_ac_max_a_per_m2`, so a ribbon can be sized against the touch
  voltage and the corrosion density together. A sweep only changes a key that exists in the case
  file: the example ribbon is given by its geometry, so sweep `mitigation.zn_ribbon.radius_m` or
  `.depth_m` (Sunde recomputed at every value) or restate the ribbon with `conductance_s_per_m`
  (or `resistance_to_earth_ohm`) before sweeping that field.

## Design notes from the example

`examples/row_mitigation_demo.toml` stretches the steady-state ROW example to a 3 km exposure:
without mitigation 21.6 V and 48.7 A/m2 at the 1 cm2 holiday (over the 15 V and 30 A/m2 example
thresholds), with the Sunde ribbon (0.10 ohm over 3 km, g = 3.2e-3 S/m) and 2 ohm decouplers at
both ends 9.1 V and 20.6 A/m2. Two effects worth knowing when sizing:

- grounding one end only (a short ribbon or a single decoupler at one end) moves the potential
  zero to that end and raises the far end towards twice the unmitigated value; the benchmark
  sweep shows |V|max falling monotonically as the ribbon grows from one end, but the first steps
  stay above the unmitigated case until the ribbon covers most of the exposure. A ribbon grown
  symmetrically about the middle of a symmetric exposure keeps the potential zero in place and
  lowers |V|max and the corrosion density monotonically from the unmitigated case (benchmark on
  the 500 m steady-state demo, where the whole reduction is only about 0.5 % for the reason in
  the next point);
- for a short exposure (gamma L well below 1) the pipe is a voltage source `E L` with the small
  internal impedance `Z L`, so a decoupler helps only when `R` is small against `Z L / 2`.

## Running

```
uv run emitool validate examples/row_mitigation_demo.toml
uv run emitool run examples/row_mitigation_demo.toml --out runs --report
uv run emitool sweep examples/row_mitigation_demo.toml mitigation.zn_ribbon.end_m 1000,2000,3000
uv run emitool sweep examples/row_mitigation_demo.toml mitigation.ssd_east.resistance_ohm 0.5,2,10
```

Tests: `tests/unit/test_mitigation.py` (closed form of the distributed ribbon with
`gamma' = sqrt(Z (Y + g))` to 1e-9, hand ABCD cascade for a half-length ribbon to 1e-10, decoupler
against a termination ground to 1e-12 and KCL at mid-length, the coupled pi stamp against the scalar
stamps and an independent scalar assembly to 1e-10, KCL at every bond, open ribbon ends, the
distributed limit of closely bonded ribbons within 1 %, engine-level open-bond and bonded cases,
the clearance and positive-conductance checks of coupled ribbons, schema and loader messages);
`tests/benchmark/test_mitigation_benchmarks.py` (Sunde hand number, common-mode closed form of two
identical coupled lines to 1e-9, the example end to end with the dataset and report, the symmetric
ribbon growth on the steady-state demo monotone from zero, the one-ended ribbon sweep on the
mitigation demo, the fault, `shield_model = "fault_ladder"` and combined modes with mitigation).
