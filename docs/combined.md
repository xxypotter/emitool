# Combined fault case: inductive plus conductive (Phase 4, coupled solve Phase 9b item C)

Modules `emitool.engine.combined` (superposition, shared case checks, appurtenance rows) and
`emitool.engine.coupled` (the coupled conductive solve); case mode `analysis.mode =
"fault_combined"` with `analysis.coupling = "coupled" | "superposition"`. The inductive part is the
LEF engine of docs/lef.md with the mitigation elements of docs/mitigation.md; the conductive part
is the method of moments of docs/grounding.md with its Green's functions (uniform, two-layer image
series, N-layer kernel with compiled paths); the footing current comes from the fault current
distribution ladder of docs/fault_ladder.md when `energization.shield_model = "fault_ladder"`.

Public sources: the LEF and MoM sources of the modules named above; Dawalibi and Southey, "Analysis
of electrical interference from power lines to gas pipelines", IEEE Trans. Power Delivery 4 (1989)
and 5 (1990) for the conductive and inductive parts acting together on a coated pipe; Sunde 1949
chapter 3 for the leaky coated conductor in an external earth potential (the shunt current density
`G (V - phi)`); Paul, Analysis of Multiconductor Transmission Lines, for the exact pi equivalent.

## The two models

Both models take the same case: one coated pipe, the energized overhead conductors with the fault
current (given, from the ladder with `shield_model = "fault_ladder"`, or from a source model),
the faulted footing as a `ground_electrode` conductor, optional `[[mitigation]]` elements and
`[[appurtenances]]`.

Superposition (`coupling = "superposition"`, the Phase 4 model): the inductive LEF solve gives the
pipe potential `V_pipe(x)` to remote earth; an equipotential LF MoM solve of the footing alone,
injected with the earth current, gives the earth potential `phi(x)` at the pipe depth and at grade
along the route; coating stress is `|V_pipe - phi(depth)|` and touch `|V_pipe - phi(grade)|`, both
phasors in the frame of the fault current. The pipe does not collect current conductively and does
not perturb the footing's field. The earth current is the footing current of the ladder when
`shield_model = "fault_ladder"` (it then replaces `split_factor x total_fault_a`), the case
injections, or the total fault current times the split factor.

Coupled (`coupling = "coupled"`, the documented default: it is the complete model and the
superposition is its insulated-pipe limit): the pipe, the footing, the distributed ribbons, the
rod electrodes of decouplers and appurtenances all leak into one earth potential field and are
solved in one linear system together with the pipe's transmission-line network. The superposition
is solved first in the same run and reported beside the coupled values (`summary["superposition"]`,
`*_superposed*` profiles, the report's headline table and figure), so every coupled result shows
what the coupling changed.

## The coupled system (`coupled.coupled_fault`)

Unknowns: the pipe node potentials `V` (metal, to remote earth) of the nodal network, the footing
potential, the potential of every rod electrode behind a non-zero series resistance, the series
branch current `I_t` of every pipe piece, and the leakage current `I_j` of every leaking segment
(footing segments, pipe pieces, ribbon segments, rod segments). The earth potential averaged over
segment `i` is `phi_i = sum_j P_ij I_j` with `P` the Galerkin potential-coefficient matrix of all
segments through the case soil's Green's function (`coupled.galerkin_potential_matrix`, built on
the fill of `mom.potential_matrix`: finite-line closed forms image by image, or the N-layer kernel
through `greens.LayeredSoil` with its compiled path, with the exact direct self term). The pipe
pieces enter `P` as thin wires of the coating's outer radius (pipe radius plus coating thickness),
cut at every element chainage, ground, joint, layer interface crossing and by
`analysis.pipe_segment_m`.

`P` is used raw. The exact Galerkin matrix is symmetric (Green's reciprocity) and the fill keeps
that to 1e-6 entrywise (relative to each entry, not to `max |P|`), by two means. The kernel: within
one body (the footing group, the pipe, one ribbon, one rod) the thin-wire regularisation with the
segment radius stands, as in the grounding module; between two bodies the potential is taken axis
to axis, because the mean of the potential of an outside source over a conductor's circumference
equals its value on the axis and the outside potential of a uniformly leaking cylinder equals that
of its axis line (mean value property of harmonic functions), which is a symmetric kernel, whereas
the plain fill's regularisation with the source radius is 3 % asymmetric between the 0.43 m pipe
and a ribbon 1 m from its axis and 9e-4 between the pipe and the footing 10 m away. The testing
rule: the observation segment is cut into sub-intervals of at most `GALERKIN_REFINE = 0.5` times
the distance to the nearest singularity of the integrand (the closest approach of the source axis,
`coupled.segment_distance`, with the regularising radius within a body, floored at the larger
radius across bodies) and Gauss-Legendre is applied per sub-interval, so a 5 m pipe piece facing a
0.5 m rod segment 1.5 m away is tested with 7 sub-intervals and a 10 m piece with 14, where one
rule per piece is 2.8e-4 asymmetric with the axis kernel (1.4e-2 with the plain fill's kernel);
with 4 Gauss points per sub-interval the nearest singularity sits at least four half-lengths from
every sub-interval, which bounds the rule's error near 1e-7 (measured: 1.9e-8 pipe to footing,
7.4e-9 pipe to rod, 3.6e-9 ribbon to rod on the example; below 1e-8 through the three-layer
kernel). Pairs of equal parallel segments (adjacent pipe pieces, a ribbon segment beside its pipe
piece) are symmetric by construction of the plain rule (the same one-dimensional convolution in
both directions) and keep it. The footing's own block keeps the plain fill exactly, so the
footing-alone solve of the superposition and the coupled solve share it and an insulated pipe
returns the footing GPR to 1e-9 whatever the footing's segmentation; that block is symmetric to
4.6e-7 when each side's segments are equal and to 8e-4 when they are not (5 m against 4.2 m
sides), the grounding module's own quadrature (docs/grounding.md), recorded here as a limit. The
largest entrywise asymmetry of the whole matrix is written to the notes
(`potential matrix raw, entrywise asymmetry ...`). The matrix is not symmetrised: the raw matrix
is within 1e-6 and the footing block is the grounding module's.

Pipe pieces: with the coating admittance `Y = G + j omega C` per metre (`pul.coating_admittance`
at the case frequency), the conductance `G` leaks to the local earth potential while the
capacitance stays referenced to remote earth, as in the inductive solve, so the shunt current
density is `Y V - G phi_k = Y (V - c phi_k)` with `c = G / Y`. A piece carrying a continuously
bonded ribbon also sheds the ribbon's leakage uniformly along its length. With the shifted
potential `V' = V - c phi_k + r_k`, `r_k = sum_(ribbon j) I_j / (Y L)`, the telegrapher's
equations keep their standard form, so the exact pi equivalent of the piece applies to `V'`:

    S     = tanh(gamma l / 2) / Z0            end shunt admittance
    Z_ser = Z0 sinh(gamma l)                  series branch impedance
    E_th  = E sinh(gamma l) / gamma           Thevenin EMF of the series branch (E l for a short piece)

    KCL at the start node:   S V1' + I_t + (other branches) = 0
    KCL at the end node:     S V2' - I_t + (other branches) = 0
    series branch:           V1 - V2 - Z_ser I_t = -E_th
    piece leakage:           I_leak,k = (G/Y) S (V1' + V2') - G L (1 - c) phi_k - G L r_k
    piece mean potential:    V_mean,k = S (V1' + V2') / (Y L) + c phi_k - r_k

In the short-piece limit these reduce to `I_leak,k = G L (V_mean - phi_k)` and the half-and-half
split of the ribbon current onto the two nodes. The hybrid stamp (node potentials plus the series
branch current, instead of the nodal `y11`, `y12` stamp of `network.solve_pipeline`) is what keeps
the current balance at roundoff: a nodal stamp forms the series current as the difference of two
terms of size `V / (Z l)`, which for a bare pipe at a low frequency (`gamma l = 0.025` in the
acceptance test) costs 1e-7 A per node and 1e-5 on the pipe potential. What remains is the shunt
current `G L (V - phi)` formed from two large products when `G L` is huge (the bare-pipe test:
about 1e-16 G L V per node); at power frequency with a real coating both effects sit far below
1e-12.

Bare elements are equipotential with their metal: footing segments `phi_j = V_footing` with
`sum_j I_j = I_earth`; a distributed ribbon's segments `phi_j = V_mean,k` of the pipe piece they
run beside (continuous bonding, series impedance neglected as in the inductive model, which is why
the Sunde conductance is not used in the coupled solve, the MoM resistance of the wire replaces
it); a rod electrode `phi_j = V_e` with its node tied to the pipe node through the device or lead
resistance (nodes merged when that resistance is 0). Decouplers and appurtenances without
electrode geometry stay shunts to remote earth of their resistance. Rows are equilibrated by their
largest entry and the dense complex system is solved directly (`numpy.linalg.solve`); a few
thousand unknowns stay within seconds.

Inductive drive: the LEF sections of the superposition's solve (one EMF per ROW section from the
per-section currents, fault distribution included) feed the pieces, so the inductive part of the
coupled solve is exactly the superposition's and an insulated pipe returns it to 1e-9.

## Elements and their conductive roles

| element | inductive part | coupled solve |
|---|---|---|
| pipe coating | `Y = G + j omega C` to remote earth | `G` to the local earth potential, `C` to remote earth; one leaking piece per TL piece |
| footing (`ground_electrode`) | none (field source) | equipotential segments carrying the injected earth current |
| ribbon, `model = "distributed"` | conductance per metre added to `Y` (given, resistance, or Sunde) | bare wire segments at `offset_m`, `depth_m`, `radius_m`, equipotential with the pipe piece beside them; position required |
| ribbon, `model = "coupled"` | second line with the exact two-conductor pi | not supported in the coupled solve (clear error: use `model = "distributed"` or `coupling = "superposition"`) |
| decoupler, `resistance_ohm` only | shunt `1 / R` to remote earth | the same shunt |
| decoupler with `rod` | shunt `1 / (R_device + R_rod)`, `R_rod` the lone rod's LF MoM resistance | rod segments in the field behind `R_device` |
| appurtenance, ungrounded | nothing | nothing; touch `|V_pipe(x) - phi(grade at x)|` |
| appurtenance, `resistance_ohm` only | shunt `1 / R` to remote earth | the same shunt; `I_app = V_app / R` |
| appurtenance with `rod` | shunt `1 / (R + R_rod)` | rod segments in the field behind the lead resistance `R`; `V_electrode = V_app - R I_app` |

Appurtenance touch (`AppurtenanceResult`): `touch_v = |V_app - phi(grade at x)|` with `V_app` the
pipe node potential at the chainage (the touchable metal is bonded to the pipe), `phi(grade)` the
coupled earth potential at grade above the pipe there, and `touch_superposed_v` the same quantity
from the superposition, evaluated at the chainage as well: the superposed pipe potential and the
footing's grade potential are interpolated linearly between the profile points (real and
imaginary parts), so both columns of the appurtenance table refer to the same place (an
appurtenance at 102 m with 5 m profile points is not read at 100 m). With `R` to infinity
(ungrounded) this is the touch convention of the Phase 4 case; with `R = 0` and a large electrode
the appurtenance is pulled towards the local earth potential (85 % of the way for a 20 m bare wire
0.3 m under grade in the unit test; the rest is the Thevenin ratio of the pipe and electrode
impedances and the electrode's own averaging of the field, so the limit `V_app -> phi` is
approached, not met).

Rods (`RodGeometry`): vertical, top `depth_m` below grade, `length_m` down, `radius_m`, `offset_m`
horizontal from the pipe centre line positive to the left of the pipe direction (the sign
convention of the ROW sections' `lateral_offset_m`), built on the pipe polyline at the element's
chainage (`mitigation.rod_polyline`). The lone rod's LF MoM resistance in the case soil
(`mitigation.electrode_resistance_ohm`, segments of at most `min(max_segment_m, 0.5)` m) is what the
inductive part uses; it lands within 3 % of Dwight's closed form.

## Traceability

Every engineering value comes from the case: footing geometry and the earth current, coating
resistance, thickness and permittivity, ribbon position and radius, rod geometry and offsets,
device and lead resistances, appurtenance chainages, clearing time and body mass. Nothing is
defaulted except:

- `analysis.coupling = "coupled"`: the modelling choice with the physically complete default,
  stated here; `"superposition"` selects the Phase 4 model;
- `analysis.pipe_segment_m = 5.0`: a numerical control (the pipe leaks uniformly per piece). On
  the example, 5 m against 2.5 m moves the coating stress maximum by 3.2e-4, the touch maximum by
  3.2e-4, the ribbon's gross current by 7.7e-4 and its net current by 5.5e-3, the ungrounded test
  station's touch by 4.3e-4 and the rod test station's touch by 1.0 % (the rod stands 1.5 m from
  the pipe pieces it sees); 2.5 m against 1.25 m moves the same six quantities by 1.3e-4, 1.3e-4,
  3.4e-4, 6.7e-4, 1.7e-4 and 1.0e-3 (benchmark test);
- rod segments of at most `min(max_segment_m, 0.5)` m: a numerical control tied to the case's
  `max_segment_m`.

Conductance sources of a distributed ribbon stay as in docs/mitigation.md; a stated position
(`radius_m`, `depth_m`, `offset_m`, all three together or none of them: the schema refuses a
half-stated position instead of dropping it) may accompany a given conductance and is required by
the coupled solve. The ribbon centre must lie outside the pipe steel (centre distance above pipe
radius plus ribbon radius over the pipe depths in its range), checked by the schema and the loader
like the coupled ribbon's.

## Case file

```toml
[analysis]
mode = "fault_combined"
coupling = "coupled"            # or "superposition"
max_segment_m = 0.5             # footing (and rod) segments
pipe_segment_m = 5.0            # pipe pieces of the coupled solve (numerical control)

[[mitigation]]                  # distributed ribbon with its position (docs/mitigation.md for the rest)
name = "zn_ribbon"
kind = "ribbon"
model = "distributed"
start_m = 150.0
end_m = 350.0
radius_m = 0.008
depth_m = 1.2
offset_m = 1.0                  # positive to the left of the pipe direction

[[mitigation]]                  # decoupler on a rod: resistance_ohm is the device resistance (may be 0)
name = "ssd_end"
kind = "decoupler"
chainage_m = 500.0
resistance_ohm = 0.05
rod = { length_m = 3.0, radius_m = 0.008, depth_m = 0.5, offset_m = 2.0 }

[[appurtenances]]               # test station on a rod, bonded directly
name = "ts_250"
chainage_m = 250.0
resistance_ohm = 0.0            # lead and device resistance to the rod, required with a rod (0 = direct bond)
rod = { length_m = 3.0, radius_m = 0.008, depth_m = 0.3, offset_m = -1.5 }

[[appurtenances]]               # lumped ground to remote earth
name = "ts_100"
chainage_m = 100.0
resistance_ohm = 5.0

[[appurtenances]]               # ungrounded: touch = |V_pipe(x) - phi(grade)|
name = "ts_400"
chainage_m = 400.0
```

Validation: `coupling` and `[[appurtenances]]` apply to `fault_combined` only; appurtenance names
unique and chainages inside the pipe; a lumped ground needs `resistance_ohm > 0` (omit it for an
ungrounded appurtenance), a rod needs all four numbers, a non-zero offset and `resistance_ohm`
stated beside it (the lead and device resistance, 0 = direct bond; an omitted value is refused,
not read as 0); a decoupler needs `resistance_ohm` (> 0) or a rod (then `resistance_ohm >= 0` is
the device resistance); a distributed ribbon's position beside a given conductance is `offset_m`,
`radius_m` and `depth_m` together or none of them (a half-stated position is refused with a
message naming the missing fields). Layered soils (two-layer and N-layer) are accepted for
`fault_combined`; a layered soil needs `analysis.line_rho_ohm_m` for the inductive kernels, as in
docs/lef.md.

## Outputs

`result.json` (both models): `coupling`, `inductive` (the LEF summary with its mitigation rows),
`grounding` (the footing-alone MoM solve), `earth_current_a`, `coating_stress_max_v` and its
chainage, `touch_max_v`, `touch_appurtenance_max_v`, `earth_potential_max_v`, `appurtenances`
(per entry: `ground` none | lumped | electrode, `resistance_ohm`, `electrode_resistance_ohm`,
`v_app_v`, `i_app_a`, `v_electrode_v`, `phi_grade_v`, `touch_v`, `touch_superposed_v`), the
profile (`v_pipe_mag`, `v_pipe_inductive_mag`, `earth_potential_mag`, `coating_stress_v`,
`touch_v`) and the criteria.

Coupled runs add: `superposition` (the superposed maxima beside the coupled ones), `pipe_v_max_v`,
`gpr_v` and `footing_resistance_ohm` with the pipe system in the field (the footing-alone values
stay under `grounding`), `pipe_leakage` (per piece start, end, magnitude, angle and density; net,
gross and capacitive totals; density maximum), `ribbons` (per distributed ribbon the net phasor
current metal to soil, negative real part where it collects current from the footing's field, the
gross current, the segment count and the resistance the inductive part used), `decouplers`
(currents, electrode potentials), `current_balance` (injected, leakage total, pipe and footing
totals, remote-earth total split into capacitive and shunt parts, residual), `n_unknowns`,
`n_segments` per kind, `pipe_segment_m`, `timing` (potential matrix, assembly, solve, total) and
`kernel_backend`; the profile adds `earth_potential_superposed_mag`, `coating_stress_superposed_v`
and `touch_superposed_v`.

`result.nc`: the LEF variables on `chainage` plus `earth_potential_mag`, `surface_potential_mag`,
`coating_stress_v`, `touch_v`; coupled runs hold the coupled pipe profile in `v_*` and `i_*` with
`v_mag_inductive` beside, the `*_superposed*` profiles, every leaking element on `segment`
(`segment_kind`: footing, pipe, ribbon:<name>, decoupler:<name>, rod:<name>, with `leakage_a`,
`leakage_angle_deg` and `leakage_density_a_per_m`) and the pipe leakage on `pipe_piece`; attributes
`coupling`, `appurtenances_json`, `ribbons_json`, `decouplers_json`, `pipe_segment_m`,
`n_unknowns`, `solve_time_s`.

Criteria: `fault_coating_stress_v` and `fault_structural_v` on the chosen model's coating stress
maximum, `fault_touch_v_ieee80` on the touch maximum along the pipe and, with appurtenances,
`fault_touch_appurtenance_v_ieee80` on the worst appurtenance touch, all against the IEEE 80 limit
from the clearing time and body mass (surface layer when given); the note names the model.

CLI text: the `combined fault (coupled)` headline, the coupled and superposed lines, the pipe
leakage and solve line, one line per ribbon and per appurtenance. HTML report: the headline table
with the coupled and superposed rows, "Pipe leakage and solve", "Ribbon conductive currents",
"Decoupler currents", "Appurtenances" (coupled and superposed touch), the inductive mitigation
table, the figure "Combined fault profile" (its pipe line labelled by the run's coupling: a
coupled run shows `|V| pipe (coupled)` with the inductive profile as a second line, a
superposition run `|V| pipe (inductive)`), and the figure "Coupled against superposed coating
stress" (coating stress and touch of both models, the appurtenance touch values as markers, the
ribbon range shaded, the pipe leakage density per piece below). `sweep` reports
`coating_stress_max_v`, `touch_max_v`, `coating_stress_superposed_max_v`,
`touch_appurtenance_max_v`, `electrode_gpr_v` and `inductive_v_max_v` for this mode.

## Acceptance (tests/unit/test_coupled.py, tests/benchmark/test_coupled_benchmarks.py)

- insulated pipe (coating 1e30 ohm m2): the coupled solve returns the superposition to 1e-9 on
  the pipe potential, both earth potentials, coating stress, touch and the footing GPR;
- no footing current and no EMF: every profile, leakage and element current exactly zero;
- bare 40 m pipe (coating 1e-5 ohm m2) beside the footing at 1e-5 Hz, alone and with a bonded
  bare ribbon: the footing GPR, the pipe potential along the pipe and every leakage current equal
  an independent two-electrode (three with the ribbon) equipotential MoM solve to 1e-6; the floating
  body carries zero net current to 1e-9;
- reciprocity: the engine's matrix is the raw fill (no symmetrisation) and symmetric entrywise
  to 1e-6 on a case with 10 m pipe pieces, 0.5 m footing and rod segments, a ribbon and unequal
  touching pieces (3 and 7 m at the rod test station), every pair outside the footing block to
  1e-7, while the plain `mom.potential_matrix` fill of the same segments is more than 1e-2
  asymmetric; the footing block equals the grounding module's; the potential the footing induces
  on a pipe piece equals the potential the piece induces at the footing when it leaks the
  footing's distribution (1e-6), likewise between the rod and the ribbon; `segment_distance`
  against hand values;
- KCL: injected current equals the sum of all leakage currents plus the pipe system's currents
  to remote earth (coating capacitance, terminations, lumped grounds) to 1e-12 relative, with and
  without ribbons, rod decouplers and appurtenances; without capacitance and grounds the leakage
  alone balances;
- ribbon beside the footing: collects current from the footing's field (footing-driven part of
  its leakage negative on the segments nearest the footing), lowers the coupled coating stress
  below the superposed value over its range and under the footing by more than half; a ribbon 1 km
  to the side collects less than 1e-3 of that and its footing-driven current is the pipe's coating
  pick-up handed back to the soil (KCL with the displacement current to 1e-9). A bonded ribbon
  keeps grounding the pipe wherever it lies, so what vanishes with distance is the conductive
  exchange with the footing's field, not the ribbon's effect on the pipe potential;
- ribbon without footing current over a 2 km exposure: against the distributed model with the
  same (MoM) element resistance the coupled |V|max lies below it within 10 % (5.7 % measured: the
  antisymmetric profile cancels the far mutual terms of the equipotential resistance), the Sunde
  conductance of the geometry within 10 % of the MoM value;
- appurtenances: an ungrounded appurtenance's touch is `|V_pipe(x) - phi(grade)|` (the
  superposition's touch convention) to 1e-9; a directly bonded 20 m bare wire moves the
  appurtenance 85 % of the way to the earth potential and cuts its touch to below 15 %;
  touch falls monotonically with the lead resistance (1e6, 100, 1, 0 ohm) and
  `V_electrode = V_app - R I_app`, the rod's leakage being `I_app`, to 1e-9; a lumped ground gives
  `I_app = V_app / R`; the resolved rod resistance is within 3 % of Dwight; the superposed value
  of an appurtenance at 102 m (between 5 m profile points) is the interpolated one, not the
  nearest point's;
- schema and loader: coupling switch (mode restriction, literal), appurtenances (lumped,
  rod with its resistance stated, ungrounded, duplicates, chainage range), rod decouplers, ribbon
  position rules (half-stated positions refused), the coupled-model ribbon refused in the coupled
  solve with a clear message;
- benchmarks: the example end to end through the CLI (JSON, NetCDF variables, report sections
  and figure, text summary), the profile figure's pipe lines labelled by coupling and carrying
  the coupled and inductive profiles, `coupling = "superposition"` reproducing the Phase 4 result
  on the combined demo to 1e-9, the short floating pipe identity `V = (G / Y) mean(phi)` (1.2e-5 on
  the mean, measured 2026-12-08) and the 13.9 % reduction of the coating stress on the combined
  demo, the three-layer soil through the layered kernel with KCL to 1e-10, the piece-length
  convergence table above, the solve time.

## Design notes from the examples

`examples/fault_combined_demo.toml` (no ribbon, no appurtenance): the superposition gives a
coating stress maximum of 7653 V at the footing (the earth potential at the pipe depth, where the
antisymmetric inductive pipe potential of 410 V at the ends crosses zero). The coupled solve shows
the 500 m well-coated pipe acting as a short floating electrode: it collects about 9 A through its
coating where the footing's field is high and sheds it along its length, which puts its metal at
`(G / Y) mean(phi) = 1231 V` and lowers the coating stress at the footing to 6587 V (13.9 % below
the superposition) while the footing GPR moves by 1.3e-4 (51 433 to 51 426 V). The superposition
is conservative at the footing and optimistic away from it: in the coupled solve the pipe ends sit
0.8 and 1.2 kV above the local earth, against 0.5 and 0.6 kV superposed. The 9 A and the end
values were measured 2026-12-08.

`examples/fault_coupled_demo.toml` (the same case with a 200 m zinc ribbon around the footing,
1 m towards it, a rod test station at 250 m bonded directly and an ungrounded test station at
400 m): the ribbon collects the footing's field (gross 1863 A over its 40 segments, net 55 A) and
bonds it to the pipe, so the pipe metal rises to 2.6 to 2.8 kV along its whole length; the coating
stress at the footing falls from 7653 V (superposed) to 1949 V and the maximum moves to the pipe
ends (2393 V, where the earth potential is small); the rod test station's touch falls from 7712 V
to 1898 V, but the ungrounded station 150 m away rises from 730 V to 1952 V because the pipe
carries the collected potential there. A bare conductor bonded to the pipe near a faulted footing
is a conductive path from the fault into the pipe system, which is why the ribbon's conductive
current and the appurtenance touch values are reported beside the coating stress; the standard
remedy (a gradient control conductor along the whole exposure, or grounding the pipe system away
from the footing) can be checked with the same case. The coupled solve has 388 unknowns (102 node
potentials, 100 series currents, 186 leakage currents: 40 footing, 100 pipe, 40 ribbon, 6 rod) and
takes about 0.05 s in all (0.008 s in the dense complex solve; measured 2026-12-08 on a 16-thread
machine with one BLAS thread); the potential matrix takes 10 to 15 ms through the compiled
kernels (the composite testing rule included) and about 1 s through the three-layer kernel.

## Limits

- The coupled-model ribbon (second line with its own series impedance) is not part of the coupled
  conductive solve; the distributed model (continuous bonding, series impedance neglected) is.
- Rods are straight vertical conductors beside the pipe; other electrode shapes of a decoupler or
  appurtenance are not read from the case (the engine dataclasses take any `Polyline`).
- The earth field is the LF MoM (real potential coefficients); the pipe network is at the case
  frequency. Soil permittivity and the frequency dependence of the earth field are not modelled,
  as in docs/grounding.md's LF solve.
- Every leaking segment must lie within one soil layer (pipe pieces are cut at interface
  crossings; `mom.segment_electrodes` cuts the electrodes); electrodes may not straddle the
  surface.
- The axis-to-axis kernel between bodies assumes each body lies outside the other's radius: the
  schema and loader check this for ribbons against the pipe steel; a rod's offset is only
  required to be non-zero, so a rod set inside the pipe radius is not refused (it is not a
  physical case).
- The footing's own block of `P` is the grounding module's plain fill (shared with the
  footing-alone solve): symmetric to 5e-7 when each electrode side carries equal segments, to
  about 1e-3 when sides of different segment lengths meet at a corner; the rest of the matrix is
  within 1e-7 either way.

## Running

```
uv run emitool validate examples/fault_coupled_demo.toml
uv run emitool run examples/fault_coupled_demo.toml --out runs --report
uv run emitool run examples/fault_combined_demo.toml --out runs          # coupled by default
uv run emitool sweep examples/fault_coupled_demo.toml mitigation.zn_ribbon.end_m 350,450,500
uv run emitool sweep examples/fault_coupled_demo.toml appurtenances.ts_250.resistance_ohm 0,1,10
```
