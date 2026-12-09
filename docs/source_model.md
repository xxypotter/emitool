# Source model: voltage-and-impedance energization (Phase 5 follow-on, item S)

`emitool.engine.lines.source` lets the phase currents of the energized circuit follow from a
circuit solve instead of being entered. The case gives the terminal sources (voltage behind an
impedance), the load or the second source at the far end, the terminal-to-terminal line length,
and for a fault the position and the fault impedance. The solver returns the phase currents, the
shield currents implied by the Kron reduction, the terminal voltages and currents, the charging
currents, and for a fault the two contributions I_1 and I_2, their total and the fault-node
voltages. The LEF engine then runs exactly as with given currents; the fault current distribution
ladder (`[fault_ladder]`) receives I_1 and I_2 from the solve.

## Method

The circuit runs between terminal 1 and terminal 2 over `line_length_m`. Its series impedance is
the phase-domain matrix of the cross-section from `pul.line_constants` with the shield and
neutral wires Kron-reduced (continuously grounded shields, `z_phase_ohm_per_m`), per metre times
the length. The earth return is inside the self terms, so sources and loads are grounded wye: the
loop closes through the earth-return terms of the matrix. The cross-section is read from the case
conductors: lateral positions and heights from the first vertex of each polyline relative to the
first phase conductor's direction (the line is uniform along its length).

Terminal sources are balanced positive-sequence sets. `voltage_kv_ll` is the line-to-line
voltage; the phase EMF is V_ll / sqrt(3) at `angle_deg`, `angle_deg - 120` and `angle_deg + 120`
in the case order of the phase conductors (first phase conductor = a). With sources at both
terminals the angle difference is the project quantity that sets the pre-fault power transfer, so
both angles are required; a lone source may omit `angle_deg` and is then the 0 degree phase
reference, recorded in the notes ("terminal 1 angle_deg not given ..."). The source impedance is
either one per-phase value `z_source_ohm` (diagonal matrix) or the sequence pair `z1_ohm`, `z0_ohm`,
turned into the phase domain by the symmetrical-component transformation

    Z_abc = A diag(Z0, Z1, Z2) A^-1,  A = [[1, 1, 1], [1, a^2, a], [1, a, a^2]],  a = exp(j 120 deg)

with Z2 = Z1 (static equipment), which gives (Z0 + 2 Z1) / 3 on the diagonal and (Z0 - Z1) / 3
off it (Grainger and Stevenson, Power System Analysis, section 11.6; Fortescue). A one-conductor
line (single-phase test circuits) uses the (Z0 + 2 Z1) / 3 self term. A terminal may instead be a
passive grounded-wye load `load_impedance_ohm` per phase, or `open`. At least one terminal must be
a source.

### Charging current (nominal pi)

With `charging = true` (the documented default) the line's shunt admittance enters the solve as a
nominal pi per section: Y = j omega C per metre with C the Kron-reduced capacitance matrix of the
cross-section (`LineConstants.y_phase_s_per_m`, grounded shields at zero potential), half of the
section's total admittance Y x at each of its ends. In steady state the line is one section with
Y_2 = Y L / 2 at both terminals; in a fault the two sections meet at the fault node, which carries
the halves of both, Y x_f / 2 + Y (L - x_f) / 2. This is the medium-length line model of
Grainger and Stevenson (Power System Analysis, chapter 6): it reproduces the exact
distributed-parameter two-port to a fraction of a percent on lines up to about 80 km at power
frequency (the expansions differ by (gamma L)^2 / 12, 1.2e-4 at 30 km and 60 Hz, measured in
`tests/unit/test_source_full_solve.py`) and is the textbook model to about 240 km. Nothing is
refused beyond that: a line longer than 80 km x (60 Hz / f) gets the note "nominal pi validity:
..." in the summary and the long-line correction is not applied. The LEF engine's inductive part
is unchanged: it receives the series (conductor) currents; charging changes the terminal and
fault currents and is reported with them. `charging = false` solves the series loop only.

### Steady state

Series current I positive from terminal 1 to terminal 2, V_1 and V_2 the terminal node voltages,
Z_t the source or load impedance matrix, E the EMF vector (zero for a load):

    E_1 = Z_t1 (I + Y_2 V_1) + V_1        (open terminal 1: I + Y_2 V_1 = 0)
    E_2 = V_2 - Z_t2 (I - Y_2 V_2)        (open terminal 2: I - Y_2 V_2 = 0)
    V_1 - Z_line I = V_2

which with charging off reduces to (Z_t1 + Z_line + Z_t2) I = E_1 - E_2 with V_1 = E_1 - Z_t1 I
and V_2 = E_2 + Z_t2 I. With two sources this is the loop equation of the power transfer; with an
open terminal the series current is the charging current of the far half pi only (zero without
charging, recorded in the notes). Terminal currents through the terminal impedance:
I_t1 = I + Y_2 V_1, I_t2 = I - Y_2 V_2; charging currents I_c1 = Y_2 V_1, I_c2 = Y_2 V_2. At an
open terminal the terminal current is exactly zero by its equation (the solver sets it so rather
than keeping the roundoff of the dense solve) and the charging share there is undefined, reported
as null with a note; the half pi at that end is fed from the line.

Sign of the terminal currents: that of the adjacent section current. In steady state I_t1 is
positive from terminal 1 into the line and I_t2 positive from the line into terminal 2 (both in
the terminal 1 to terminal 2 direction, so a load terminal reads its load current); in a fault
both are positive from their terminal into the line towards the fault. Terminal 2 therefore turns
by 180 degrees between the steady-state and the fault table of the same circuit; the summary
states the convention per terminal in `terminal_current_sign` and the report prints it under the
table. The fault summary's `pre_fault_currents_a` keep the terminal 1 to terminal 2 sign.

### Single-phase-to-ground fault

Fault on phase k at chainage x_f from terminal 1 through Z_f: the line is two sections,
Z_a = z x_f and Z_b = z (L - x_f), Y_a2 = Y x_f / 2 and Y_b2 = Y (L - x_f) / 2. I_1 are the
section-1 currents (terminal 1 towards the fault), I_2 the section-2 currents (terminal 2 towards
the fault), V_f the fault-node voltages of all phases and I_f the current through Z_f.

`fault_solve = "full"` (the documented default) solves the coupled phase-domain system directly,
3 n + 1 unknowns [I_1, I_2, V_f, I_f], no iteration:

    E_1 = (Z_t1 + Z_a + Z_t1 Y_a2 Z_a) I_1 + (1 + Z_t1 Y_a2) V_f     KVL section 1 (open: (1 + Y_a2 Z_a) I_1 + Y_a2 V_f = 0)
    E_2 = (Z_t2 + Z_b + Z_t2 Y_b2 Z_b) I_2 + (1 + Z_t2 Y_b2) V_f     KVL section 2 (open: (1 + Y_b2 Z_b) I_2 + Y_b2 V_f = 0)
    I_1 + I_2 - (Y_a2 + Y_b2) V_f = e_k I_f                            KCL at the fault node, every phase
    V_f,k = Z_f I_f

A load terminal has E = 0 and Z_t = Z_load (V_f = (Z_b + Z_load) I_2 for a load at terminal 2);
without charging the KVL rows are E_1 - Z_t1 I_1 - Z_a I_1 = V_f and the KCL rows I_1 = -I_2 on
the unfaulted phases, I_1,k + I_2,k = I_f on the faulted one. The terminal node voltages are
V_1 = V_f + Z_a I_1 and V_2 = V_f + Z_b I_2, the terminal currents I_t1 = I_1 + Y_a2 V_1 and
I_t2 = I_2 + Y_b2 V_2, the charging current at the fault node (Y_a2 + Y_b2) V_f. All phase currents
and the fault-node voltages are re-solved with the fault: the unfaulted phases move away from
their pre-fault values through the mutual terms of Z and the shared fault voltage.

`fault_solve = "frozen_prefault"` is the series-only comparison model (it needs
`charging = false`): the unfaulted phases carry their pre-fault steady-state current and only the
faulted phase's two contributions and I_f are solved,

    (Z_t1 + Z_a)_kk I_1,k + Z_f I_f = E_1,k - [(Z_t1 + Z_a) I_1,pre]_k
    (Z_t2 + Z_b)_kk I_2,k + Z_f I_f = E_2,k - [(Z_t2 + Z_b) I_2,pre]_k
    I_1,k + I_2,k = I_f,   V_f,k = Z_f I_f

with the fault-node voltages of the unfaulted phases taken from the terminal-1 side (from
terminal 2 when terminal 1 is open; the model violates KVL on the other side, its approximation).
It is exact for a radial unloaded line, where both models give the classical
3 E / (Z0 + Z1 + Z2 + 3 Zf) of the sequence impedances of the Kron-reduced line, and a few percent
off with a pre-fault load: on the ROW example as a bolted mid-line fault with its 900 A load kept
the frozen model gives I_f 2.0 % below the full solve (5108 against 5210 A), moves the unfaulted
phases by 12 and 5 degrees and puts the pipe |V|max 5.7 % above the full solve
(`tests/benchmark/test_source_benchmarks.py`).

Both terminals feed the fault; the report shows I_1, I_2 and the total, the voltages at the
terminals and at the fault, the terminal and charging currents. With charging, I_1,k + I_2,k
(what arrives at the fault node by the faulted phase, handed to the engine and the ladder as
`i_fault_a`) differs from the current through Z_f (`i_fault_branch_a`, which sets V_f) by the
phasor of the faulted phase's lumped charging at the node, I_1,k + I_2,k = I_f + I_c,k: a fraction
of an amp against kiloamps, and depending on its phase the magnitude handed on sits above or below
|I_f| (on a 30 km line with the far end open and a 5 ohm fault at 12 km it is 1.1 A below). Both
magnitudes are stated in a note.

What the LEF engine receives: in steady state the solved series phase currents; in a fault the
total I_1 + I_2 on the faulted phase (both contributions, the exposure is assumed to face the whole
fault current, as with a given `total_fault_a`) and the section-1 currents on the other phases
(the pre-fault currents in the frozen model; with charging the section-2 currents differ by the
fault-node charging and are in the summary). The fault phasor keeps its solved angle
(`FaultSpec.angle_deg`), so the engine integrates exactly the set in
`summary["source"]["currents_a"]` and its computed shield current equals `shield_currents_a`; a
given `total_fault_a` without a source model is the 0 degree reference phasor. In the
`fault_combined` case the conductive injection uses the same phasor, so the inductive and
conductive parts stay in one frame. The shield currents follow from the engine's own `computed`
model or from the ladder. With `shield_model = "fault_ladder"` the ladder receives I_1 and I_2
and resolves the per-span phase and shield currents along the line, so the exposure sees I_1 or I_2
depending on which side of the fault it lies. The `fault_combined` case takes the total fault
current times the case `split_factor` as the conductive injection unless the ladder supplies the
footing current, exactly as with a given fault.

## Case file

```toml
[energization]
mode = "steady_state"            # or "fault"
shield_model = "computed"        # given currents are not allowed with a source model

[energization.source]
model = "voltage_impedance"
line_length_m = 30000.0          # terminal to terminal; omit to use the first phase polyline length (recorded)
charging = true                  # nominal pi per section from the line's capacitance matrix (default true; false = series loop only)
terminal_1 = { kind = "source", voltage_kv_ll = 138.0, angle_deg = 0.0, z1_ohm = { r = 0.8, x = 6.0 }, z0_ohm = { r = 1.5, x = 12.0 } }
terminal_2 = { kind = "load", load_impedance_ohm = { r = 60.0, x = 40.0 } }
# fault mode only:
# fault_solve = "full"           # default; "frozen_prefault" (series only) needs charging = false
# faulted_phase = "phase_a"      # defaults to energization.fault.faulted_phase
# fault_chainage_m = 15000.0     # from terminal 1; or fault_at = "terminal_1" | "terminal_2";
#                                # or omit when [fault_ladder] gives the fault tower (recorded)
# fault_impedance_ohm = { r = 0.0, x = 0.0 }   # required in fault mode; r = 0, x = 0 is a bolted fault
```

Fields of a terminal: `kind` (`source`, `load`, `open`); `voltage_kv_ll` and `angle_deg` (angle of
phase a of this source; required at both terminals when both are sources, optional for a lone
source, which is then the recorded 0 degree reference) for a source; `z_source_ohm = { r, x }` per
phase or `z1_ohm` and `z0_ohm` as a pair, never both; `load_impedance_ohm = { r, x }` per phase for
a load; nothing for `open`. Every impedance is `{ r = ..., x = ... }` in ohms.

Model switches of the block (non-engineering choices with physically complete defaults; both
examples state them): `charging` (strict boolean, default `true`, both modes) and `fault_solve`
(`"full"` default or `"frozen_prefault"`, fault mode only; stating it in steady state is an error,
and `frozen_prefault` with `charging = true` is an error with the message "set charging = false").
Both are accepted in `[energization.source]` only; placed in `[energization]` or
`[energization.fault]` they are rejected as unknown fields.

Rules (validated with messages): `energization.source` and `energization.currents` are mutually
exclusive; in fault mode `energization.fault.total_fault_a` must be absent (the solve gives it)
while `faulted_phase` and `split_factor` stay in `[energization.fault]` (the split factor is still
the IEEE 367 project value for `shield_model = "split_factor"` and the combined case);
`fault_impedance_ohm` is required in fault mode; the fault position comes from `fault_chainage_m`,
`fault_at` or the `[fault_ladder]` fault tower; `[fault_ladder]` may omit `i_from_terminal_1_a` and
`i_from_terminal_2_a` only when a source model exists, and must omit them then (one source of
truth); with a `[fault_ladder]` block an explicit `line_length_m` must equal the ladder length (node
0 is terminal 1, node n is terminal 2), an explicit `fault_chainage_m` must equal the fault tower
chainage, and `fault_at` must match fault tower 0 or n (messages name both values). Nothing
engineering is defaulted: a missing `line_length_m` falls back to the first phase polyline length
with the note "line length from the polyline ..." in the summary and the notes, and a lone source's
missing `angle_deg` to the 0 degree reference with its own note.

## Outputs

`summary["source"]` (also in the run's `result.json`, the HTML report's "Source model" table and
the "source model: ..." line of the text summaries, which names the model: "fault solve full,
charging on"): `model`, `mode`, `fault_solve` (fault mode), `charging`, `model_label`,
`line_length_m` and `line_length_source`, `phases`, `shields`, `terminal_1` and `terminal_2` (kind,
voltage, impedances, terminal voltages per phase, `terminal_current_a` through the terminal
impedance with its convention in `terminal_current_sign`, `charging_current_a` of the half pi at
that terminal and `charging_share`, the ratio |I_c| / |I_t| per phase, null at an open terminal),
`z_line_ohm`, `y_line_s`, `z_terminal_1_ohm`, `z_terminal_2_ohm`
(phase-domain matrices as strings), `currents_a` (the series currents handed to the LEF engine),
`shield_currents_a` (`shield_current_factors` times the phase currents, the `computed` model),
`fault` (faulted phase, chainage and its source, Z_f, `fault_solve`, `i_from_terminal_1_a`,
`i_from_terminal_2_a`, `i_fault_a`, `i_fault_branch_a`, `v_fault_v`, `v_fault_node_v`,
`charging_current_at_fault_a`, pre-fault and per-section currents) and `notes`. The provenance
record keeps the model, the switches, the terminals and the fault block.

Python: `Terminal`, `SourceModel` (with `fault_solve` and `charging`), `solve_source(model,
line_constants, frequency_hz)`, `solve_for_conductors(model, conductors, frequency_hz, rho_ohm_m,
method)`, `sequence_to_phase`, `SourceSolution.lef_currents_a`, `.shield_currents_a`,
`.i_terminal_1_a`, `.i_charging_1_a`, `.i_section_1_a`, `.v_fault_node_v`, `.i_fault_branch_a`,
`.energization(...)`, `.summary()`.

## Checks

`tests/unit/test_source_model.py` (series-loop closed forms, `charging=False`): one conductor with
a short at the far end against V / (Z_s + z L) to 1e-12, stated as a zero load and as a bolted
fault at terminal 2; balanced equilateral line with a balanced load against
V_phase / (Z_s1 + Z1 L + Z_load) with Z1 from `sequence_impedances_ohm_per_m` (an equilateral
untransposed geometry with the Carson-Clem earth return has an exactly balanced phase matrix);
two-source power transfer; shield currents equal the Kron factors times the phase currents;
far-terminal fault against the diagonal closed form; mid-line two-sided fault in both models (KCL,
each side's loop with a bolted fault, coupling through Z_f, reduction to the one-ended result:
exact in the frozen model, to the percent in the full one, exact again with the far terminal
open); pre-fault load currents on the unfaulted phases in the frozen model; the fault hand-off
rebuilds exactly the solved phasor set through `lef.energized_currents`; the Fortescue matrix;
schema rules, the required angles with two sources, the recorded line-length and lone-source-angle
fallbacks, and the line length and fault position checks against the `[fault_ladder]` block.

`tests/unit/test_source_full_solve.py` (item S): (a) radial unloaded line with a far-terminal fault
through 0, 3 and 0.5 + 1j ohm: the full solve equals 3 E / (Z0 + Z1 + Z2 + 3 Zf) of the
Kron-reduced equilateral line to 1e-9 and the frozen model there; (b) loaded 30 km line with a
bolted fault at 10 km: KVL, KCL and fault-branch residuals of the full solution below 1e-12
relative, the frozen model 1.9 % below on |I_f| and 12 and 6 degrees (5 and 16 %) off on the
unfaulted phases; (c) two-ended fault: I_1 + I_2 = I_f to 1e-12, the open far end reproduces the
one-ended closed form, the second source moves terminal 1's share by 2.1 % (bolted) and 17.5 %
(5 ohm, the shared fault voltage), swapping the terminals mirrors I_1 and I_2 to 1e-12;
(d) charging: an open 60 km line against the nominal-pi closed form Y_in = Y/2 + (Z + (Y/2)^-1)^-1
computed independently (terminal current, series current and voltages to 1e-12, share 0.5),
charging off equal to the series solve to 1e-12 with zero charging currents, the fault-node KCL
with both half pis, and the 30 km transposed line against the exact two-port tanh(gamma L) / Zc
(solver equal to the scalar pi to 1e-10, ratio |I_pi| / |I_exact| = 1 - 1.23e-4, inside 5e-4);
a 120 km line gets the validity note; (e) model and schema validation of `fault_solve` and
`charging` (strict boolean, source block only, fault mode only for `fault_solve`, the frozen model
needs `charging = false`).

`tests/benchmark/test_source_benchmarks.py`: the steady-state ROW example wired through the source
model gives a |V| profile identical (1e-12) to the same case energized with the solved currents
entered as given currents; the same example as a mid-line fault with the load kept hands the
engine exactly the solved set, its shield current equals the Kron-factor value, and the rigidly
rotated given-current case gives the same |V| profile; the fault example feeds the `[fault_ladder]`
solve, whose fault current equals the source model's total in the inductive and the standalone
ladder runs; the combined case takes the solved total times the split factor; the HTML report
carries the source table with the model name and the charging currents; the model comparison on
the examples (charging share 0.43 % at terminal 1 of the steady-state example, full and frozen
equal on the unloaded fault example with charging raising I_f by 0.010 %, the loaded ROW fault
with the frozen model 2.0 % below on I_f and 5.7 % above on |V|max).

## Limits

Balanced sources only (one magnitude and angle per terminal); no transformer models (winding
connections, tap, magnetising branch) beyond the Thevenin impedance; the charging current is the
nominal pi (lumped halves per section, valid to a fraction of a percent to about 80 km at power
frequency, noted beyond that, no distributed-parameter correction); one circuit per case (all
phase conductors form the circuit, in case order); the line is uniform along its length (one
cross-section); the frozen model is series only. With the plain `computed` or `split_factor`
shield models the exposure faces the whole fault current; use `shield_model = "fault_ladder"`
with a `[fault_ladder]` block when the per-span split along the line matters.
