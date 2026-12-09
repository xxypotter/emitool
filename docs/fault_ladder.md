# Fault current distribution (Phase 6)

`emitool.engine.lines.fault_ladder` solves the ladder network of a shield-wired line: shield
spans with their self impedance and the EMF induced by the faulted-phase current (mutual
impedance, sign convention E = -Z_m I as in the LEF engine), tower footing resistances, terminal
station grounds, and the fault current entering at the faulted tower from both terminals.

Outputs: node potentials (tower GPRs), shield current per span, earth current per node, current
into the faulted footing, the split factor (footing share of the fault current), the net inducing
current per span (phase plus shield), and the shield current at any chainage.

Published checks: the semi-infinite ladder input impedance Z = (Z_s + sqrt(Z_s^2 + 4 Z_s R)) / 2;
the mid-line fault without coupling I_footing = I_f (Z/2) / (R + Z/2); coupling lowers the
footing current and the GPR; current conservation; far from the fault the shield current equals
the continuously-grounded induced value -Z_m / Z_s I_p (the `computed` shield model).

## Case file

```toml
[energization]
mode = "fault"
shield_model = "fault_ladder"
[energization.fault]
faulted_phase = "phase_a"
total_fault_a = 10000.0
split_factor = 0.6          # not used when the ladder runs (kept for comparison runs)

[fault_ladder]
shields = ["shield_w"]
span_m = 300.0
n_spans = 100               # or span_lengths_m = [...]
tower_resistance_ohm = 20.0 # or tower_resistances_ohm = [...] (n_spans - 1 values)
terminal_resistances_ohm = [0.5, 0.5]
fault_tower = 50
i_from_terminal_1_a = 6000.0
i_from_terminal_2_a = 4000.0
origin_chainage_m = 0.0     # node 0 along the faulted-phase polyline
```

With `analysis.mode = "inductive_lef"` the pipe sections take the faulted-phase and shield
currents of the span they face (mapped through the nearest point on the phase polyline, with the
line direction relative to the pipe), and the LEF summary carries the ladder results. The
combined fault case (`fault_combined`, superposed or coupled) takes the current into the faulted
footing as its conductive injection; it is described in docs/combined.md. `analysis.mode =
"fault_distribution"` runs the ladder alone (tower GPRs, shield currents, split factor) without a
pipe.

Cross-section for the span impedances: the lateral offsets and heights of the phase and shield
conductors at the first ROW section (the line is assumed uniform along its length).
