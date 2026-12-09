# AC corrosion assessment (Phase 8)

Module `emitool.engine.criteria.accorrosion`; case block `[criteria] ac_corrosion = {...}`;
evaluated by `emitool run` for steady-state `inductive_lef` cases.

## Method

The current density at a coating holiday follows from the spread resistance of a disc electrode.
A holiday of area `A` has the equivalent circular diameter `d = sqrt(4 A / pi)`; a disc of radius
`a = d / 2` on a half-space of resistivity `rho` has `R = rho / (4 a) = rho / (2 d)`. With the pipe
at `V_ac` to remote earth, `I = V_ac / R` flows through the holiday and the density over its area is

    i_ac = 8 V_ac / (pi rho d)

the expression of AMPP SP21424 (formerly NACE SP21424), ISO 18086 and EN 15280. The tool evaluates
it along the pipe from the steady-state potential profile `|V(x)|` of the LEF engine and the soil
resistivity at pipe depth.

## Case data (nothing is defaulted)

```toml
[criteria]
steady_state_touch_v = 15.0
ac_corrosion = { holiday_area_m2 = 1.0e-4, current_density_limit_a_per_m2 = 30.0, voltage_limit_v = 15.0 }
# optional: rho_ohm_m = 50.0   soil resistivity at pipe depth; otherwise the case soil model's top layer
```

- `holiday_area_m2`: the standards discuss a 1 cm2 holiday; the project confirms the value.
- `current_density_limit_a_per_m2`, `voltage_limit_v`: the thresholds the project applies (the
  standards discuss 30 A/m2 and 100 A/m2 together with the pipe-to-earth voltage and the cathodic
  protection current density). Omit either to skip that row.
- `rho_ohm_m`: local resistivity at pipe depth; the summary records which source was used.

## Output

- Summary `ac_corrosion`: holiday area and diameter, resistivity and its source, peak density and
  its chainage, the density profile; criteria rows `ac_corrosion_current_density_a_per_m2` and
  `ac_corrosion_pipe_voltage_v` with PASS/FAIL and margin.
- Dataset variable `j_ac_a_per_m2` along the chainage; the HTML report adds a density profile with
  the limit line; `sweep` reports `j_ac_max_a_per_m2` as a headline metric (coating resistance,
  load current or mitigation sweeps).

## Limits of the assessment

- The DC (cathodic protection) current density, the time variation of the load and the soil
  chemistry (spread resistance change at the holiday) are outside this calculation; the standards
  treat them as additional inputs to the risk judgement.
- The pipe potential comes from the inductive model; conductive contributions near grounds are not
  included in steady state.

Example: `examples/row_steady_state_demo.toml`. Tests: `tests/unit/test_accorrosion.py` (derivation
from the disc resistance, scaling, criteria rows, end-to-end run, sweep metric, report).
