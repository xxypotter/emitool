# Earth-return impedances and the inductive LEF engine (Phase 2)

Public sources: Carson 1926, Pollaczek 1926, Deri et al. 1981, Schelkunoff 1934,
Dabkowski & Taflove / EPRI EL-904 1978, IEEE Std 2746, IEEE Std 80, IEEE Std 367, NACE/AMPP SP0177.

## Kernels (`engine.impedance`)

| method | self / mutual | use |
|---|---|---|
| `carson_clem` | `R_e + j (omega mu0/2pi) ln(D_e / d)`, `D_e = 658.37 sqrt(rho/f)` | default for the 60 Hz LEF source (design 4.3.2) |
| `deri` | complex-depth plane `p = sqrt(rho/(j omega mu0))`, signed heights, vectorised matrices | default for conductor matrices; a few % of the exact integrals |
| `exact` | Carson's integral (overhead), Pollaczek's integral with K0 terms (buried), the mixed integral (overhead to buried), all by adaptive quadrature | reference; no series coefficient tables needed |

Internal impedance (`impedance.internal`): exact Bessel solid conductor, Schelkunoff tubular
conductor with exponentially scaled Bessel functions (outer-surface impedance for the pipe), the
thin-skin pipe formula of design 4.3.1, DC and high-frequency asymptotes.

## Pipeline engine (`engine.lines`)

1. `pul.pipe_pul`: `Z = Z_int + Z_self_earth`, `Y = G + j omega C` from the coating, `gamma`, `Z0`,
   leakage length.
2. `lef.section_row`: the pipe is sampled along its chainage; the horizontal offset and height of
   every energized conductor come from the nearest point of its polyline; sections close when any
   offset drifts more than `max_separation_change_m` and at forced breakpoints (pipe vertices,
   conductor vertices projected onto the pipe, grounds, joints).
3. `lef.energized_currents`: phase currents from the case; fault mode puts the total fault current
   on the faulted phase, scaled by the IEEE 367 split factor when `shield_model = "split_factor"`
   (or when no shields are modelled). A given `total_fault_a` is the 0 degree reference phasor; a
   source model (docs/source_model.md) hands over the solved angle in `FaultSpec.angle_deg` so the
   pre-fault currents of the other phases keep their relation to it. `shield_model = "computed"`
   solves the continuously grounded shield currents `Z_ss I_s = -Z_sp I_p` per section instead;
   `"given"` takes them from the case.
4. `E = -sum_k Z_m,k I_k` per section, shielding factor `|E| / |E_phases_only|`.
5. `tl` / `network`: source-augmented two-port per section, Norton injections `-E/Z` and `+E/Z` at
   the section's start and end nodes, nodal solve with grounds (shunt `1/R`), insulating
   joints (node split) and open ends; profile reconstruction inside each sub-segment.
6. `criteria.lef_assessment`: peak pipe potential against the case's limits (NACE steady-state
   touch; fault coating-stress and structural; IEEE 80 touch limit from the clearing time).

Conventions: SI internally, `z > 0` overhead and `z < 0` buried, potentials to remote earth,
currents in the +chainage direction. The pipe potential is taken as the touch voltage at an exposed
appurtenance (conservative). Layered soil needs `analysis.line_rho_ohm_m` because the line kernels
assume a homogeneous earth. The combined fault case, where the faulted footing's earth potential
and the pipe's conductive coupling with it enter beside this inductive solve (`fault_combined`,
superposed or coupled, appurtenance touch values), is described in docs/combined.md.

## Running

```
uv run emitool validate examples/row_fault_demo.toml
uv run emitool run examples/row_fault_demo.toml --out runs
uv run emitool sweep examples/row_fault_demo.toml conductors.pipe.coating.resistance_ohm_m2 1e4,1e5,1e6
uv run emitool sweep examples/row_fault_demo.toml energization.fault.split_factor 0.4,0.6,0.8
```
