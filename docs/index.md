# EMI Tool documentation

Method notes per module, the user guide, the verification record and the release procedure.
Every method is cited to its published source in these notes. Section numbers cited as
"design X.Y" in docstrings and notes refer to the project's design notes, which are not part of
this repository; the published sources they rest on are cited here and in the code.

## Module notes

- `soil.md` : layered-earth soil resistivity inversion from Wenner and Schlumberger soundings (Phase 1).
- `lef.md`  : earth-return impedance kernels and the inductive LEF engine (Phase 2).
- `grounding.md` : Green's functions (uniform, two-layer images, N-layer digital-filter kernel with every single-reflection path in closed form, adaptive source quadrature and a two-filter remainder accurate to a few 1e-9 near interfaces), method of moments, IEEE 80 closed forms, frequency-domain grounding, compiled kernels, grade-level tabulated surface fields (Phase 3, Phase 9a).
- `f05.md` : lossless F05 reader, user-supplied grammar, import/export commands (Phase 4).
- `reporting.md` : HTML/PDF reports and VTK export (Phase 4).
- `line_constants.md` : multi-conductor line constants, bundles, Kron reduction, sequence values (Phase 5).
- `fault_ladder.md` : fault current distribution along a shield-wired line and its use by the LEF and combined cases (Phase 6).
- `kmz.md` : KMZ/KML route import, local projection, cross-section offsets, structures to spans, ROW case generation (Phase 7); grounding sites: rings, bars, rods and generated meshes from polygons for the grounding modes (Phase 9a).
- `accorrosion.md` : AC corrosion current density at a coating holiday, AMPP SP21424 / ISO 18086 formula, criteria rows and sweep metric (Phase 8).
- `source_model.md` : voltage-and-impedance energization of the LEF source (terminal sources
  behind sequence or per-phase impedances, loads, two-ended faults feeding the `[fault_ladder]`
  solve) (Phase 5 follow-on).
- `mitigation.md` : mitigation elements of the LEF engine: distributed and coupled ribbons (Sunde conductance, exact two-conductor pi equivalent, bonds), decouplers, element currents, sweeps by element name (Phase 8 part 2).
- `combined.md` : combined fault case, inductive plus conductive: the superposition (Phase 4) and the coupled conductive solve of the pipe, its ribbons, rod electrodes and appurtenance grounds in the footing's earth potential field, appurtenance touch, outputs and acceptance (Phase 9b item C).
- `fullwave.md` : full-wave frequency-domain grounding in a homogeneous lossy earth: retarded thin-wire kernels, modified image theory interface, Lorenz-gauge potentials and the static reference, segment-length rule, harmonic impedance sweep, `em_fields` case mode, dipole and quasi-static acceptance (Phase 9c).
- `transients.md` : transients by the frequency-domain method on the full-wave sweep: current waveforms (double exponential, Heidler, sampled), time grid and checks, interpolation of the harmonic transfer functions onto the FFT grid, transient GPR, per-node crests, probe touch and step, impulse impedance and coefficient, `transient` case mode, measured bands (Phase 9d).
- `guide.md` : user guide: a study step by step with the exact commands and case fields (Phase 10).
- `verification.md` : verification record: every acceptance anchor per module with its source, tolerance and measured value (Phase 10).
- `release.md` : version scheme (hatch-vcs tags), local CI scripts and the release checklist (Phase 10).
