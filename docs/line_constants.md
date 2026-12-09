# Multi-conductor line constants (Phase 5)

`emitool.engine.lines.pul.line_constants` builds, for an overhead cross-section:

- the series impedance matrix per unit length (Ohm/m) from the Phase 2 kernels (Carson-Clem,
  Deri or exact; resistance from the given R_ac or the Bessel internal impedance, inductance
  through the GMR);
- the Maxwell potential-coefficient matrix with the perfect-earth image and its inverse, the
  capacitance matrix;
- bundle equivalents: GMR_b = (n GMR R^(n-1))^(1/n), r_b likewise, resistance
  divided by n, with R the bundle circle radius for n subconductors at spacing s;
- Kron reduction of shield and neutral conductors (continuously grounded) for both matrices, and
  the shield current factors I_s = -Z_ss^-1 Z_sp I_p;
- sequence impedances and capacitances (diagonal of A^-1 M A; untransposed lines keep small
  off-diagonal terms, see the test).

Checks: the earth terms cancel in the positive sequence of a symmetric line (Z1 = Zs - Zm, X1 from
ln(D/GMR) exactly), bundle textbook factors (sqrt(GMR d), cbrt(GMR d^2), 1.0905 (GMR d^3)^(1/4)),
capacitance against the image closed form, Kron reduction against the grounded-shield solve.

Not covered: buried cables (capacitance needs a cable model) and Kersting Example 4.1 as a
transcribed golden case. The voltage-and-impedance energization of the LEF source is described in
`source_model.md`.
