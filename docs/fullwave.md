# Full-wave frequency-domain grounding (Phase 9c, item F)

Public sources: L. Grcev and F. Dawalibi, "An electromagnetic model for transients in grounding
systems", IEEE Trans. Power Delivery 5(4), pp. 1773-1781, 1990 (the formulation and the harmonic
impedance of grounding electrodes); T. Takashima, T. Nakae and R. Ishibashi, "Calculation of
complex fields in conducting media", IEEE Trans. Electrical Insulation EI-15(1), pp. 1-7, 1980,
and "High frequency characteristics of impedances to ground and field distributions of ground
electrodes", IEEE Trans. Power Apparatus and Systems PAS-100(4), pp. 1893-1900, 1981 (modified
image theory); Balanis, Antenna Theory, section 8.5 (induced-EMF dipole impedance, the
free-space check); King, Theory of Linear Antennas (finite-radius corrections of the dipole
impedance). Package `engine.fullwave` (`kernels`, `solve`, `fields`), case mode
`analysis.mode = "em_fields"`.

## Scope and limits

- Homogeneous lossy earth of resistivity `rho` and relative permittivity `eps_r`, both from the
  case (`soil.model = "uniform"`, `soil.eps_r` required). There is no layered full-wave kernel:
  a two-layer or multilayer soil is refused in this mode.
- Thin wires: the current is uniform around the circumference, the observation point sits on the
  wire surface (distance `sqrt(d^2 + a^2)`), segments are much longer than the radius. The solve
  refuses a segment shorter than 8 radii (`solve.THIN_WIRE_MIN_LENGTH_OVER_RADIUS`), the
  segment-length guideline for the thin-wire kernel of the NEC-2 user's guide (Burke and Poggio,
  1981, part III), naming the segment, its length and radius; the summary records the smallest
  length to radius ratio of the segmentation.
- Conductors buried or at grade (`z <= 0`); conductors in air are not modelled (the free-space
  medium of the kernels serves the antenna checks only).
- Frequency range: power frequency to the MHz range, the segment-length rule below holding at the
  highest frequency of the sweep.
- Excitation: a current injected at the node nearest the injection point with its return at
  remote earth (`Z = V_node / I`), or, through the engine API, injected at one node and extracted
  at a second one (`return_point`), which by linearity reads the impedance of a delta-gap voltage
  source between the two nodes, `Z = (V_a - V_b) / I`. The case file uses the first form.

## Medium constants (`kernels.Medium`)

With the `e^{j omega t}` convention the complex wavenumber of the earth is

    k^2 = omega^2 mu0 (eps - j sigma / omega) = omega^2 mu0 eps - j omega mu0 sigma,   Im k <= 0

with `eps = eps_r eps0` and `sigma = 1 / rho`, so that the retarded Green's function
`g(R) = e^{-j k R} / (4 pi R)` decays with distance. In a good conductor (`sigma >> omega eps`)
`k = (1 - j) / delta` with the skin depth `delta = sqrt(2 rho / (omega mu0))`; in free space
`k = omega / c`. The complex wavelength `2 pi / |k|` is the length scale of the segment rule: for
100 ohm m and `eps_r` 10 it is 6.6 m at 10 MHz, 650 m times `2 pi / sqrt 2` at 60 Hz.

## Modified image theory (earth-air interface)

For a source and an observation point in the earth the interface is represented by one image
across `z = 0` carrying the coefficient

    Gamma = (eps_e* - eps_0) / (eps_e* + eps_0),   eps_e* = eps_e - j sigma / omega

for the scalar potential of a charge (Takashima, Nakae and Ishibashi). `Gamma -> +1` at low
frequency, the insulating-air image of the static kernel of the grounding engine, and
`Gamma -> (eps_r - 1) / (eps_r + 1)` at high frequency. For the vector potential a current element
images as the mirror image of its end charges weighted by `Gamma`: the mirrored element keeps the
direction of a horizontal element (`+Gamma`) and reverses a vertical one (`-Gamma`). The engine
applies `+Gamma` to the mirrored segment with its mirrored direction, so `t_i . t_j'` carries the
sign rule for any orientation; this is the only choice consistent with the charge images through
the Lorenz gauge, and it reduces to the static air image when `Gamma -> 1`. The implementation of
the rule is checked by two equivalences that run no image code (unit tests): a rod driven from
grade in the half-space equals a rod of length 2L in the infinite medium (`Medium` without the
interface) fed at its centre with 2I (1e-6 at 60 Hz, 1e-3 at 1 MHz, where `Gamma = 0.9993 - 0.011j`),
and a horizontal wire at depth h equals the superposition of two wires at -h and +h in the infinite
medium (1e-6 at 60 Hz, 5e-4 at 100 kHz, 5e-3 at 1 MHz, the residual bounded by `|1 - Gamma|`).

### Limitation: the vector-potential image of horizontal elements

The `+Gamma` image of a horizontal current element is the limit of the exact half-space
solution for length scales large against the skin depth. With the same `mu0` on both sides of
the interface, the spectral image coefficient of the
horizontal vector potential is the TE reflection coefficient `(u1 - u0) / (u1 + u0)` with
`u = sqrt(lambda^2 + gamma^2)` (Sommerfeld half-space theory; Wait, Electromagnetic Waves in
Stratified Media), which tends to +1 for `lambda << |k_earth|` and to 0 for `lambda >> |k_earth|`.
At electrode dimensions small against the skin depth the exact solution therefore carries no
vector-potential image; the complex-depth (Deri) image of the quasi-static `freq_grounding` engine
(`mom.partial_inductance_matrix`) reproduces that behaviour, its image sitting about `sqrt(2) delta`
away. (For the scalar potential `+1` is the correct insulating-air image at every scale, so the
resistance and the potentials are unaffected.)

The modified image theory is kept as the full-wave model, and its consequence is stated here, in
the module docstring and in the summary notes rather than blended away with an unpublished rule.
While the electrode is small against the skin depth the
inductance of horizontal elements is over-estimated against `freq_grounding` by about

    (ln(l / h) - 1) / (ln(2 l / a) - 1)

for a wire of length `l`, radius `a` and depth `h`: the ratio of the uniform-current mutual Neumann
integral with the mirror at distance `2 h` to the self integral (Grover's straight-filament
formulas), 0.337 for the 20 m, 5 mm, 0.5 m deep wire. Measured ratios of the static-referenced
reactance of `em_fields` to the reactance of `freq_grounding` on that wire: 1.369 at 60 Hz, 1.365
at 1 kHz (skin depth 159 m), 1.348 at 10 kHz (50 m) and 1.232 at 100 kHz (16 m, below the wire
length, where the two models converge towards the large-scale limit). The resistances agree
(1.2e-6 at 60 Hz, 9e-5 at 1 kHz, 3e-3 at 10 kHz), and a vertical rod's reactance is within 1.5 % at
1 kHz (0.989; its image is adjacent and collinear, so the vector-potential image matters little).
The low-frequency agreement with the quasi-static solve stated below therefore holds for the
resistance, the potentials, the currents and vertical elements, not for the reactance of
horizontal conductors: a user comparing a horizontal counterpoise between the two modes sees the
inductive corner of `em_fields` about a third lower in frequency. The acceptance test
`test_horizontal_wire_reactance_against_the_quasi_static_solve` asserts the measured ratio within
3 % of the formula at 60 Hz, 1 kHz and 10 kHz, its fall towards 1 with the skin depth, and the rod
and resistance agreements. The physically complete fix is a Sommerfeld-integral or complex-depth
image for the vector potential with its Lorenz-gauge consequences for `P`; it is a design change
left for a future version.

## Generalised circuit formulation

Every segment `j` carries a uniform longitudinal current `I_s,j` and leaks a uniform current
`I_leak,j` into the earth (the formulation of the full-wave grounding codes, Grcev and Dawalibi
1990, which the quasi-static `freq_grounding` mode already uses). The series branches have the
partial impedances

    Z_ij = j omega mu0 / (4 pi) [ (t_i . t_j) N_ij + Gamma (t_i . t_j') N_ij' ] + delta_ij Z_int,i L_i
    N_ij = int_i int_j e^{-j k R} / R dl dl',   R = sqrt(|r - r'|^2 + a^2)

with the internal impedance per metre of the solid round conductor (`engine.impedance.internal`)
on the diagonal, and the leakage drives the scalar potential through the potential coefficients

    P_ij = 1 / (4 pi (sigma + j omega eps)) < int_j e^{-j k R} / R dl' / L_j >_i  + image

where `< >_i` is the Galerkin average over the testing segment (as `mom.potential_matrix`). `P`
follows from the continuity equation on the wire and the Lorenz-gauge scalar potential of the
segment charge `q = I_leak / (j omega)`: `phi = q g / eps_c = I_leak g / (sigma + j omega eps)`,
which is `rho I_leak / (4 pi R)` at low frequency. The nodal assembly is that of
`mom.solve_grounding_frequency`:

    V_a - V_b = sum_k Z_jk I_s,k,   (V_a + V_b) / 2 = sum_k P_jk I_leak,k,   A^T I_s + B^T I_leak = I_inj
    => [ A^T Z^-1 A + B^T P^-1 B ] V = I_inj

Reciprocity: `Z` and `P` are symmetric to roundoff (the thin-wire distance of a pair is
regularised with `a^2 = (a_i^2 + a_j^2) / 2`, the Galerkin estimate symmetrised), and the
solution is reciprocal (unit tests, 1e-10).

## Quadrature and the static subtraction

The singular `1 / R` part of every kernel has the closed forms the grounding engine already uses:
the finite line-source potential (`greens._line_source_factor`) integrated in closed form along
the source and by Gauss-Legendre points along the testing segment, the direct self term of the
potential coefficients and of the Neumann integral exact (`mom.neumann_direct_self`). The Neumann
integrals of distinct segments use the same closed-form inner integral (the Gauss product rule of
the quasi-static engine loses about 2 % on adjacent segments, where `1 / R` peaks at the shared
end; the closed inner integral loses 1.3 % with 4 outer points, 4e-4 with 8). The smooth remainder
`(e^{-j k R} - 1) / R`, which tends to `-j k` at small `k R`, is integrated by the Gauss product
rule over both segments (`analysis.gauss_points` per segment, 4 by default). The static parts are
built once per sweep; one frequency costs two dynamic fills (direct and image, shared by `P` and
`Z`) and three dense solves.

At `k -> 0` the potential coefficients reduce to `mom.potential_matrix` of the uniform soil bit
for bit on collinear segmentations (rods), and to its symmetrised value elsewhere. A horizontal
segment at grade (`z = 0`, allowed by the burial rule) is its own mirror image, so its image self
term gets the same exact-minus-Gauss correction as the direct one (potential factor and Neumann
integral); the Gauss average sits 0.5 % high on a 0.5 m piece of a 5 mm wire, and with `Gamma = 1`
the half-space `P` of a wire at grade equals twice the infinite-medium `P` (unit test; the
quasi-static `mom.potential_matrix` keeps the Gauss average there).

## Lorenz-gauge potential and the static reference

Expanding `e^{-j k R} / R = 1 / R - j k + O(k^2 R)`, the potential coefficients carry the uniform
first-order term

    c = -j k (1 + Gamma) / (4 pi (sigma + j omega eps))   (ohm per ampere of total injected current)

which shifts every node potential by `c I_inj` and leaves the currents unchanged. It is a real
property of the Lorenz-gauge scalar potential of an electrode whose return current is at remote
earth (the voltage from a sphere to infinity along a radial path in a lossy medium is
`I e^{-j k r0} / (4 pi sigma_c r0)`). The harmonic impedance of Grcev and Dawalibi 1990 is defined
as `V / I` with `V` the scalar potential of the feed point computed from the leakage currents in
the Lorenz gauge, so it carries this term; what other programs report is not claimed here.
For a 10 m rod in 100 ohm m soil at 60 Hz it is `-(1 + j) 0.0245 ohm`, 2e-3 of the resistance; it
grows as `sqrt f` in the conductive range, so the raw `|Z(f)|` of a small electrode dips by a few
percent between power frequency and the inductive corner before it rises. Every result therefore
reports both

- `impedance_ohm`: the Lorenz-gauge potential of the injection node per ampere (the harmonic
  impedance `Z(f)` of the full-wave literature), and
- `impedance_static_reference_ohm = impedance_ohm - c`: the resistance the quasi-static
  solve of `freq_grounding` tends to at low frequency (within 1e-4 on `|Z|` at 60 Hz and 1e-6 at
  1 Hz on the rod and the pole example, unit tests; the reactance of horizontal elements differs
  by the vector-potential image, see the limitation above). A two-node injection carries no
  uniform term.

The expansion behind `c` holds only while `|k| R` is small over every pair of segments and images
(`e^{-jkR} / R = 1 / R - jk + k^2 R / 2 + ...`, the second-order term `|k| R / 2` relative to the
first). The static reference is therefore reported only while `|k| D <= 0.3`
(`solve.STATIC_REFERENCE_KD_MAX`), with `D` the diagonal of the bounding box of the nodes and their
mirror images: the second-order term is then at most 15 % of the first-order one at the farthest
pair, and on the 10 m rod (D = 20 m) the uniform term fits the actual `P - P_static` within 1.1 %
at 60 Hz, 7.3 % at the bound (|k| D = 0.31, about 2.8 kHz) and no longer at |k| D = 0.56 (10 kHz,
12.8 %), unit test. Above the bound the value is NaN in the engine and the dataset, null in the
summary (with `valid = false` and `kd` per row and `static_reference.valid_up_to_hz` for the sweep),
`n/a` in the report tables and absent from the dashed curve of the plot; the raw impedance is
unaffected. For the rod example the static reference is shown up to 2 kHz, for the grid example
(D = 28.3 m) up to 1 kHz.

Surface potentials at grade go through the same kernel (`fields.surface_grid`, method
`fullwave_mit`); touch and step voltages are differences, in which the uniform term cancels.

## Segment-length rule (numerical control)

Every segment must be shorter than `wavelength_m(f_max) / segments_per_wavelength` with the complex
wavelength `2 pi / |k|` of the earth at the highest frequency of the sweep.
`analysis.segments_per_wavelength` is 10 by default (the rule of thumb of the full-wave grounding
literature; the schema allows 4 to 100). A coarser segmentation is refused before any solve with a
message naming the longest segment, the limit and the wavelength; the check is made on the
segments as cut, not on the requested maximum. For 100 ohm m and `eps_r` 10 the limit at 10 MHz is
0.66 m, so the shipped examples use `max_segment_m = 0.5`.

## Case file, CLI and results

`analysis.mode = "em_fields"`; `[soil]` uniform with `eps_r`; `frequency.sweep_hz`, an explicit
list of frequencies (required; the sweep is sorted and duplicates dropped); one
`[[energization.injections]]` into a `ground_electrode` or `mitigation` conductor (`at` start, end
or chainage, `magnitude_a`); `[[observation]]` surface grids evaluated at every sweep frequency;
`analysis.max_segment_m`, `gauss_points`, `junction_tolerance_m`, `connect_crossings` as in the
grounding modes. `soil.eps_r`, `frequency.sweep_hz` and `analysis.segments_per_wavelength` are
refused in the other modes. `emitool run` prints the sweep table; `emitool sweep` reports
`z_lf_magnitude_ohm`, `z_lf_angle_deg`, `z_max_magnitude_ohm`, `z_max_frequency_hz`, `gpr_lf_v`
and `touch_max_v`. An engine refusal (segment rule, conductor above grade) exits 1 with the
message.

The dataset has a `frequency` dimension: `impedance_magnitude_ohm`, `impedance_angle_deg`,
`impedance_real_ohm`, `impedance_imag_ohm`, `impedance_static_reference_*`, `gauge_offset_*`,
`gpr_v`, `skin_depth_m`, `wavelength_m`; `node_potential_v` and `_angle_deg` as
`(frequency, node)`; `leakage_a`, `leakage_density_a_per_m`, `series_current_a` and their angles
as `(frequency, segment)`; the segment geometry; surface grids as `(frequency, grid{k}_y,
grid{k}_x)`. The summary carries the sweep table (one row per frequency with Z, static reference,
gauge term, GPR, far-node ratio, wavenumber, skin depth, wavelength, Gamma), `low_frequency` (the
first row), `max_magnitude`, the segment rule, the static-reference bound (`kd_max`, `D`,
`valid_up_to_hz`, the thin-wire ratio), the medium, timing and one grid row per grid and
frequency. The report shows `|Z(f)|` and the angle (raw, and the static reference where
`|k| D <= 0.3`), the GPR against frequency, the layout with the low-frequency leakage density and
the surface grids at the lowest and the highest frequency. The VTK export writes the lowest
frequency.

## Acceptance (tests/unit/test_fullwave.py, tests/benchmark/test_fullwave_benchmarks.py)

- Medium constants and the MIT coefficient against independent closed forms; `Gamma -> +1` at
  1 and 60 Hz, `(eps_r - 1) / (eps_r + 1)` at high frequency; the vector-potential sign rule by the
  two image-free equivalences (half-space rod against the centre-fed 2L rod in the infinite
  medium, 1e-6 at 60 Hz and 1e-3 at 1 MHz; buried wire against two mirrored wires, 1e-6 at 60 Hz,
  5e-3 at 1 MHz).
- Limitation of the vector-potential image: the 20 m horizontal wire's static-referenced reactance
  against `freq_grounding` within 3 % of `1 + (ln(l / h) - 1) / (ln(2 l / a) - 1) = 1.337` at 60 Hz,
  1 kHz and 10 kHz, falling towards 1 at 100 kHz; resistances within 1e-5, 2e-4 and 5e-3; the rod's
  reactance within 1.5 % at 1 kHz.
- Static reference bound: the uniform gauge term fits `P - P_static` within 8 % at `|k| D = 0.3` on
  the rod and not at 0.56; the sweep masks the static reference above the bound, the summary
  carries `valid` and `kd`; a two-node injection is never masked.
- Image self term at grade: exact closed form on the image diagonal of a wire at `z = 0`, the
  half-space `P` twice the infinite-medium `P` to 1e-8, the 60 Hz resistance within 3 % below
  Sunde's wire with `2 h = a`.
- Thin-wire rule: segments shorter than 8 radii refused with the ratio in the message.
- Static subtraction: `P(k -> 0)` equals `mom.potential_matrix` to 1e-12 on a rod; the direct
  Neumann integrals agree with `mom.partial_inductance_matrix` (image at infinity) to 1e-6 on
  separated segments and sit closer to the exact collinear integral on adjacent ones.
- Low-frequency limit: the rod and the pole example at 60 Hz agree with
  `solve_grounding_frequency` within 1e-4 on `|Z|` and 0.1 degree once the independently
  computed gauge term is taken off (the raw value within 4e-3), the 1 Hz resistance within 1e-6,
  the surface potentials within the second-order bound `|k|^2 R^2 / 2`. (At 60 Hz the reactance
  is 5e-4 of the resistance, so this agreement does not test the reactance; the horizontal-wire
  test above does.)
- Reciprocity of `Z` and `P` to 1e-10 at 60 Hz, 100 kHz and 2 MHz on the 20 m grid, with mixed
  radii, and of the solution; `Re Z > 0` at every frequency of the example sweeps.
- Free-space dipole against the induced-EMF closed form (Balanis 8-60, computed in the test with
  `scipy.special.sici`, 73.13 + j42.54 ohm with `eta = 120 pi`): the moment-method value tends to it
  as the wire thins (`|Z|` within 3 % at `a = L / 1e8`); at `a = L / 1e4` the solve gives
  79 + j44 ohm, the finite-radius correction of King's theory (resistance above the induced-EMF
  value, decreasing monotonically with the radius) and what NEC-type codes report for such a
  wire; the reactance within 5 % there (a delta-gap feed's reactance moves logarithmically with
  the feed segment); resonance at `L / lambda` between 0.46 and 0.495; a short dipole's radiation
  resistance within 6 % of `20 pi^2 (L / lambda)^2`.
- A 20 m horizontal wire: `|Z|` monotone non-decreasing above the frequency where the reactance
  exceeds the low-frequency resistance, the static reference reported up to 2 kHz (its `|k| D`
  bound) and NaN above, the low-frequency value within 5 % of Sunde's resistance; a 10 m rod's
  `|Z|` at 1 MHz exceeds its DC resistance.
- The segment rule refuses under-resolved cases with the limit in the message; burial enforced.
- Schema, loader and CLI end to end on a short sweep (dataset, summary, report, VTK), both
  examples validate and run with the sweep time recorded (not asserted, so that a busy machine
  cannot fail a physics test); `tests/needs_confirmation/test_fullwave_literature.py` holds xfail
  placeholders for Grcev's published rod (Grcev and Dawalibi 1990), 60 m grid (Grcev 1996) and
  square-grid (Grcev and Heimbach 1997) harmonic-impedance points, values still to be transcribed
  from the papers.

## Performance

Numpy fills vectorised over segment pairs in blocks of 64 observation segments. On a 16-thread
machine the grid example (400 segments, 385 nodes, 17 frequencies, 31 x 31 surface grid) takes
about 39 s with one BLAS thread and about 90 s with OpenBLAS's default 16 threads (the three dense
complex solves per frequency run slower multithreaded at this size; the thread variables are
recorded in the provenance). The benchmark records the time as a test property and asserts
nothing on it. A compiled fill is a follow-on.
