# Conductive coupling and grounding (Phase 3)

Public sources: Sunde 1949, Dwight 1936, Dawalibi & Mukhedkar 1975, Heppe 1979, Schwarz 1954,
IEEE Std 80, Grcev / Dawalibi frequency-domain grounding, Deri et al. 1981 (complex image),
Guptasarma & Singh 1997 (digital linear filters), Ericson 2005 (Real-Time Collision Detection,
closest points of two segments).

## Green's functions (`engine.grounding.greens`)

- Uniform earth with the insulating air interface (positive image).
- Two-layer earth, electrodes in the top layer: image series in powers of the reflection
  coefficient, truncated at a relative tolerance; electrodes reaching below the interface, and
  contrasts whose series would run beyond order 200 000, take the N-layer kernel instead
  (N-layer section below).
- Uniformly leaking straight segments use the finite line-source closed form, applied image by
  image, so the potential-coefficient matrix needs no quadrature over the source.
- Validation: the series at the surface equals Phase 1's Hankel-filter potential to 1e-6 (the
  Lipschitz link), the uniform limit is exact, and the closed forms (hemisphere, sphere, Dwight rod,
  Sunde wire) are reproduced.

## Low-frequency method of moments (`engine.grounding.mom.solve_grounding`)

Pulse leakage basis on every segment, Galerkin testing (Gauss-Legendre average over the observation
segment, exact direct self term), equipotential metal, bordered solve for leakage currents and GPR.
Galerkin testing matters: midpoint collocation gives grid resistances that swing by +/-7 % with the
position of conductor crossings relative to segment boundaries; Galerkin is stable.
Rods and wires land within 1 % of Dwight and Sunde (slightly below, as non-uniform leakage must);
the IEEE 80 B.1 grid gives 2.65 ohm against the EPRI numerical 2.67 ohm and Sverak's 2.78 ohm.

## Node detection: junctions and crossings (`mom.connect_junctions`)

Drawn networks connect conductors wherever an end lands on another conductor: a rod driven
through a ring, a counterpoise lead ending on a rod, two wires crossing. In a drawing or an
imported file such a contact is often exact only to the drafting precision, and a lead may end on
the interior of a conductor that has no vertex there, while the solver connects conductors only at
the shared nodes of its segmentation. Node detection turns the geometric contacts into shared
nodes before the segments are cut: `segment_electrodes` runs `connect_junctions` when
`junction_tol_m` > 0. Vertices within the tolerance of another vertex are snapped onto it (the
earlier one in file order keeps its position), a vertex within the tolerance of the interior of
another edge is moved onto the edge and the edge is split there (T junction), and with
`connect_crossings` two edges passing within the tolerance of each other at interior points are
both split at their closest point (X crossing; the closest points of two segments follow Ericson
2005, Section 5.1.9). Passes repeat until nothing changes. The tolerance is 0 by default
(coincident ends only); set `analysis.junction_tolerance_m` in the case file (crossings are
connected too unless `analysis.connect_crossings = false`), larger than the gaps left by drafting
and smaller than the distance between conductors that must stay apart, since every vertex within
the tolerance of a conductor is joined to it.

Why it matters: in the frequency-domain solve a conductor that touches the network only
geometrically shares no node with it and floats. It receives no net current from the injection and
couples to the rest of the network through the soil only, so the fault current leaks from fewer
conductors and the GPR comes out too high; `emitool kmz-to-grounding` therefore refuses a
`freq_grounding` case of several elements with a zero tolerance. In the low-frequency
equipotential solve every conductor is held at the one GPR whether connected or not, so there node
detection changes only where segments end, and with it the leakage pattern. Checks:
`tests/unit/test_grounding_junctions.py` (detected T and X junctions reproduce explicitly drawn
connections to 1e-10, gaps inside the tolerance close and outside stay open, layer splits and
idempotence).

## IEEE Std 80 closed forms (`engine.grounding.ieee80`)

Sverak resistance, effective conductor count, Km / Ks / Ki / Kii / Kh, mesh and step voltages,
Schwarz grid-plus-rods (k1, k2 are inputs read from the standard's curves). `assess_grid` runs the
whole screening and reproduces Annex B.1 (Rg 2.78, GPR 5304 V, Km 0.89, Ks 0.406, Em 1002 V,
Es 610 V, tolerable 838 V and 2687 V). The expressions are flagged for confirmation against the
licensed text; reproducing the standard's own example is the check applied.

## Fields (`engine.grounding.fields`, grade-level fast path `engine.grounding.surface`)

Surface potential on an x-y grid, touch (GPR minus surface potential; for the frequency-domain solve
the injection-node potential minus the surface potential, in magnitude), step as the larger of the
+x and +y stride differences, line profiles. Every evaluation goes through
`solution.surface_potential(points, method=None)`.

Surface fields in N-layer soils. Through the layered kernel a surface grid costs one filter sum
per observation point, segment and Gauss point (about 1.7 microseconds compiled on a 16-thread
machine): 77 s for the 71 x 71 B.1 grid with its two stride grids (15 123 points) over
770 segments in the five-layer soil of the pole example (a soil invented for demonstration, see
the end of the N-layer section), on top of the 9 s solve. Observation points of surface grids,
touch and step evaluations and profiles all sit at grade (z = 0, in the first layer), and there
the smooth remainder of the kernel, the part that goes through the filter once every path with
at most one reflection is taken out in closed form, depends on the horizontal distance r and the
source depth only. `surface.build_grade_table` tabulates it once per solution and source layer:
r on a uniform grid in ln r from the smallest thin-wire radius (the kernel clamps r at the
segment radius) to beyond the largest observation distance, 200 nodes per decade, cubic Lagrange
interpolation in ln r; the depth, for a layer whose segments are all horizontal, on their
distinct depths (then the table is exact in depth whatever the subdivision of the source
segments, since every Gauss point of a horizontal segment has its depth; when such a layer holds
more than 128 distinct depths and the graded grid of `surface.depth_grid` is smaller, on that
grid), and, for a layer holding a vertical or sloping segment, always on the graded grid spanning
the end depths of its segments, with cubic Lagrange interpolation in depth. The second rule is
how the table lives with the adaptive source quadrature of the N-layer kernel (N-layer section
below): that quadrature places Gauss points anywhere along a segment (the pieces depend on the
observation point), so a vertical or sloping segment has no finite set of Gauss depths to
tabulate, and the graded grid is used whatever the segment length. The closed-form terms stay
exact; the table is filled by the compiled kernel `kernels.grade_table_values` on the numba
backend and by the numpy reference kernel otherwise (the two agree to roundoff), with the same
near and far filters and the same clamp as the direct path, and it is rebuilt when later points
reach beyond its r range.

What the table guarantees. The remainder is an image-type field whose nearest image, seen from
grade, lies at least `remainder_floors[0, s]` below grade (every path with at most one reflection
is in closed form, so for a source in any layer the remainder's images sit at least one layer
thickness away) and at least the source depth z_s away (every remaining path has a vertical
length of at least z_s). The remainder is therefore smooth in ln r and in depth on the
scale max(h_floor, z_s), and the cubic Lagrange error falls with the fourth power of the node
spacing divided by that scale. The depth grid follows those scales: uniform with a spacing of
ln(10) / 200 first-layer thicknesses for first-layer sources, geometric with the ratio
exp(ln(10) / 200) for deeper layers. With a relative spacing of 0.0115 in both directions the
interpolation error is bounded near (0.0115)^4, about 2e-8, in every soil and for every
segmentation, so `"auto"` can take the table without inspecting the case. Measured against the
direct path on the B.1 grid in the five-layer soil of the pole example, the worst point-by-point
deviation of the surface potential is 4.2e-7 at 50 nodes per decade in r, 2.6e-8 at 100,
1.7e-9 at 200 (the default) and 1.0e-10 at 400; with the depth grid in use (a 30 m rod and a
0.4 to 15 m slope in three-layer soils, a 1 to 5 m slope in the five-layer soil) 6e-10 to
1.2e-9 on the potential, within 5e-8 on the step grid point by point and within 3e-9 on the
touch and step maxima, and the pole example measures 1.0e-9 on the 12 m grid. On the two
three-layer cases a uniform grid of 128 depths, whatever the depth span, misses the 1e-6
acceptance by up to 1.7 times on the potential and 21 times on the step grid (measured
2026-12-08), which is why the depth nodes follow the smoothness scale. The acceptance is
agreement with the direct layered kernel; the accuracy of that kernel against the exact Green's
function is the subject of the accuracy paragraph of the N-layer section below (a few 1e-9 near
sources just under an interface). With the compiled kernels the table costs milliseconds to
under a second to build at the default density (16-thread machine, measured 2026-12-09).

Method switch: `surface_grid(..., method=)`, `surface_potential(..., method=)` or the environment
variable `EMITOOL_SURFACE_METHOD` (read at call time) take `"auto"` (default: the table for layered
soils when every point is at grade, the layered kernel otherwise), `"direct"` (always the layered
kernel, the reference the table is checked against) or `"tabulated"` (demands the table and
raises for image-series soils or points below grade); `profile(..., method=)` takes the same
argument. The method used is recorded as `SurfaceGrid.method` and in the grounding summary as
`surface_method` and per grid as `method`: `"image"` (uniform and two-layer image series, under
`"auto"` and `"direct"` alike), `"layered_direct"` or `"layered_tabulated"`.

Checks (`tests/unit/test_surface_fast.py`, `tests/benchmark/test_grounding_performance.py`): the
fast surface potentials agree with the direct layered path to 1e-6 point by point (measured
1.0e-9 on the pole example and 1.7e-9 on the B.1 grid) on the pole example of
`examples/pole_ground_multilayer.toml` (12 m grid at 0.5 m, frequency-domain and LF solves, line
profile) and on the IEEE 80 B.1 grid in the same five-layer soil (110 segments in the unit tier,
770 segments and the full 71 x 71 grid in the benchmark), step grids and touch and step maxima to
1e-6 (tied maxima of symmetric grids may be ordered differently at roundoff, so the check is
that each path's argmax is a maximum of the other to 1e-6), the table nodes reproduce the numpy
reference kernel to 1e-14 when filled by it and to 1e-12 when filled by the compiled kernel, the
depth grid has the designed spacing, conductors with hundreds of distinct Gauss depths (a 30 m rod
with 236 and 468 distinct depths, a 0.4 to 15 m slope with 285 and 569, a 1 to 5 m slope in the
five-layer soil with 176) agree to 1e-6 on potential, step grid and touch and step maxima both
when the depths are kept exactly and when the graded grid is used, the compiled and numpy
evaluations of the table agree to 1e-10, image-series soils return bit-identical values and
report `"image"`, and the argument and environment switches select the direct path. Cost on a
16-thread machine: the 71 x 71 B.1 surface grid with its two stride grids in the five-layer
soil takes 0.65 to 0.80 s through the table (compiled, about 0.06 microseconds per point and
segment; the numpy evaluation of the table takes about 25 microseconds per pair, 290 s for the
same grids), against 77 s through the direct layered kernel (the solve itself 9.0 to 9.5 s).

## Frequency-domain extension (`engine.grounding.mom.solve_grounding_frequency`)

Unlike in the LF solve, the conductors are not equipotential. Each segment is a series branch
with internal impedance plus partial self and mutual inductances with earth return by the
complex-image method (Deri depth, finite-segment Neumann integrals by Gauss product rules, exact
direct self term), and leaks through the same potential-coefficient matrix. Nodal solve
``[Aᵀ Z⁻¹ A + Bᵀ P⁻¹ B] V = I``. Valid at power frequency and low harmonics (no displacement
current in the earth). Checks: the rod reduces to the LF solve at 1 mHz; an end-fed 300 m wire
shows the series-resistance and reactance attenuation of the far end and reciprocity. A published
frequency-dependent impedance point is still to be transcribed (needs_confirmation).

## N-layer soils (`engine.grounding.greens.LayeredSoil`)

For three or more layers, and for two-layer soils whose electrodes reach below the interface or
whose image series would run beyond order 200 000, the Green's function is the Hankel
transform of the layered-earth kernel, evaluated with the Phase 1 digital linear filters
(61-point Guptasarma and Singh J0 filter, 1e-8 on image-type kernels). The kernel is built from
the generalised reflection coefficients of the layer stack (`Rd_k`, `Ru_k`, the DC limit of the
standard layered-medium recursion); sources and observation points may sit in any layer, and the
field is carried across interfaces by amplitude continuity. The singular parts never go through
the filter. Expanded in ray paths the kernel is a sum of point images, each path weighing the
product of the transmission factors `1 + r_k` (down) or `1 - r_k` (up) of the interfaces it
crosses and of the reflection factors (`r_k` from above, `-r_k` from below, `+1` at the air)
where it turns. Every path with at most one reflection is a closed-form line source
(`LayeredSoil._closed_form_terms`): the direct or transmitted term, the air mirror and the single
reflection at every interface above or below both points reached through transmission,
`n + 1 - |o - s|` terms for the observation layer `o` and the source layer `s` of `n` layers. For
a same-layer pair these are the direct term, the air mirror, the images at the layer's own
interfaces (`-r_{k-1}` above, `r_k` below) and the transmitted single reflections at every
farther interface; for an adjacent pair the transmitted direct term `rho_s (1 + r)` (that is
`2 rho_o rho_s / (rho_o + rho_s)`), its air mirror with the same weight and the transmitted
reflections at the other interfaces. Left to the digital filter, the air mirror of the
transmitted term, a point image at the source depth itself, is one of the two error sources of
a plain N-layer kernel near sources just under an interface (accuracy paragraph below). The same
`w e^{-lambda d}` terms are subtracted from the kernel in the lambda domain from one table
(`_compiled_tables`), so the closed form and the subtraction cannot disagree, and the remainder
holds the paths with two or more reflections only: its nearest image lies at least a remainder
floor (`remainder_floors`: the smaller of the thinnest layer between and including the two
points' layers and twice the thinnest layer outside that span, since a path that bounces in an
outside layer must cross it on the way in and on the way out; for a pair in the bottom
half-space of the five-layer soil of the pole example that is 0.4 m, twice the 0.2 m third
layer, not twice the last thickness) from the observation point and it is smooth on that scale.
With equal resistivities every reflection factor vanishes and the remainder is identically
zero, so the layered kernel then reproduces the uniform closed form to roundoff, which is the
acceptance test of the split (`tests/unit/test_layered_accuracy.py`: three and four equal
layers against the uniform closed form at 1e-8 for every pair of the pole electrode at 0.5 m
and 0.25 m segmentation, including points at the wire radius, the Galerkin matrix, the 12 m
grade grid through the direct kernel and through the table, and the LF solve itself).

The remainder is integrated along the source segment with an adaptive Gauss rule
(`LayeredSoil.source_pieces`, numerical controls `n_src_gauss` = 4 points per piece,
`near_factor` = 2 and `max_pieces` = 16, module constants of `greens.py` that
`LayeredSoil.from_model` accepts as arguments): the segment is cut into
`ceil(near_factor L / D)` equal pieces, `D = sqrt(d_h^2 + max(h_floor, d_z)^2)` being a lower
bound of the distance from the observation point to the nearest remainder image (`d_h` the
horizontal distance to the segment's plan projection, `d_z` the vertical distance to its depth
range, `h_floor` the remainder floor of the layer pair). Pairs farther than `near_factor`
segment lengths keep the single four-point rule and its cost (bit for bit on the compiled path;
the numpy path sums each piece count over its own index set and can land one ulp apart); near
pairs see the nearest image at least two piece lengths away from every piece, where the
four-point rule on the smooth remainder is accurate to about 1e-9 of the total potential
coefficient (checked against 24- and 48-fold subdivided references for the pole electrode in the
five-layer soil of the pole example and against 32- and 64-fold references for 1 to 2 m segments
in thin-layer three-layer soils and in that five-layer soil; the plain four-point rule is off by
5.4e-7 on the pole electrode and by 5e-5 to 3e-3 on the long segments). `near_factor = 0` keeps
the single rule everywhere.

`segment_electrodes` cuts every conductor at the interfaces so that each segment lies in one
layer, and the Galerkin self term uses the segment's own layer resistivity. Both solver entry
points (`solve_grounding`, `solve_grounding_frequency`) pass the interfaces as `split_depths`,
and the kernels enforce the guarantee instead of assuming it: `LayeredSoil.check_segments`
refuses, before any evaluation, a segment with an interface more than `greens.INTERFACE_TOL_M`
= 1e-9 m inside its depth range (`line_potential` and `surface.build_grade_table` call it).
`segment_electrodes` cuts by the same rule in metres, so the solver never refuses its own
segmentation, even for an end point carrying a few 1e-8 m of float noise above an interface on
a long edge; an end within the tolerance of an interface is neither cut nor refused, the segment
is taken in its midpoint's layer, and an end farther than that produces a sliver segment at the
interface (a 2e-8 m sliver on a 30 m rod solves to 1e-3 of the rod placed exactly on the
interface, the segmentation error of 0.5 m pieces). So a caller that segments by hand without
`split_depths` gets a message naming the segment and the interface rather than a segment treated
as lying in its midpoint's layer. A deep rod under thin layers (SoilModel((100, 300, 50),
(0.3, 0.5)), a 0.5 to 30 m rod at 0.5 m segments) is in the tests
(`test_rod_pieces_do_not_straddle_the_0p8_m_interface`): without `split_depths` the 0.5 to
1.0 m piece straddles the 0.8 m interface, through `solve_grounding` it is cut there
(60 segments), and the kernels refuse the unsplit segmentation.
`test_every_solver_path_splits_conductors_at_the_interfaces` asserts for vertical, sloping and
horizontal conductors in three- and five-layer soils that no segment has end points in different
layers through both solvers and through `segment_electrodes(split_depths=...)`.

Accuracy near sources just under an interface. The degenerate three-layer soil with equal
resistivities (250, 250, 250 ohm m, interfaces 0.4 and 1.9 m), where the exact answer is the uniform
half-space closed form, exposes two error sources of a plain N-layer kernel on the pole electrode
of `examples/pole_ground_multilayer.toml` (ring at 0.5 m just under the 0.4 m interface, two
rods): the air mirror of the transmitted term of adjacent-layer pairs, a point image at the source
depth itself, going through the digital filter, and a single four-point Gauss rule along a 0.5 m
source segment for observation points within a segment length of it. The kernel therefore keeps
every path with at most one reflection in closed form (above), makes the source quadrature
adaptive (above), measures both the subdivision and the filter switch in remainder floors that
count the paths bouncing in a layer outside the pair's span (above), and splits the remainder's
digital filter between a 61-point filter for far pairs and the 120-point filter for near pairs:
measured on a single image `e^{-lambda d}` against `1/sqrt(r^2 + d^2)`, the 61-point Guptasarma
and Singh filter errs by 1.45e-9 d/r and the 120-point one by 1.7e-12 d/r (both flatten near
2e-9 and 3e-12 for r >= d), so a pair with r below `near_filter_ratio` = 4 times the larger of
the remainder floor and the vertical separation takes the 120-point filter at twice the cost,
which on the B.1 grid is a few percent of the pairs. Inside the remainder r is clamped at
1.3e-4 times that same scale, where the clamp's bias (the remainder is even and smooth in r on
the scale of its nearest image) balances the 120-point filter's error; only zero-radius point
sources exactly one above the other reach the clamp (regularising r at 1e-9 m instead would lose
the whole remainder to underflow, 35 % of the potential in a rho2 = 4 rho1 two-layer soil), and
they are good to a few 1e-8 of the potential.

Measured bound (`tests/unit/test_layered_accuracy.py`): with equal layers the layered kernel
reproduces the uniform closed form to roundoff (3e-16 on every potential-matrix entry and grade
value of the pole electrode at 0.5 m and 0.25 m segmentation, three and four layers). Against
the exact two-layer ray series for the same pole electrode in the lower medium of (250, 100) and
(100, 400) ohm m soils with the interface at 0.4 m (every Galerkin point, midpoint and point at
the wire radius, and the 12 m grade grid through the direct kernel and through the table):
potential-matrix entries within 4.2e-10, entries at the wire radius within 2.9e-10, grade
potentials within 1.4e-9 through either path. The two-layer top-layer line sources meet the image
series to 1e-8 with a thin 0.6 m top layer, the lower-medium series to 1e-8 for line sources seen
from below (the 61-point filter alone misses 1e-8 there), reciprocity holds to 1e-8 with the
closed-form terms, numpy and numba agree to 1e-10 on every closed-form term, and the adaptive
quadrature integrates the remainder to 1e-8 of the total potential against 24- to 64-fold
subdivided references in the five-layer soil and in thin-layer three-layer soils where the plain
four-point rule is off by 5.4e-7 to 3.1e-3. What remains is the far filter's few 1e-9 on the
remainder (which in the five-layer soil of the pole example is as large as the potential itself
for pairs in the top two layers, up to 1.3 times for first-layer pairs and 1.9 times for
second-layer pairs, so a few 1e-9 of the potential) and, for the table, the interpolation error
below 2e-8.

Reference values in the five-layer soil of the pole example (compiled kernels): the pole example
of `examples/pole_ground_multilayer.toml` (0.5 m segments) has a 60 Hz impedance of
36.528071 ohm (LF resistance 36.527990 ohm; GPR 54.8 kV at 1500 A), a touch maximum of
50959.02 V and a step maximum of 9840.68 V. The IEEE 80 B.1 grid in the same soil (770 segments
at 2 m, 0.5 m deep in the 0.25 m second layer, 1908 A, 71 x 71 grade grid with 1 m strides) has
a resistance of 0.752230 ohm, a touch maximum of 567.34 V, a touch voltage of 190.850 V at the
centre crossing (35, 35), a step maximum of 196.467 V (tied between mirror-image locations) and
a step of 28.547 V at (0, 7); the grade potential above the conductor at (69, 0) is 936.320 V at
1-, 8- and 32-fold subdivision of the 2 m segments, so the adaptive source quadrature has
converged there.

Cost: the B.1 LF solve (770 segments, five layers, compiled, 16-thread machine) takes 9.0 to
9.5 s, including the pieces of the adaptive quadrature, the near filter and the three
transmitted closed-form exponentials per abscissa that the subtraction carries; the same-layer
bracket derives some of its exponentials from others through exact identities,
`e_b = e2_s / e_t` and the like, which fall back to direct exponentials when the divisor is below
`kernels.EXP_RATIO_FLOOR` = 1e-290: a subnormal divisor has a few significant bits and the
quotient of two subnormals is off by up to tens of percent while `e_b` itself is O(1) for points
near the bottom of a layer a hundred times thicker than the one below it, which without the
floor would cost 1.2e-6 of the potential 5 mm above the 5 m interface of a (100, 1000, 10) ohm m
soil with a 1 cm second layer. The 71 x 71 surface grid takes about 0.7 s through the table and
77 s through the direct kernel.

Checks (`tests/unit/test_layered_greens.py`, `tests/unit/test_layered_accuracy.py`): two-layer
top-layer points against the image series (1e-7, line sources 1e-8), observation below the
interface against the lower-medium image series `rho1 (1+K)/(4 pi) sum K^n [...]` (1e-7, line
sources 1e-8), uniform limit with four equal layers in any layer (1e-8) and with the pole
electrode in three and four equal layers (1e-8 on every pair, the Galerkin matrix, the grade
grid through both paths and the LF solve), the exact two-layer ray series for sources in the
lower medium (1e-8), the remainder's decay at large lambda (no path with fewer than two
reflections left: at lambda = 10 / h_min every remainder value is below 10 exp(-lambda floor)
while the unsubtracted kernel is large), the closed-form term count n + 1 - |o - s| and the
reciprocity of the weights, the adaptive quadrature against subdivided references with far
pairs equal to the single rule (bit for bit compiled, to two ulp in numpy), the two-filter
switch (continuity at the switch radius, the clamp's bias, zero-radius point sources one above
the other), reciprocity across three and five layers (1e-8), potential and normal-current
continuity at both interfaces, a rod crossing an interface (equals the uniform solve when the
layers agree, bracketed by the uniform rods otherwise), a small grid with a rod in the invented
five-layer soil of the pole example in both the LF and the frequency-domain modes, the
interface-split guarantee of every solver path, the cut rule in metres against the kernel check
(an end point 2e-8 m above an interface on a 30 m rod and on a 100 m sloping edge solves through
both entry points, a 5e-10 m one is neither cut nor refused) and the same-layer remainder
identities with subnormal divisors against the shortcut-free remainder (1e-9 on point and line
potentials, numpy and numba, in the thin-under-thick soils above).

The five-layer soil of `examples/pole_ground_multilayer.toml` used in these checks is invented
for demonstration and testing (100, 400, 1200, 350 and 30 ohm m, layers 0.4, 0.25, 0.2 and 6 m
thick): two thin resistive layers near the surface, contrasts of 3:1 or more between adjacent
layers, a thick fourth layer and a conductive basement. It was not measured at any site.

The image series is the default for one- and two-layer soils with electrodes in the top layer,
unless a two-layer series would run beyond order 200 000.

## Compiled kernels (`engine.grounding.kernels`)

Both Green's functions have a compiled path (numba, installed through the `fast` extra:
`uv sync --extra dev --extra fast`). `kernels.py` transliterates the numpy expressions into
explicit loops, compiled once per machine (`cache=True`, machine code kept in `__pycache__`
next to the module, 2 to 4 s on the first call) and run in parallel over the observation points.
The arithmetic is kept in the numpy order, so the compiled path reproduces the numpy path to
roundoff: `tests/unit/test_greens_fast.py` requires 1e-10 relative agreement for point and line
sources of the image series (105 image orders, |K| = 0.6) and of the five-layer kernel with
observation points and segments in every layer, and for a ring-plus-rod solve across backends.
The numpy path is the reference and the fallback: without numba the same results come from the
numpy path, only more slowly.

Backend selection: `greens.set_backend("auto" | "numpy" | "numba")`, the environment variable
`EMITOOL_GREENS_BACKEND` (read at import), or `backend=` on a single `point_potential` /
`line_potential` call. `auto` (default) picks numba when it is installed. Every grounding result
summary records `soil.kernel_backend`.

Cost (16-thread machine): the IEEE 80 B.1 grid at 2 m (770 segments) in a two-layer soil of the
|K| = 0.6 class takes 2.0 s for the full LF solve (numpy 58.9 s), and in the five-layer soil of
the pole example 9.0 to 9.5 s (numpy 190 s). The matrix cost scales with the square of the
segment count: networks of 500 to 2000 segments run in seconds to a minute. Surface grids
through the layered kernel cost about 1.7 microseconds per observation point, segment and Gauss
point (the 71 x 71 B.1 surface grid with its two stride grids takes 77 s on top of the 9 s
solve); grade-level grids go through the tabulated remainder of the Fields section
(`kernels.layered_line_grade`, under 1 s for the same grids) and the direct kernel serves points
below grade and is the reference (`method="direct"`).

## Running

```
uv run emitool run examples/ieee80_b1_grid.toml --out runs
uv run emitool sweep examples/ieee80_b1_grid.toml analysis.max_segment_m 3.5,2,1
uv run emitool run examples/pole_ground_multilayer.toml --out runs --report
```

`analysis.mode = "lf_grounding"` for the equipotential solve, `"freq_grounding"` for the
longitudinal-impedance solve (one injection point, `[frequency]` used). Set
`EMITOOL_GREENS_BACKEND=numpy` to force the reference kernels (for example to reproduce a run on a
machine without numba) and `EMITOOL_SURFACE_METHOD=direct` to send surface grids in layered soils
through the full layered kernel instead of the grade-level table. Surface grids come from
`[[observation]] along = "surface_grid"`; criteria from `[criteria]` (clearing time, body mass,
surface layer). Results: `result.nc` with segment leakage, node potentials (frequency mode) and the
potential / touch / step grids, `result.json`, `provenance.json`.
