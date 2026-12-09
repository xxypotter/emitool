# KMZ / KML import: ROW case generation (Phase 7) and grounding sites (item G)

Module `emitool.io.kmz`; commands `kmz-list`, `kmz-to-case` and `kmz-to-grounding`. This is the
geometry front end: real route geometry from Google Earth files becomes a case file that the
inductive LEF engine (and the fault current distribution) runs as it is, and substation or
pole-ground drawings become grounding cases (last section).

## What it reads

`read_kmz(path)` opens a `.kmz` archive (the `doc.kml` inside, or the first `.kml`) or a plain
`.kml` and returns `Placemark` records: name, kind (`point`, `line`, `polygon`), the coordinate
parts (longitude, latitude, altitude), the folder path and the description. Multi-geometries are
flattened to the dominant kind. Only `.kmz` and `.kml` suffixes are accepted; nothing else is
opened, so the boundary stated in the README holds for this reader.

`kmz-list FILE` prints the inventory with projected lengths; `--json` gives the rows with lon/lat
extents. `find_placemark(placemarks, name)` resolves an exact name, then a unique
case-insensitive substring of the name or folder path; `find_placemarks(placemarks, regex)`
returns every match.

## Projection

`local_projection(lonlat)` returns UTM on WGS84 (zone from the data centroid, EPSG 326xx / 327xx)
through `pyproj` when it is installed (dev extra), otherwise an equirectangular plane about the
centroid with the mean Earth radius 6371.0088 km (within about 0.2 % of the ellipsoid at
mid-latitudes over tens of kilometres; use UTM for project work). `--projection` picks `auto`,
`utm` or `equirectangular`.

With `--origin auto` (the default) `kmz-to-case` makes a point placemark named `Origin` the local
(0, 0) when the file has one, so cases generated from the pipeline file and from several circuit
files that carry the same pin share one frame; without such a pin it behaves as `--origin none`,
which keeps raw UTM eastings and northings. `--origin NAME` uses another point placemark. The
frame is written into `meta.description` and reported in the command output.

## Cross-sections and lateral offsets

A cross-section TOML holds `[[conductors]]` entries with the usual conductor fields (`name`,
`kind`, `radius_m`, `gmr_m`, `material`, optionally `coating`) plus `lateral_m` and `height_m`.
Positive `lateral_m` is to the left of the centreline's direction of travel (its vertex order,
for example from source to load); `height_m` is above grade. `offset_polyline` builds the
parallel polyline with mitred corners (miter limit 4). Sag and height variation along the line are
not modelled; the engine sees average heights, as is usual in right-of-way studies.

## Structures to spans

`--towers vertices` treats every vertex of the faulted circuit's centreline as a structure (for
centrelines drawn with one vertex per structure); `--towers REGEX` takes the point placemarks
whose names match. Structures are projected onto the faulted phase polyline (`chainage_of_points`),
sorted, and their differences become `fault_ladder.span_lengths_m`; the first structure's chainage
becomes `fault_ladder.origin_chainage_m`. `--fault-tower N` sets the faulted intermediate tower
(1-based) when the template's index does not exist on the real line. A template with
`tower_resistances_ohm` must have one value per intermediate tower.

## Template

`--template` is a project case file. Everything but `conductors` is copied: `soil`, `frequency`,
`energization`, `terminations`, `fault_ladder`, `analysis`, `observation`, `criteria`. The
template's pipe conductor supplies the pipe data (radius, gmr, material, coating) and, through its
inline geometry, the depth (`--depth-m` overrides). Energization currents and the faulted phase must
name conductors that exist in the cross-sections; validation reports anything else. Nothing is
defaulted: an engineering value missing from the template or the cross-section stops the command.

## Output

`--out case.toml` plus one `x,y,z` CSV sidecar per conductor next to it (`case_pipe.csv`,
`case_phase_a.csv`, ...). The command validates the case through the schema and the engine
conversion and exits 1 with the errors if it does not load. `--json` returns the frame, the pipe
and circuit lengths, the structure chainages and span lengths, the sidecar names and the
validation result.

## Example

```bash
uv run emitool kmz-list examples/row_demo.kml
uv run emitool kmz-to-case examples/row_demo.kml --template examples/fault_ladder_demo.toml --pipe "P1 Demo 24in" --line "C1 Demo 345 kV" --cross-section examples/row_cross_section_demo.toml --towers vertices --fault-tower 3 --out runs/row_demo/case.toml
uv run emitool run runs/row_demo/case.toml --out runs --report
```

Several circuits: repeat `--line NAME --cross-section FILE` pairs in the same order; conductor
names must be distinct across all cross-sections and the pipe.

## Limits and open items (ROW side)

- One pipeline per case (the LEF engine models one pipe); several pipelines are several cases.
- Multi-part line strings are refused for the pipe and the circuits; split them in Google Earth.
- Pipeline parameter tables (Excel) are not read yet; a documented workbook layout is needed first.
- Large files: a KMZ with several thousand placemarks takes several seconds to list (the XML parse
  dominates).

Tests: `tests/unit/test_kmz.py` (reader, geodesy of the projection against the degree lengths,
offset geometry, two end-to-end case generations through the CLI including the vertex and Origin
conventions and a two-circuit corridor).

## Grounding import: substations and pole grounds (item G, `kmz-to-grounding`)

`build_grounding_case(template, placemarks, out_path, ...)` and the `kmz-to-grounding` command
are the substation and pole-ground side of the front end. They turn the placemarks of a site KMZ
into `ground_electrode` conductors of a case that runs in `lf_grounding` or `freq_grounding` as
it is. For example, a substation may be drawn with a fence or site polygon, the grid bars as
individual line placemarks (`Main grid Bar u1`, `Bar v3`) and an `Origin` pin, and a pole ground
as one point per rod.

### Elements and selectors

| option | placemark kind | element | geometry |
| --- | --- | --- | --- |
| `--ring NAME` (repeatable) | polygon | closed buried ring | the outer boundary at the burial depth, first vertex repeated |
| `--bars SELECTOR` | line | buried bar per match | the vertices at the burial depth (altitudes ignored) |
| `--rods SELECTOR` | point | vertical rod per match | from the burial depth down by the rod length |
| `--mesh NAME --spacing-x M --spacing-y M` | polygon | generated mesh | axis-aligned bars clipped to the polygon plus its perimeter ring |

A selector is an exact placemark name, else every placemark of the right kind whose name or
folder path contains it (case-insensitive: `--bars Bar` takes every bar); with `--match` the
selectors are regular expressions searched in the name (`--bars "^(Main grid )?Bar [uv]\d+$"`).
A selector that matches nothing stops the command with the kind it looked for. Element names
are the slugs of the placemark names (`Main grid Bar u1` becomes `main_grid_bar_u1`); two
placemarks with the same slug are refused. Mesh pieces are `<slug>_x01`, `<slug>_y03` and so
on (`_x05_2` for the second piece of a line that a concave polygon cuts twice) and the perimeter
is `<slug>_perimeter`; a polygon cannot be both a ring and the mesh polygon.

### Mesh generation

Lines sit at `x_min + k spacing_x` and `y_min + k spacing_y` (k = 1, 2, ...) strictly inside the
polygon's bounding box, measured from its minimum corner; the box edges belong to the perimeter.
A line closer to the far edge than the node detection tolerance (at least 1e-6 m) is dropped, so
a 42 m yard drawn at centimetre precision with a 7 m spacing gets five lines and no sixth one a
few millimetres inside its perimeter. Each line is clipped by exact segment-polygon intersection
(`clip_axis_line`: half-open rule on the edge coordinates, even-odd pairing of the crossings), so
bars stop at the boundary of a concave polygon and a line through a reflex vertex produces one
piece per inside interval; vertex coordinates within the node detection tolerance (at least
1e-6 m) of a line count as on it, so an edge drawn along a grid line does not turn into a crossing
after the projection round trip and a reflex corner drawn a few millimetres off a grid line stops
the bar at that corner instead of running it the full length alongside the collinear edge. The
pieces, the perimeter, explicit bars and rods are separate conductors; the engine's node detection
(`analysis.junction_tolerance_m`, `connect_crossings`) joins them where they meet: bar ends on the
perimeter (T junctions), bars crossing each other (X crossings), rod tops on a bar or at a vertex.
A case with more than one element and a tolerance of 0 is therefore refused in `freq_grounding`
(the pieces would float and the injection would see only its own conductor) and only noted in
`lf_grounding`, where every conductor is equipotential; the shipped
`examples/pole_ground_multilayer.toml` has no tolerance, so pass `--junction-tol-m` with it.
A 70 m square with a 7 m mesh reproduces the IEEE 80 B.1 grid exactly: the same 770 segments and
resistance as the `geometry_grid` case of `examples/ieee80_b1_grid.toml`, and the same segment set
as 22 explicit bar lines (`tests/unit/test_kmz_grounding.py`).

### Electrode data, template, output

Nothing is defaulted. Depth below grade, radius and material of bars, rings and mesh come from
the template's horizontal `ground_electrode` conductor (a `geometry_grid`, or inline geometry
at one depth); rod length, rod radius and rod material from its vertical one (inline geometry
with one x, y); `--depth-m`, `--radius-m`, `--gmr-m`, `--rod-length-m`, `--rod-radius-m` override.
Rod tops sit at the burial depth. The gmr is a schema field only (the grounding solvers use the
radius): it follows the template conductor, or equals the radius when `--radius-m` is given without
`--gmr-m`. A missing value names the option that supplies it; several template electrodes of one
kind must agree on depth, radius, gmr and material (rod length and top depth for the vertical
ones). The template supplies the soil, the `[energization]` injection (its `conductor` must be a
generated element, or `--inject NAME` renames it; a placemark name is accepted and slugged), the
analysis mode and settings (`--junction-tol-m` overrides the tolerance), the criteria and the
`surface_grid` observation; with `--margin-m M` the observation bounds become the mesh polygon's
(else the first ring's) bounding box plus the margin, spacing and stride kept. Elements with a
vertex outside a surface grid (lead bars and rods beyond the yard, say) are listed in a note,
since touch and step voltages there are not assessed; widen the margin or the bounds.

With an `Origin` pin the projection is centred on the pin (UTM zone or equirectangular plane)
and the pin is the local (0, 0), so every file of a site shares the frame exactly; `--origin`
behaves as in `kmz-to-case` and the frame and the pin are written into `meta.description`.
Output: the case TOML and one `x,y,z` CSV sidecar per element next to it (micrometre precision);
`--inline` writes two-vertex elements (rods, mesh bars) as inline geometry so a large mesh does
not produce one file per bar. The case is validated through the schema and the engine conversion.
`--json` returns the frame, the electrode data with their sources, the element inventory (name,
kind, placemark, length, vertices), per-kind counts and lengths, the mesh statistics (lines, bars,
lengths, area, bounding box), the injection, the observation source, the effective junction
tolerance, the sidecar names and the validation result.

```bash
uv run emitool kmz-list examples/substation_demo.kml
uv run emitool kmz-to-grounding examples/substation_demo.kml --template examples/substation_demo_grounding.toml --mesh Yard --spacing-x 7 --spacing-y 7 --bars Lead --rods Rod --inject yard_perimeter --margin-m 12 --out runs/substation_demo/case.toml
uv run emitool run runs/substation_demo/case.toml --out runs --report
```

`examples/substation_demo.kml` is a synthetic site (a 42 m x 28 m yard, a fence 3 m outside it,
two lead bars to pads, three rods, an Origin pin); `examples/substation_demo_grounding.toml`
reuses the soil, current and criteria of the IEEE 80 B.1 example and carries the electrode data.
Its injection names the carrier bar so that the template passes `emitool validate` on its own; the
command moves it to the mesh perimeter with `--inject yard_perimeter`. The 12 m margin puts the
lead rods, 8 m and 10 m outside the yard, inside the surface grid.

### Conventions and limits (grounding side)

- A fence or site polygon is modelled only when listed with `--ring`; the mesh polygon's
  perimeter is always part of the mesh. Listed polygons are not used otherwise.
- Line placemarks always become horizontal bars at the burial depth; a line never becomes a rod
  and altitudes in the KML are ignored. Rods come from point placemarks only, one per placemark.
- Polygons must be closed (last vertex equal to the first, as KML requires) and have at least
  three distinct vertices; multi-part polygons and lines are refused (split them in Google Earth).
  Polygons with inner boundaries (holes) are read (`kmz-list --json` reports `holes`) but refused
  as rings or mesh polygons, since the generators use the outer boundary and would fill the hole;
  draw the area as several polygons without holes.
- The `Origin` pin is the frame origin, never an electrode: a rods selector that matches it (a
  regex such as `.`, or a substring of the document name) leaves it out with a note, and a selector
  that matches only the pin is refused; with `--origin none` it is an ordinary point.
- `--spacing-x` and `--spacing-y` belong to `--mesh`; given without a mesh polygon they are refused.
- The mesh is axis-aligned in the local frame (UTM or the equirectangular plane); a rotated grid
  needs a rotated frame and is not offered.
- Bars within the node detection tolerance of each other or of the perimeter other than at their
  ends are the drawing's responsibility; the builder does not merge overlapping conductors (the
  generated mesh itself never overlaps a perimeter edge, see the snap above).
- Template conductors with `geometry_file` sidecars or sloped geometry are not inspected for
  electrode data; give the values explicitly.

Tests: `tests/unit/test_kmz_grounding.py` (exact clipping on square, L and U shapes, the mesh of
an L shape against hand-computed lengths with every segment inside the polygon, the IEEE 80 B.1
grid from explicit bars and from the mesh against the `geometry_grid` case to 1e-6, rods from
points with the template rod data and node detection at two tolerances, both grounding modes end
to end through the CLI, the Origin frame in UTM and the equirectangular fallback, the error
messages, the shipped example); `tests/benchmark/test_kmz_grounding_benchmarks.py` (the KML mesh
B.1 grid in the IEEE80-X resistance and touch band).
