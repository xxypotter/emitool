"""Item G acceptance: KMZ/KML import for the grounding modes (the substation and pole-ground side
of the KMZ front end): polygons to closed buried rings, line placemarks to buried bars,
point placemarks to vertical rods, an axis-aligned mesh generated inside a polygon (clipped by
exact segment-polygon intersection, concave polygons allowed), electrode data from the template,
injection and surface grid carried over or generated, CSV sidecars, validation and end-to-end runs.

Anchors: the IEEE 80 B.1 grid of examples/ieee80_b1_grid.toml (same segments and resistance to
1e-6 from explicit bar lines and from the generated mesh), hand-computed bar lengths inside an
L-shaped polygon, node detection of rods sitting on bars, exact planar round trips through the
Origin frame in UTM and in the equirectangular fallback.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from typer.testing import CliRunner

from emitool.cli.main import app
from emitool.engine.grounding import mom
from emitool.io import kmz, loader

PIN = (-95.3700, 29.7600)  # the Origin pin: local (0, 0) of every synthetic site below

SQUARE = np.array([[0.0, 0.0], [70.0, 0.0], [70.0, 70.0], [0.0, 70.0], [0.0, 0.0]])
L_SHAPE = np.array([[0.0, 0.0], [70.0, 0.0], [70.0, 30.0], [30.0, 30.0], [30.0, 70.0], [0.0, 70.0], [0.0, 0.0]])
U_SHAPE = np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 30.0], [20.0, 30.0], [20.0, 10.0], [10.0, 10.0], [10.0, 30.0], [0.0, 30.0], [0.0, 0.0]])


def _proj(method: str = "utm") -> kmz.LocalProjection:
    """The projection the builder uses with an Origin pin: centred on the pin, pin at (0, 0)."""
    return kmz.local_projection(np.array([PIN]), method).with_origin(PIN)


def _coords(xy, proj) -> str:
    ll = proj.to_lonlat(np.atleast_2d(xy))
    return " ".join(f"{lon:.12f},{lat:.12f},0" for lon, lat in ll)


def _kml(elements, proj, origin: bool = True, close_polygons: bool = True) -> str:
    """``elements``: (name, kind, xy) with kind polygon | line | point in local metres."""
    parts = ['<?xml version="1.0" encoding="UTF-8"?>', '<kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>site</name>']
    if origin:
        parts.append(f"<Placemark><name>Origin</name><Point><coordinates>{PIN[0]:.12f},{PIN[1]:.12f},0</coordinates></Point></Placemark>")
    for name, kind, xy in elements:
        xy = np.atleast_2d(np.asarray(xy, dtype=float))
        if kind == "polygon":
            ring = xy if close_polygons else xy[:-1]
            parts.append(f"<Placemark><name>{name}</name><Polygon><outerBoundaryIs><LinearRing><coordinates>{_coords(ring, proj)}</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark>")
        elif kind == "line":
            parts.append(f"<Placemark><name>{name}</name><LineString><coordinates>{_coords(xy, proj)}</coordinates></LineString></Placemark>")
        else:
            parts.append(f"<Placemark><name>{name}</name><Point><coordinates>{_coords(xy, proj)}</coordinates></Point></Placemark>")
    parts.append("</Document></kml>")
    return "".join(parts)


def _b1_bars() -> list:
    out = []
    for k in range(11):
        x = 7.0 * k
        out.append((f"Main grid Bar u{k + 1}", "line", [[x, 0.0], [x, 70.0]]))
    for k in range(11):
        y = 7.0 * k
        out.append((f"Bar v{k + 1}", "line", [[0.0, y], [70.0, y]]))
    return out


def _write(tmp_path, name: str, text: str):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def _invoke(args):
    return CliRunner().invoke(app, args)


def _run_json(case_path, out_dir):
    r = _invoke(["run", str(case_path), "--out", str(out_dir), "--json"])
    assert r.exit_code == 0, r.output
    return json.loads(r.output)


def _segments(case_path, max_segment_m: float, junction_tol_m: float = 0.0):
    eng = loader.to_engine(loader.load_case(case_path))
    electrodes = [mom.Electrode(c.name, c.geometry, c.radius_m, c.material.sigma_c_s_per_m, c.material.mu_r) for c in eng.conductors]
    return eng, electrodes, mom.segment_electrodes(electrodes, max_segment_m, junction_tol_m=junction_tol_m)


def _sorted_segments(seg) -> np.ndarray:
    """Segments as sorted (low end, high end) rows, rounded to 0.1 mm so the order is well defined."""
    ab = np.round(np.hstack([np.minimum(seg.a, seg.b), np.maximum(seg.a, seg.b)]), 4)
    return ab[np.lexsort(ab.T[::-1])]


# --------------------------------------------------------------------------------------
# Planar helpers: exact clipping of axis lines by a polygon, point in polygon
# --------------------------------------------------------------------------------------
def test_clip_axis_line_exact_and_concave():
    # square: an interior line spans the full width, a line on the boundary gives nothing new
    assert kmz.clip_axis_line(SQUARE, 0, 35.0) == [(0.0, 70.0)]
    assert kmz.clip_axis_line(SQUARE, 1, 7.0) == [(0.0, 70.0)]
    # L shape: lines through the reflex corner stop exactly at the boundary (x = 30 and y = 30 are
    # vertex coordinates; the intersection must be exact, not within a tolerance)
    assert kmz.clip_axis_line(L_SHAPE, 0, 30.0) == [(0.0, 30.0)]
    assert kmz.clip_axis_line(L_SHAPE, 1, 30.0) == [(0.0, 30.0)]
    assert kmz.clip_axis_line(L_SHAPE, 0, 10.0) == [(0.0, 70.0)]
    assert kmz.clip_axis_line(L_SHAPE, 0, 40.0) == [(0.0, 30.0)]
    # U shape: one line, two pieces (even-odd rule)
    assert kmz.clip_axis_line(U_SHAPE, 1, 20.0) == [(0.0, 10.0), (20.0, 30.0)]
    assert kmz.clip_axis_line(U_SHAPE, 1, 5.0) == [(0.0, 30.0)]
    # outside the polygon: nothing
    assert kmz.clip_axis_line(SQUARE, 0, 80.0) == []
    # point in polygon with tolerance: inside, on an edge, on a vertex, outside
    assert kmz.point_in_polygon([35.0, 35.0], SQUARE)
    assert kmz.point_in_polygon([0.0, 35.0], SQUARE, tol=1e-9)
    assert kmz.point_in_polygon([70.0, 70.0], SQUARE, tol=1e-9)
    assert not kmz.point_in_polygon([50.0, 50.0], L_SHAPE)
    assert not kmz.point_in_polygon([-1e-3, 35.0], SQUARE, tol=1e-6)
    assert kmz.polygon_area(SQUARE) == pytest.approx(4900.0) and kmz.polygon_area(L_SHAPE) == pytest.approx(4900.0 - 1600.0)


def test_mesh_in_polygon_square_and_l_shape():
    m = kmz.mesh_in_polygon(SQUARE, 7.0, 7.0)
    assert m["n_lines_x"] == 9 and m["n_lines_y"] == 9 and len(m["bars"]) == 18
    assert m["bars_length_m"] == pytest.approx(18 * 70.0) and m["perimeter_length_m"] == pytest.approx(280.0)
    assert m["total_length_m"] == pytest.approx(1540.0)  # the IEEE 80 B.1 grid length
    xs = sorted({float(b[0][0]) for b in m["bars"] if b[0][0] == b[1][0]})
    assert xs == pytest.approx([7.0 * k for k in range(1, 10)])
    # L shape at 10 m: x lines 10, 20 (70 m), 30 to 60 (30 m); y lines the same by symmetry
    ml = kmz.mesh_in_polygon(L_SHAPE, 10.0, 10.0)
    assert ml["n_lines_x"] == 6 and ml["n_lines_y"] == 6 and len(ml["bars"]) == 12
    assert ml["bars_length_m"] == pytest.approx(2 * (70.0 + 70.0 + 30.0 + 30.0 + 30.0 + 30.0))
    assert ml["perimeter_length_m"] == pytest.approx(280.0) and ml["total_length_m"] == pytest.approx(800.0)
    for p0, p1 in ml["bars"]:
        for q in (p0, p1, 0.5 * (np.asarray(p0) + np.asarray(p1))):
            assert kmz.point_in_polygon(q, L_SHAPE, tol=1e-6)
    # U shape: the y = 20 line gives two bars
    mu = kmz.mesh_in_polygon(U_SHAPE, 10.0, 10.0)
    y20 = [b for b in mu["bars"] if b[0][1] == 20.0 and b[1][1] == 20.0]
    assert len(y20) == 2
    with pytest.raises(ValueError, match="spacing"):
        kmz.mesh_in_polygon(SQUARE, 0.0, 7.0)
    with pytest.raises(ValueError, match="closed"):
        kmz.mesh_in_polygon(SQUARE[:-1], 7.0, 7.0)


# --------------------------------------------------------------------------------------
# (a) explicit bar lines reproduce the IEEE 80 B.1 grid; (b) the generated mesh is the same set
# --------------------------------------------------------------------------------------
@pytest.fixture
def b1_site(tmp_path):
    proj = _proj("utm")
    elements = [("Site", "polygon", SQUARE)] + _b1_bars()
    return _write(tmp_path, "b1.kml", _kml(elements, proj))


def test_b1_bars_reproduce_geometry_grid_case(b1_site, examples_dir, tmp_path):
    template = examples_dir / "ieee80_b1_grid.toml"
    out = tmp_path / "b1_bars.toml"
    # the template injection names its geometry_grid conductor, which is not a generated element
    r = _invoke(["kmz-to-grounding", str(b1_site), "--template", str(template), "--bars", "Bar", "--out", str(out)])
    assert r.exit_code == 1 and "injection" in r.output and "--inject" in r.output
    r = _invoke(["kmz-to-grounding", str(b1_site), "--template", str(template), "--bars", "Bar", "--inject", "Main grid Bar u1", "--out", str(out), "--json"])
    assert r.exit_code == 0, r.output
    info = json.loads(r.output)
    assert info["validated"] is True and info["origin"]["placemark"].endswith("Origin")
    assert info["inventory"]["bars"]["count"] == 22 and info["inventory"]["bars"]["length_m"] == pytest.approx(1540.0, abs=1e-6)
    assert info["electrode"]["depth_m"] == 0.5 and info["electrode"]["radius_m"] == 0.005
    assert info["injection"]["conductor"] == "main_grid_bar_u1" and info["injection"]["at"] == "start"
    assert len(info["sidecars"]) == 22 and all((tmp_path / s).exists() for s in info["sidecars"])
    # the bars sit where the planar layout put them (UTM round trip through the Origin pin)
    eng, electrodes, seg = _segments(out, 2.0)
    names = {c.name: c for c in eng.conductors}
    assert np.allclose(names["main_grid_bar_u1"].geometry.points_m, [[0.0, 0.0, -0.5], [0.0, 70.0, -0.5]], atol=1e-6)
    assert np.allclose(names["bar_v11"].geometry.points_m, [[0.0, 70.0, -0.5], [70.0, 70.0, -0.5]], atol=1e-6)
    # same segments and the same resistance as the geometry_grid case, to 1e-6
    ref = _run_json(template, tmp_path / "runs_ref")
    gen = _run_json(out, tmp_path / "runs_gen")
    assert gen["kind"] == "lf_grounding" and gen["n_segments"] == ref["n_segments"] == 770
    assert gen["total_length_m"] == pytest.approx(ref["total_length_m"], rel=1e-9)
    assert gen["resistance_ohm"] == pytest.approx(ref["resistance_ohm"], rel=1e-6)
    assert gen["gpr_v"] == pytest.approx(ref["gpr_v"], rel=1e-6)
    # the template surface grid and criteria came through
    assert gen["grids"][0]["x_max_m"] == 70.0 and gen["grids"][0]["touch_max_v"] == pytest.approx(ref["grids"][0]["touch_max_v"], rel=1e-6)
    assert {c["name"] for c in gen["criteria"]} == {c["name"] for c in ref["criteria"]}


def test_b1_mesh_matches_explicit_bars(b1_site, examples_dir, tmp_path):
    template = examples_dir / "ieee80_b1_grid.toml"
    bars = tmp_path / "bars.toml"
    mesh = tmp_path / "mesh.toml"
    r = _invoke(["kmz-to-grounding", str(b1_site), "--template", str(template), "--bars", r"^(Main grid )?Bar [uv]\d+$", "--match", "--inject", "bar_v1", "--out", str(bars), "--json"])
    assert r.exit_code == 0, r.output
    r = _invoke(["kmz-to-grounding", str(b1_site), "--template", str(template), "--mesh", "Site", "--spacing-x", "7", "--spacing-y", "7", "--inject", "site_perimeter", "--out", str(mesh), "--json"])
    assert r.exit_code == 0, r.output
    info = json.loads(r.output)
    m = info["mesh"]
    assert m["polygon"].endswith("Site") and m["n_lines_x"] == 9 and m["n_lines_y"] == 9 and m["n_bars"] == 18
    assert m["area_m2"] == pytest.approx(4900.0, rel=1e-6) and m["total_length_m"] == pytest.approx(1540.0, abs=1e-5)
    assert info["inventory"]["mesh"]["count"] == 19  # 18 bars and the perimeter ring
    # the perimeter is one closed polyline through the four corners
    eng = loader.to_engine(loader.load_case(mesh))
    per = next(c for c in eng.conductors if c.name == "site_perimeter").geometry
    assert per.n_points == 5 and np.allclose(per.points_m[0], per.points_m[-1]) and per.length_m == pytest.approx(280.0, abs=1e-6)
    # identical segment set (lengths and crossings) as the 22 explicit lines
    _, _, seg_bars = _segments(bars, 2.0)
    _, _, seg_mesh = _segments(mesh, 2.0)
    assert seg_bars.n == seg_mesh.n == 770
    assert np.allclose(_sorted_segments(seg_bars), _sorted_segments(seg_mesh), atol=1e-6)
    # and with node detection on, both split at the same 81 interior crossings
    _, _, nb = _segments(bars, 2.0, junction_tol_m=0.01)
    _, _, nm = _segments(mesh, 2.0, junction_tol_m=0.01)
    assert nb.n == nm.n == 880 and nb.n_nodes == nm.n_nodes
    assert np.allclose(_sorted_segments(nb), _sorted_segments(nm), atol=1e-6)


# --------------------------------------------------------------------------------------
# (c) concave polygon: bars stop at the boundary; (d) rods on bars connect by node detection
# --------------------------------------------------------------------------------------
def test_l_shape_mesh_case(examples_dir, tmp_path):
    proj = _proj("utm")
    site = _write(tmp_path, "l.kml", _kml([("Yard L", "polygon", L_SHAPE)], proj))
    out = tmp_path / "l_case.toml"
    r = _invoke(["kmz-to-grounding", str(site), "--template", str(examples_dir / "ieee80_b1_grid.toml"), "--mesh", "Yard L", "--spacing-x", "10", "--spacing-y", "10", "--inject", "yard_l_perimeter", "--margin-m", "5", "--out", str(out), "--json"])
    assert r.exit_code == 0, r.output
    info = json.loads(r.output)
    assert info["mesh"]["n_bars"] == 12 and info["mesh"]["total_length_m"] == pytest.approx(800.0, abs=1e-5)
    assert info["mesh"]["bars_length_m"] == pytest.approx(520.0, abs=1e-5) and info["mesh"]["perimeter_length_m"] == pytest.approx(280.0, abs=1e-5)
    eng = loader.to_engine(loader.load_case(out))
    total = 0.0
    for c in eng.conductors:
        total += c.geometry.length_m
        assert np.allclose(c.geometry.points_m[:, 2], -0.5)
        for p in c.geometry.points_m:
            assert kmz.point_in_polygon(p[:2], L_SHAPE, tol=1e-6)
        mids = 0.5 * (c.geometry.points_m[:-1] + c.geometry.points_m[1:])
        for p in mids:
            assert kmz.point_in_polygon(p[:2], L_SHAPE, tol=1e-6)
    assert total == pytest.approx(800.0, abs=1e-5)
    ring = next(c for c in eng.conductors if c.name == "yard_l_perimeter")
    assert np.allclose(ring.geometry.points_m[0], ring.geometry.points_m[-1]) and ring.geometry.n_points == 7
    # the surface grid came from the polygon bounds plus the margin, spacing and stride from the template
    g = eng.extras["surface_grids"][0]
    assert (g["x_min_m"], g["x_max_m"], g["y_min_m"], g["y_max_m"]) == pytest.approx((-5.0, 75.0, -5.0, 75.0), abs=1e-6)
    assert g["spacing_m"] == 1.0 and g["stride_m"] == 1.0 and info["observation"]["source"] == "polygon bounds plus margin"


@pytest.fixture
def pole_template(examples_dir, tmp_path):
    text = (examples_dir / "pole_ground_multilayer.toml").read_text(encoding="utf-8").replace("max_segment_m = 0.5", "max_segment_m = 1.0")
    return _write(tmp_path, "pole_template.toml", text)


def _small_site(tmp_path, proj, name="small.kml"):
    square = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0], [0.0, 0.0]])
    elements = [
        ("Pad", "polygon", square),
        ("Rod on bar", "point", [[10.0, 5.0]]),  # interior of the x = 10 mesh bar
        ("Rod corner", "point", [[0.0, 0.0]]),  # a perimeter vertex
        ("Rod near bar", "point", [[10.3, 15.0]]),  # 0.3 m off the x = 10 bar
    ]
    return _write(tmp_path, name, _kml(elements, proj))


def _rod_top_connected(seg, electrodes, rod_name: str) -> bool:
    idx = next(k for k, e in enumerate(electrodes) if e.name == rod_name)
    rod_segments = np.where(seg.electrode == idx)[0]
    top = seg.node_a[rod_segments[0]]
    others = np.where(seg.electrode != idx)[0]
    return bool(np.any(seg.node_a[others] == top) or np.any(seg.node_b[others] == top))


def test_rods_from_points_and_node_detection(pole_template, tmp_path):
    site = _small_site(tmp_path, _proj("utm"))
    base = ["kmz-to-grounding", str(site), "--template", str(pole_template), "--mesh", "Pad", "--spacing-x", "10", "--spacing-y", "10", "--rods", "Rod", "--inject", "pad_perimeter"]
    out = tmp_path / "rods.toml"
    r = _invoke(base + ["--junction-tol-m", "0.5", "--out", str(out), "--json"])
    assert r.exit_code == 0, r.output
    info = json.loads(r.output)
    # rod data from the template's vertical electrode (10 ft rods, radius 7.9 mm), top at the bar depth
    assert info["electrode"]["rod_length_m"] == pytest.approx(3.048) and info["electrode"]["rod_radius_m"] == 0.0079
    assert info["electrode"]["depth_m"] == 0.5 and info["electrode"]["radius_m"] == 0.0067
    assert info["inventory"]["rods"]["count"] == 3 and info["inventory"]["rods"]["length_m"] == pytest.approx(3 * 3.048)
    assert info["junction_tolerance_m"] == 0.5
    eng, electrodes, seg = _segments(out, 1.0, junction_tol_m=0.5)
    rod = next(c for c in eng.conductors if c.name == "rod_on_bar")
    assert np.allclose(rod.geometry.points_m, [[10.0, 5.0, -0.5], [10.0, 5.0, -3.548]], atol=1e-6)
    assert rod.radius_m == 0.0079 and rod.material.sigma_c_s_per_m == 5.8e7
    assert _rod_top_connected(seg, electrodes, "rod_on_bar")
    assert _rod_top_connected(seg, electrodes, "rod_corner")
    assert _rod_top_connected(seg, electrodes, "rod_near_bar")  # snapped onto the bar within 0.5 m
    # with a 0.1 m tolerance the rod 0.3 m off the bar stays unconnected; the two others connect
    out2 = tmp_path / "rods_tight.toml"
    r = _invoke(base + ["--junction-tol-m", "0.1", "--out", str(out2)])
    assert r.exit_code == 0, r.output
    _, electrodes2, seg2 = _segments(out2, 1.0, junction_tol_m=0.1)
    assert _rod_top_connected(seg2, electrodes2, "rod_on_bar") and _rod_top_connected(seg2, electrodes2, "rod_corner")
    assert not _rod_top_connected(seg2, electrodes2, "rod_near_bar")
    # explicit rod data override the template
    out3 = tmp_path / "rods_opt.toml"
    r = _invoke(base + ["--rod-length-m", "2.4", "--rod-radius-m", "0.008", "--depth-m", "0.6", "--junction-tol-m", "0.1", "--out", str(out3), "--json"])
    assert r.exit_code == 0, r.output
    info3 = json.loads(r.output)
    assert info3["electrode"]["rod_length_m"] == 2.4 and info3["electrode"]["rod_radius_m"] == 0.008 and info3["electrode"]["depth_m"] == 0.6
    eng3 = loader.to_engine(loader.load_case(out3))
    rod3 = next(c for c in eng3.conductors if c.name == "rod_corner")
    assert np.allclose(rod3.geometry.points_m[:, 2], [-0.6, -3.0])
    assert all(np.allclose(c.geometry.points_m[:, 2], -0.6) for c in eng3.conductors if not c.name.startswith("rod"))


# --------------------------------------------------------------------------------------
# (e) end to end in both grounding modes; (f) Origin frame and the equirectangular fallback
# --------------------------------------------------------------------------------------
def test_end_to_end_both_modes(pole_template, tmp_path):
    site = _small_site(tmp_path, _proj("utm"))
    lf_template = _write(tmp_path, "pole_lf.toml", pole_template.read_text(encoding="utf-8").replace('mode = "freq_grounding"', 'mode = "lf_grounding"'))
    for tpl, mode in ((pole_template, "freq_grounding"), (lf_template, "lf_grounding")):
        out = tmp_path / f"e2e_{mode}.toml"
        r = _invoke(["kmz-to-grounding", str(site), "--template", str(tpl), "--mesh", "Pad", "--spacing-x", "10", "--spacing-y", "10", "--rods", "^Rod (on bar|corner)$", "--match", "--inject", "rod_corner", "--junction-tol-m", "0.05", "--margin-m", "2", "--out", str(out), "--json"])
        assert r.exit_code == 0, r.output
        info = json.loads(r.output)
        assert info["validated"] is True and info["injection"]["conductor"] == "rod_corner"
        s = _run_json(out, tmp_path / f"runs_{mode}")
        assert s["kind"] == mode and np.isfinite(s["gpr_v"]) and s["gpr_v"] > 0.0
        g = s["grids"][0]
        assert g["x_min_m"] == pytest.approx(-2.0) and g["x_max_m"] == pytest.approx(22.0)
        assert np.isfinite(g["touch_max_v"]) and g["touch_max_v"] > 0.0 and np.isfinite(g["step_max_v"]) and g["step_max_v"] > 0.0
        assert g["touch_max_v"] < s["gpr_v"]
        assert s["injection_a"] == 1500.0  # the template injection magnitude came through
        assert {c["name"] for c in s["criteria"]} == {"touch_v_ieee80", "step_v_ieee80"}
    # the template's own surface grid is kept when no margin is given
    out = tmp_path / "e2e_tplgrid.toml"
    r = _invoke(["kmz-to-grounding", str(site), "--template", str(pole_template), "--mesh", "Pad", "--spacing-x", "10", "--spacing-y", "10", "--inject", "pad_perimeter", "--junction-tol-m", "0.05", "--out", str(out), "--json"])
    assert r.exit_code == 0, r.output
    info = json.loads(r.output)
    assert info["observation"]["source"] == "template"
    g = loader.to_engine(loader.load_case(out)).extras["surface_grids"][0]
    assert (g["x_min_m"], g["x_max_m"]) == (-6.0, 6.0)


def test_origin_frame_and_equirectangular(examples_dir, tmp_path):
    template = examples_dir / "ieee80_b1_grid.toml"
    for method in ("utm", "equirectangular"):
        proj = _proj(method)
        site = _write(tmp_path, f"ring_{method}.kml", _kml([("Fence", "polygon", SQUARE), ("Lead", "line", [[70.0, 35.0], [90.0, 35.0]])], proj))
        out = tmp_path / f"ring_{method}.toml"
        r = _invoke(["kmz-to-grounding", str(site), "--template", str(template), "--ring", "Fence", "--bars", "Lead", "--inject", "fence", "--projection", method, "--out", str(out), "--json"])
        assert r.exit_code == 0, r.output
        info = json.loads(r.output)
        assert info["projection"] == method and "origin" in info["frame"] and info["origin"]["lon"] == pytest.approx(PIN[0])
        eng = loader.to_engine(loader.load_case(out))
        names = {c.name: c for c in eng.conductors}
        assert set(names) == {"fence", "lead"}
        # exact planar round trip: the pin is (0, 0) and the ring comes back where it was drawn
        assert np.allclose(names["fence"].geometry.points_m[:, :2], SQUARE, atol=1e-6)
        assert np.allclose(names["lead"].geometry.points_m, [[70.0, 35.0, -0.5], [90.0, 35.0, -0.5]], atol=1e-6)
        assert info["inventory"]["rings"]["count"] == 1 and info["inventory"]["rings"]["length_m"] == pytest.approx(280.0, abs=1e-6)
        assert info["inventory"]["bars"]["length_m"] == pytest.approx(20.0, abs=1e-6)
        # --origin none keeps the raw projected frame: the ring sits far from (0, 0) but keeps its size
        out_raw = tmp_path / f"raw_{method}.toml"
        r = _invoke(["kmz-to-grounding", str(site), "--template", str(template), "--ring", "Fence", "--inject", "fence", "--projection", method, "--origin", "none", "--out", str(out_raw), "--json"])
        assert r.exit_code == 0, r.output
        info_raw = json.loads(r.output)
        assert info_raw["origin"] is None and "origin" not in info_raw["frame"]
        ring = loader.to_engine(loader.load_case(out_raw)).conductors[0].geometry.points_m[:, :2]
        assert np.linalg.norm(ring[0]) > 1e3 or method == "equirectangular"
        assert np.allclose(np.diff(ring, axis=0), np.diff(SQUARE, axis=0), atol=2e-3)
    # the frame is written into the case so the run is traceable
    text = (tmp_path / "ring_utm.toml").read_text(encoding="utf-8")
    assert "frame" in text and "Origin" in text and "EPSG:" in text


# --------------------------------------------------------------------------------------
# (g) error messages
# --------------------------------------------------------------------------------------
def test_error_messages(examples_dir, tmp_path):
    proj = _proj("utm")
    site = _write(tmp_path, "site.kml", _kml([("Fence", "polygon", SQUARE), ("Bar 1", "line", [[10.0, 10.0], [60.0, 10.0]]), ("Rod 1", "point", [[10.0, 10.0]])], proj))
    b1 = examples_dir / "ieee80_b1_grid.toml"
    out = tmp_path / "err.toml"
    # no ground electrode in the template and no options: depth and radius are missing
    row = examples_dir / "fault_ladder_demo.toml"
    r = _invoke(["kmz-to-grounding", str(site), "--template", str(row), "--bars", "Bar", "--inject", "bar_1", "--out", str(out)])
    assert r.exit_code == 1 and "depth" in r.output and "--depth-m" in r.output
    r = _invoke(["kmz-to-grounding", str(site), "--template", str(row), "--bars", "Bar", "--inject", "bar_1", "--depth-m", "0.5", "--out", str(out)])
    assert r.exit_code == 1 and "radius" in r.output and "--radius-m" in r.output
    # rods need a length and a radius when the template has no vertical electrode
    r = _invoke(["kmz-to-grounding", str(site), "--template", str(b1), "--rods", "Rod", "--inject", "rod_1", "--out", str(out)])
    assert r.exit_code == 1 and "rod length" in r.output and "--rod-length-m" in r.output
    r = _invoke(["kmz-to-grounding", str(site), "--template", str(b1), "--rods", "Rod", "--inject", "rod_1", "--rod-length-m", "3", "--out", str(out)])
    assert r.exit_code == 1 and "rod radius" in r.output and "--rod-radius-m" in r.output
    # a selector that matches nothing, or the wrong kind
    r = _invoke(["kmz-to-grounding", str(site), "--template", str(b1), "--bars", "Nothing", "--inject", "x", "--out", str(out)])
    assert r.exit_code == 1 and "Nothing" in r.output and "no line placemark" in r.output
    r = _invoke(["kmz-to-grounding", str(site), "--template", str(b1), "--ring", "Bar 1", "--inject", "x", "--out", str(out)])
    assert r.exit_code == 1 and "no polygon placemark" in r.output
    r = _invoke(["kmz-to-grounding", str(site), "--template", str(b1), "--rods", "Nope", "--out", str(out)])
    assert r.exit_code == 1 and "no point placemark" in r.output
    # nothing selected at all
    r = _invoke(["kmz-to-grounding", str(site), "--template", str(b1), "--out", str(out)])
    assert r.exit_code == 1 and "select" in r.output
    # the mesh needs both spacings; a polygon cannot be both a ring and the mesh polygon
    r = _invoke(["kmz-to-grounding", str(site), "--template", str(b1), "--mesh", "Fence", "--spacing-x", "7", "--inject", "fence_perimeter", "--out", str(out)])
    assert r.exit_code == 1 and "spacing" in r.output
    r = _invoke(["kmz-to-grounding", str(site), "--template", str(b1), "--mesh", "Fence", "--spacing-x", "7", "--spacing-y", "7", "--ring", "Fence", "--inject", "fence_perimeter", "--out", str(out)])
    assert r.exit_code == 1 and "both" in r.output
    # an injection that names nothing lists the generated elements
    r = _invoke(["kmz-to-grounding", str(site), "--template", str(b1), "--ring", "Fence", "--inject", "ghost", "--out", str(out)])
    assert r.exit_code == 1 and "ghost" in r.output and "fence" in r.output
    # a polygon that is not closed
    open_site = _write(tmp_path, "open.kml", _kml([("Fence", "polygon", SQUARE)], proj, close_polygons=False))
    r = _invoke(["kmz-to-grounding", str(open_site), "--template", str(b1), "--ring", "Fence", "--inject", "fence", "--out", str(out)])
    assert r.exit_code == 1 and "not closed" in r.output
    # the margin needs a polygon to take the bounds from
    r = _invoke(["kmz-to-grounding", str(site), "--template", str(b1), "--bars", "Bar", "--inject", "bar_1", "--margin-m", "5", "--out", str(out)])
    assert r.exit_code == 1 and "margin" in r.output and "polygon" in r.output
    # the Python API raises the same way
    pms = kmz.read_kmz(site)
    tpl = loader.read_toml(b1)
    with pytest.raises(ValueError, match="no line placemark"):
        kmz.build_grounding_case(tpl, pms, out, bars="Nothing", inject="x")


# --------------------------------------------------------------------------------------
# The shipped example: synthetic substation KML plus its grounding template
# --------------------------------------------------------------------------------------
def test_substation_demo_example(examples_dir, tmp_path):
    out = tmp_path / "substation" / "case.toml"
    r = _invoke(["kmz-to-grounding", str(examples_dir / "substation_demo.kml"), "--template", str(examples_dir / "substation_demo_grounding.toml"), "--mesh", "Yard", "--spacing-x", "7", "--spacing-y", "7", "--bars", "Lead", "--rods", "Rod", "--inject", "yard_perimeter", "--margin-m", "12", "--out", str(out), "--json"])
    assert r.exit_code == 0, r.output
    info = json.loads(r.output)
    assert info["validated"] is True and info["origin"] is not None and info["notes"] == []
    assert info["inventory"]["bars"]["count"] == 2 and info["inventory"]["rods"]["count"] == 3
    assert info["inventory"]["rings"]["count"] == 0  # the fence is listed, not modelled
    # the 42 m x 28 m yard drawn at centimetre precision: 5 x 3 interior lines, no sixth line a few
    # millimetres inside the far edge (lines within the junction tolerance of the edge are dropped)
    m = info["mesh"]
    assert (m["n_lines_x"], m["n_lines_y"], m["n_bars"]) == (5, 3, 8) and m["edge_tol_m"] == 0.05
    assert m["bars_length_m"] == pytest.approx(5 * 28.0 + 3 * 42.0, abs=0.1) and m["perimeter_length_m"] == pytest.approx(140.0, abs=0.1)
    assert info["inventory"]["bars"]["length_m"] == pytest.approx(18.0, abs=0.05) and info["inventory"]["rods"]["length_m"] == pytest.approx(3 * 3.048)
    assert info["junction_tolerance_m"] == 0.05 and info["injection"]["conductor"] == "yard_perimeter"
    # inline geometry for the two-point elements keeps the sidecar count down
    out2 = tmp_path / "substation" / "inline.toml"
    r = _invoke(["kmz-to-grounding", str(examples_dir / "substation_demo.kml"), "--template", str(examples_dir / "substation_demo_grounding.toml"), "--mesh", "Yard", "--spacing-x", "7", "--spacing-y", "7", "--bars", "Lead", "--rods", "Rod", "--inject", "yard_perimeter", "--margin-m", "12", "--inline", "--out", str(out2), "--json"])
    assert r.exit_code == 0, r.output
    info2 = json.loads(r.output)
    assert len(info2["sidecars"]) < len(info["sidecars"]) and info2["sidecars"] == [s for s in info2["sidecars"] if "perimeter" in s]
    e1 = loader.to_engine(loader.load_case(out))
    e2 = loader.to_engine(loader.load_case(out2))
    assert [c.name for c in e1.conductors] == [c.name for c in e2.conductors]
    assert all(np.allclose(a.geometry.points_m, b.geometry.points_m, atol=1e-4) for a, b in zip(e1.conductors, e2.conductors, strict=True))
    s = _run_json(out, tmp_path / "substation" / "runs")
    assert s["kind"] == "lf_grounding" and np.isfinite(s["gpr_v"]) and s["grids"][0]["touch_max_v"] > 0.0
    r = _invoke(["kmz-list", str(examples_dir / "substation_demo.kml")])
    assert r.exit_code == 0 and "Yard" in r.output and "Fence" in r.output


# --------------------------------------------------------------------------------------
# Node detection guard, Origin pin, snapped collinear edges, holes, grid cover,
# dangling spacings, electrode agreement, the shipped template
# --------------------------------------------------------------------------------------
def test_zero_junction_tolerance_refused_in_freq_grounding_and_noted_in_lf(pole_template, tmp_path):
    """A mesh, bars and rods meet at interior points and are joined only by node detection: with
    the tolerance at 0 the pieces float in freq_grounding (refused), and are equipotential anyway
    in lf_grounding (a note)."""
    site = _small_site(tmp_path, _proj("utm"))
    base = ["kmz-to-grounding", str(site), "--template", str(pole_template), "--mesh", "Pad", "--spacing-x", "10", "--spacing-y", "10", "--inject", "pad_perimeter"]
    out = tmp_path / "float.toml"
    r = _invoke(base + ["--out", str(out)])
    assert r.exit_code == 1 and "junction" in r.output and "freq_grounding" in r.output and "--junction-tol-m" in r.output
    assert not out.exists()
    r = _invoke(base + ["--junction-tol-m", "0", "--out", str(out)])
    assert r.exit_code == 1 and "junction" in r.output
    # one element alone has nothing to connect to
    single = _write(tmp_path, "single.kml", _kml([("Pad", "polygon", np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0], [0.0, 0.0]]))], _proj("utm")))
    r = _invoke(["kmz-to-grounding", str(single), "--template", str(pole_template), "--ring", "Pad", "--inject", "pad", "--out", str(out), "--json"])
    assert r.exit_code == 0, r.output
    assert not any("junction" in n for n in json.loads(r.output)["notes"])
    # lf_grounding: a note, not a refusal
    lf_template = _write(tmp_path, "pole_lf.toml", pole_template.read_text(encoding="utf-8").replace('mode = "freq_grounding"', 'mode = "lf_grounding"'))
    r = _invoke(["kmz-to-grounding", str(site), "--template", str(lf_template), "--mesh", "Pad", "--spacing-x", "10", "--spacing-y", "10", "--inject", "pad_perimeter", "--out", str(out), "--json"])
    assert r.exit_code == 0, r.output
    info = json.loads(r.output)
    assert info["junction_tolerance_m"] == 0.0 and any("junction_tolerance_m is 0" in n and "lf_grounding" in n for n in info["notes"])
    with pytest.raises(ValueError, match="junction"):
        kmz.build_grounding_case(loader.read_toml(pole_template), kmz.read_kmz(site), out, mesh="Pad", spacing_x_m=10.0, spacing_y_m=10.0, inject="pad_perimeter")


def test_origin_pin_is_never_a_rod(examples_dir, tmp_path):
    kml = examples_dir / "substation_demo.kml"
    tpl = examples_dir / "substation_demo_grounding.toml"
    out = tmp_path / "rods.toml"
    for rods, match in ((".", True), ("synthetic", False), ("Origin", False)):
        args = ["kmz-to-grounding", str(kml), "--template", str(tpl), "--mesh", "Yard", "--spacing-x", "7", "--spacing-y", "7", "--rods", rods, "--inject", "yard_perimeter", "--out", str(out), "--json"]
        r = _invoke(args + (["--match"] if match else []))
        if rods == "Origin":
            assert r.exit_code == 1 and "Origin" in r.output and "rod" in r.output
            continue
        assert r.exit_code == 0, r.output
        info = json.loads(r.output)
        assert info["origin"]["placemark"].endswith("Origin")
        assert sorted(e["name"] for e in info["elements"] if e["kind"] == "rod") == ["rod_lead_east", "rod_lead_north", "rod_ne_corner"]
        assert any("Origin" in n and "left out" in n for n in info["notes"])
    # with --origin none the pin is an ordinary point and may be a rod
    r = _invoke(["kmz-to-grounding", str(kml), "--template", str(tpl), "--mesh", "Yard", "--spacing-x", "7", "--spacing-y", "7", "--rods", "Origin", "--inject", "yard_perimeter", "--origin", "none", "--out", str(out), "--json"])
    assert r.exit_code == 0, r.output
    assert [e["name"] for e in json.loads(r.output)["elements"] if e["kind"] == "rod"] == ["origin"]


def test_mesh_line_near_collinear_interior_edge_is_snapped():
    """An L drawn at centimetre precision: the reflex corner sits 4 mm off the 30 m grid line. The
    line is snapped onto the collinear edge within the node detection tolerance, so the bar stops at
    the corner instead of running the full 70 m alongside the perimeter, whatever the sign of the
    round-off."""
    for corner in (30.004, 29.996):
        ring = np.array([[0.0, 0.0], [70.0, 0.0], [70.0, corner], [corner, corner], [corner, 70.0], [0.0, 70.0], [0.0, 0.0]])
        assert kmz.clip_axis_line(ring, 0, 30.0, snap=0.05) == [(0.0, corner)]
        assert kmz.clip_axis_line(ring, 1, 30.0, snap=0.05) == [(0.0, corner)]
        m = kmz.mesh_in_polygon(ring, 10.0, 10.0, edge_tol_m=0.05)
        assert m["n_bars"] == 12
        assert m["bars_length_m"] == pytest.approx(2 * (70.0 + 70.0 + 4 * corner), abs=1e-9)
        for p0, p1 in m["bars"]:
            for q in (p0, p1, 0.5 * (np.asarray(p0) + np.asarray(p1))):
                assert kmz.point_in_polygon(q, ring, tol=1e-6)
        # without the snap the 30 m line runs the whole height (the overlap the snap removes)
        raw = kmz.mesh_in_polygon(ring, 10.0, 10.0)
        assert raw["bars_length_m"] > m["bars_length_m"] + 50.0 if corner > 30.0 else raw["bars_length_m"] == pytest.approx(m["bars_length_m"], abs=1e-9)


def test_polygon_holes_are_read_and_refused(examples_dir, tmp_path):
    proj = _proj("utm")
    outer = np.array([[0.0, 0.0], [40.0, 0.0], [40.0, 40.0], [0.0, 40.0], [0.0, 0.0]])
    hole = np.array([[15.0, 15.0], [25.0, 15.0], [25.0, 25.0], [15.0, 25.0], [15.0, 15.0]])
    kml = (
        '<?xml version="1.0" encoding="UTF-8"?><kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>site</name>'
        f"<Placemark><name>Origin</name><Point><coordinates>{PIN[0]:.12f},{PIN[1]:.12f},0</coordinates></Point></Placemark>"
        f"<Placemark><name>Yard</name><Polygon><outerBoundaryIs><LinearRing><coordinates>{_coords(outer, proj)}</coordinates></LinearRing></outerBoundaryIs>"
        f"<innerBoundaryIs><LinearRing><coordinates>{_coords(hole, proj)}</coordinates></LinearRing></innerBoundaryIs></Polygon></Placemark>"
        "</Document></kml>"
    )
    site = _write(tmp_path, "hole.kml", kml)
    pms = kmz.read_kmz(site)
    yard = kmz.find_placemark(pms, "Yard")
    assert yard.kind == "polygon" and len(yard.parts) == 1 and len(yard.holes) == 1 and yard.holes[0].shape == (5, 3)
    assert kmz.placemark_summary(yard)["holes"] == 1
    out = tmp_path / "hole.toml"
    for sel in (["--mesh", "Yard", "--spacing-x", "10", "--spacing-y", "10", "--inject", "yard_perimeter"], ["--ring", "Yard", "--inject", "yard"]):
        r = _invoke(["kmz-to-grounding", str(site), "--template", str(examples_dir / "ieee80_b1_grid.toml"), *sel, "--out", str(out)])
        assert r.exit_code == 1 and "inner boundar" in r.output and "Yard" in r.output
    assert not out.exists()


def test_elements_outside_surface_grid_are_noted(examples_dir, tmp_path):
    kml = examples_dir / "substation_demo.kml"
    tpl = examples_dir / "substation_demo_grounding.toml"
    base = ["kmz-to-grounding", str(kml), "--template", str(tpl), "--mesh", "Yard", "--spacing-x", "7", "--spacing-y", "7", "--bars", "Lead", "--rods", "Rod", "--inject", "yard_perimeter"]
    out = tmp_path / "cover.toml"
    r = _invoke(base + ["--margin-m", "5", "--out", str(out), "--json"])
    assert r.exit_code == 0, r.output
    notes = json.loads(r.output)["notes"]
    outside = [n for n in notes if "outside the surface grid" in n]
    assert len(outside) == 1 and all(name in outside[0] for name in ("rod_lead_east", "rod_lead_north", "lead_east", "lead_north"))
    assert "yard_perimeter" not in outside[0] and "rod_ne_corner" not in outside[0]
    r = _invoke(base + ["--margin-m", "12", "--out", str(out), "--json"])
    assert r.exit_code == 0, r.output
    info = json.loads(r.output)
    assert not any("outside the surface grid" in n for n in info["notes"])
    assert info["observation"]["x_max_m"] == pytest.approx(54.0, abs=0.05) and info["observation"]["y_max_m"] == pytest.approx(40.0, abs=0.05)


def test_spacings_without_mesh_refused(examples_dir, tmp_path):
    site = _write(tmp_path, "site.kml", _kml([("Bar 1", "line", [[10.0, 10.0], [60.0, 10.0]])], _proj("utm")))
    out = tmp_path / "sp.toml"
    for extra in (["--spacing-x", "7", "--spacing-y", "7"], ["--spacing-y", "7"]):
        r = _invoke(["kmz-to-grounding", str(site), "--template", str(examples_dir / "ieee80_b1_grid.toml"), "--bars", "Bar", *extra, "--inject", "bar_1", "--out", str(out)])
        assert r.exit_code == 1 and "spacing" in r.output and "--mesh" in r.output
    assert not out.exists()


def test_template_electrodes_must_agree_on_material_and_gmr(examples_dir, tmp_path):
    site = _write(tmp_path, "site.kml", _kml([("Bar 1", "line", [[10.0, 10.0], [60.0, 10.0]])], _proj("utm")))
    pms = kmz.read_kmz(site)
    tpl = loader.read_toml(examples_dir / "ieee80_b1_grid.toml")
    grid = next(c for c in tpl["conductors"] if c["name"] == "grid")
    out = tmp_path / "agree.toml"
    steel = {**grid, "name": "grid2", "material": {"sigma_c": 1.0e6, "mu_r": 300.0}}
    with pytest.raises(ValueError, match="material"):
        kmz.build_grounding_case({**tpl, "conductors": [grid, steel]}, pms, out, bars="Bar", inject="bar_1")
    other_gmr = {**grid, "name": "grid2", "gmr_m": 0.004}
    with pytest.raises(ValueError, match="gmr"):
        kmz.build_grounding_case({**tpl, "conductors": [grid, other_gmr]}, pms, out, bars="Bar", inject="bar_1")
    same = {**grid, "name": "grid2"}
    built = kmz.build_grounding_case({**tpl, "conductors": [grid, same]}, pms, out, bars="Bar", inject="bar_1")
    assert built["info"]["electrode"]["sources"]["material"] == "template conductor 'grid'"


def test_shipped_grounding_template_validates(examples_dir):
    r = _invoke(["validate", str(examples_dir / "substation_demo_grounding.toml")])
    assert r.exit_code == 0, r.output
