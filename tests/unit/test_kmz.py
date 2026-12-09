"""Phase 7 acceptance: KMZ/KML route import, local projection, lateral offsets, structures to spans
and ROW case generation from a project template.

Anchors: geodesy (a degree of longitude is about 111.32 cos(lat) km, a degree of latitude about
110.9 km at latitude 29.76 deg), exact planar geometry of offsets, and the generated case
validating and running through the engines with the expected separations and spans.
"""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pytest

from emitool.io import kmz

LAT0 = 29.7600
LON_A, LON_B = -95.3700, -95.3500
DLAT_30M = 30.0 / 110_900.0  # about 30 m north
DLAT_40M = 40.0 / 110_900.0


def _coords(pts) -> str:
    return " ".join(f"{lon:.7f},{lat:.7f},0" for lon, lat in pts)


def _kml(origin: bool = False, second_circuit: bool = False) -> str:
    lons = np.linspace(LON_A, LON_B, 21)
    pipe = [(lon, LAT0) for lon in lons]
    circuit = [(lon, LAT0 + DLAT_30M) for lon in np.linspace(LON_A, LON_B, 6)]  # vertex = structure
    towers = circuit
    tower_pm = "".join(
        f"<Placemark><name>T{k + 1}</name><Point><coordinates>{lon:.7f},{lat:.7f},0</coordinates></Point></Placemark>"
        for k, (lon, lat) in enumerate(towers)
    )
    origin_pm = f"<Placemark><name>Origin</name><description>shared origin</description><Point><coordinates>{LON_A:.7f},{LAT0:.7f},0</coordinates></Point></Placemark>" if origin else ""
    second = ""
    if second_circuit:
        c2 = [(lon, LAT0 - DLAT_40M) for lon in lons]
        second = f"<Placemark><name>Circuit 2</name><LineString><coordinates>{_coords(c2)}</coordinates></LineString></Placemark>"
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>demo</name>'
        f"{origin_pm}"
        "<Folder><name>Pipelines</name>"
        f"<Placemark><name>Pipeline 24in</name><description>route</description><LineString><coordinates>{_coords(pipe)}</coordinates></LineString></Placemark>"
        "</Folder>"
        "<Folder><name>Powerlines</name>"
        f"<Placemark><name>Circuit 1</name><LineString><tessellate>1</tessellate><coordinates>{_coords(circuit)}</coordinates></LineString></Placemark>"
        f"{second}"
        f"<Folder><name>Structures</name>{tower_pm}</Folder>"
        "</Folder>"
        "<Placemark><name>Station</name><Polygon><outerBoundaryIs><LinearRing><coordinates>"
        f"{_coords([(LON_A, LAT0 + 0.001), (LON_A + 0.0005, LAT0 + 0.001), (LON_A + 0.0005, LAT0 + 0.0015), (LON_A, LAT0 + 0.001)])}"
        "</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark>"
        "</Document></kml>"
    )


def _write_kmz(path, **kw):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("doc.kml", _kml(**kw))
        z.writestr("files/icon.png", b"\x89PNG")
    return path


@pytest.fixture
def demo_kmz(tmp_path):
    return _write_kmz(tmp_path / "demo.kmz")


XS_C1 = (
    '[[conductors]]\nname = "phase_a"\nkind = "phase"\nlateral_m = 0.0\nheight_m = 18.0\nradius_m = 0.0153\ngmr_m = 0.0122\nmaterial = { sigma_c = 3.5e7, mu_r = 1.0 }\n'
    '[[conductors]]\nname = "shield_w"\nkind = "shield"\nlateral_m = 0.0\nheight_m = 24.0\nradius_m = 0.0056\ngmr_m = 0.0044\nmaterial = { sigma_c = 4.0e6, mu_r = 50.0 }\n'
)


def test_read_kmz_placemarks(demo_kmz):
    pms = kmz.read_kmz(demo_kmz)
    by = {pm.name: pm for pm in pms}
    assert set(by) == {"Pipeline 24in", "Circuit 1", "Station"} | {f"T{k}" for k in range(1, 7)}
    assert by["Pipeline 24in"].kind == "line" and by["Pipeline 24in"].n_points == 21
    assert by["Pipeline 24in"].folder == ("demo", "Pipelines") and by["Pipeline 24in"].description == "route"
    assert by["T3"].kind == "point" and by["T3"].folder == ("demo", "Powerlines", "Structures")
    assert by["Station"].kind == "polygon" and by["Station"].n_points == 4
    assert kmz.find_placemark(pms, "circuit 1").name == "Circuit 1"
    towers = kmz.find_placemarks(pms, r"^T\d$")
    assert [t.name for t in towers] == [f"T{k}" for k in range(1, 7)]
    with pytest.raises(KeyError):
        kmz.find_placemark(pms, "T")  # ambiguous
    # plain .kml and in-memory bytes work the same way; anything else is refused
    kml_path = demo_kmz.with_suffix(".kml")
    kml_path.write_text(_kml(), encoding="utf-8")
    assert len(kmz.read_kmz(kml_path)) == len(pms)
    assert len(kmz.read_kml_bytes(_kml().encode())) == len(pms)
    other = demo_kmz.with_suffix(".F21")
    other.write_bytes(b"not for us")
    with pytest.raises(ValueError, match="expected a .kmz or .kml"):
        kmz.read_kmz(other)
    proj, rows = kmz.inventory(pms)
    assert {r["name"] for r in rows} == set(by)
    assert next(r for r in rows if r["name"] == "Pipeline 24in")["length_m"] == pytest.approx(0.02 * 111_320.0 * np.cos(np.radians(LAT0)), rel=1e-2)


def test_local_projection_geodesy(demo_kmz):
    pms = kmz.read_kmz(demo_kmz)
    pipe = kmz.find_placemark(pms, "Pipeline 24in")
    proj = kmz.local_projection(pipe.lonlat)
    xy = proj.to_local(pipe.lonlat)
    length = float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)))
    expected = 0.02 * 111_320.0 * np.cos(np.radians(LAT0))
    assert length == pytest.approx(expected, rel=1e-2)
    back = proj.to_lonlat(xy)
    assert np.allclose(back, pipe.lonlat[:, :2], atol=1e-7)
    north = proj.to_local(np.array([[LON_A, LAT0], [LON_A, LAT0 + 0.01]]))
    assert np.linalg.norm(north[1] - north[0]) == pytest.approx(0.01 * 110_900.0, rel=1e-2)
    assert proj.kind in ("utm", "equirectangular") and proj.library in ("pyproj", "builtin")
    # the built-in sphere (R = 6371.0088 km) differs from the WGS84 degree of longitude by about 0.1%
    builtin = kmz.local_projection(pipe.lonlat, method="equirectangular")
    xy_b = builtin.to_local(pipe.lonlat)
    assert builtin.kind == "equirectangular" and builtin.library == "builtin"
    assert float(np.sum(np.linalg.norm(np.diff(xy_b, axis=0), axis=1))) == pytest.approx(expected, rel=3e-3)
    assert np.allclose(builtin.to_lonlat(xy_b), pipe.lonlat[:, :2], atol=1e-9)
    # a shared origin moves (0, 0) without changing distances
    for p in (proj, builtin):
        shifted = p.with_origin([LON_A, LAT0])
        xy_s = shifted.to_local(pipe.lonlat)
        assert np.allclose(xy_s[0], [0.0, 0.0], atol=1e-6)
        assert np.allclose(np.diff(xy_s, axis=0), np.diff(p.to_local(pipe.lonlat), axis=0), atol=1e-6)
        assert np.allclose(shifted.to_lonlat(xy_s), pipe.lonlat[:, :2], atol=1e-7)
        assert "origin" in shifted.frame
    with pytest.raises(ValueError):
        kmz.local_projection(pipe.lonlat, method="mercator")


def test_offset_polyline_geometry():
    straight = np.array([[0.0, 0.0], [100.0, 0.0], [200.0, 0.0]])
    left = kmz.offset_polyline(straight, 10.0)
    assert np.allclose(left[:, 1], 10.0) and np.allclose(left[:, 0], straight[:, 0])
    right = kmz.offset_polyline(straight, -10.0)
    assert np.allclose(right[:, 1], -10.0)
    corner = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0]])
    off = kmz.offset_polyline(corner, 10.0)
    assert np.allclose(off[0], [0.0, 10.0]) and np.allclose(off[2], [90.0, 100.0])
    assert np.allclose(off[1], [90.0, 10.0])  # miter point keeps 10 m from both legs
    chain = kmz.chainage_of_points(straight, np.array([[50.0, 3.0], [150.0, -2.0], [250.0, 0.0]]))
    assert np.allclose(chain, [50.0, 150.0, 200.0])


def _template(examples_dir, tmp_path):
    template = tmp_path / "template.toml"
    template.write_text((examples_dir / "fault_ladder_demo.toml").read_text(encoding="utf-8"), encoding="utf-8")
    return template


def test_build_row_case_from_template(demo_kmz, examples_dir, tmp_path):
    from typer.testing import CliRunner

    from emitool.cli.main import app
    from emitool.io import loader

    template = _template(examples_dir, tmp_path)
    xs = tmp_path / "xs.toml"
    xs.write_text(XS_C1, encoding="utf-8")
    out = tmp_path / "row_case.toml"
    args = ["kmz-to-case", str(demo_kmz), "--template", str(template), "--pipe", "Pipeline 24in", "--line", "Circuit 1", "--cross-section", str(xs), "--towers", r"^T\d$", "--out", str(out), "--json"]
    r = CliRunner().invoke(app, args)
    assert r.exit_code == 1 and "fault_tower 50" in r.output  # the template's tower index does not exist on this line
    r = CliRunner().invoke(app, args + ["--fault-tower", "2"])
    assert r.exit_code == 0, r.output
    info = json.loads(r.output)
    assert info["validated"] is True and info["crs"] and info["origin"] is None
    assert (tmp_path / "row_case_pipe.csv").exists() and (tmp_path / "row_case_phase_a.csv").exists()
    loaded = loader.load_case(out)
    eng = loader.to_engine(loaded)
    names = {c.name: c for c in eng.conductors}
    assert set(names) == {"pipe", "phase_a", "shield_w"}
    assert names["pipe"].geometry.length_m == pytest.approx(0.02 * 111_320.0 * np.cos(np.radians(LAT0)), rel=1e-2)
    assert np.allclose(names["pipe"].geometry.points_m[:, 2], -1.5)  # depth from the template pipe
    assert np.allclose(names["phase_a"].geometry.points_m[:, 2], 18.0)
    # six structures became five equal spans and the ladder origin sits at the first structure
    fc = eng.extras["fault_ladder"]
    assert fc.n_spans == 5 and fc.fault_tower == 2
    assert np.allclose(fc.span_lengths_m, fc.span_lengths_m[0], rtol=1e-3)
    assert fc.span_lengths_m[0] == pytest.approx(names["phase_a"].geometry.length_m / 5.0, rel=1e-2)
    assert fc.origin_chainage_m == pytest.approx(0.0, abs=1.0)
    # the generated case runs end to end: the circuit sits about 30 m north of the pipe
    r = CliRunner().invoke(app, ["run", str(out), "--out", str(tmp_path / "runs"), "--json"])
    assert r.exit_code == 0, r.output
    s = json.loads(r.output)
    assert s["kind"] == "inductive_lef" and s["fault_ladder"]["n_spans"] == 5
    offsets = [sec["horizontal_offset_m"]["phase_a"] for sec in s["sections"]]
    assert all(abs(abs(o) - 30.0) < 1.0 for o in offsets)
    # kmz-list prints the inventory
    r = CliRunner().invoke(app, ["kmz-list", str(demo_kmz)])
    assert r.exit_code == 0 and "Circuit 1" in r.output and "T6" in r.output


def test_build_row_case_vertices_origin_two_circuits(examples_dir, tmp_path):
    """The vertex = structure and shared Origin pin conventions, several circuits per corridor."""
    from typer.testing import CliRunner

    from emitool.cli.main import app
    from emitool.io import loader

    kmz_path = _write_kmz(tmp_path / "corridor.kmz", origin=True, second_circuit=True)
    template = _template(examples_dir, tmp_path)
    xs1 = tmp_path / "xs1.toml"
    xs1.write_text(XS_C1.replace('name = "phase_a"\nkind = "phase"\nlateral_m = 0.0', 'name = "phase_a"\nkind = "phase"\nlateral_m = 3.0'), encoding="utf-8")
    xs2 = tmp_path / "xs2.toml"
    xs2.write_text('[[conductors]]\nname = "phase_b"\nkind = "phase"\nlateral_m = -2.0\nheight_m = 15.0\nradius_m = 0.0153\ngmr_m = 0.0122\nmaterial = { sigma_c = 3.5e7, mu_r = 1.0 }\n', encoding="utf-8")
    out = tmp_path / "corridor_case.toml"
    r = CliRunner().invoke(
        app,
        ["kmz-to-case", str(kmz_path), "--template", str(template), "--pipe", "Pipeline 24in", "--line", "Circuit 1", "--cross-section", str(xs1), "--line", "Circuit 2", "--cross-section", str(xs2), "--towers", "vertices", "--fault-tower", "3", "--out", str(out), "--json"],
    )
    assert r.exit_code == 0, r.output
    info = json.loads(r.output)
    assert info["validated"] is True
    assert info["origin"]["placemark"].endswith("Origin") and "origin" in info["frame"]
    assert info["towers"]["source"].startswith("vertices of") and info["towers"]["count"] == 6 and info["towers"]["along"] == "phase_a"
    assert [c["conductors"] for c in info["circuits"]] == [["phase_a", "shield_w"], ["phase_b"]]
    eng = loader.to_engine(loader.load_case(out))
    names = {c.name: c for c in eng.conductors}
    assert set(names) == {"pipe", "phase_a", "shield_w", "phase_b"}
    assert np.allclose(names["pipe"].geometry.points_m[0, :2], [0.0, 0.0], atol=1e-3)  # the Origin pin is (0, 0)
    fc = eng.extras["fault_ladder"]
    assert fc.n_spans == 5 and fc.fault_tower == 3
    # phase_a is 3 m left (north) of a centreline 30 m north of the pipe; phase_b 2 m right (south) of one 40 m south
    r = CliRunner().invoke(app, ["run", str(out), "--out", str(tmp_path / "runs"), "--json"])
    assert r.exit_code == 0, r.output
    s = json.loads(r.output)
    assert all(abs(abs(sec["horizontal_offset_m"]["phase_a"]) - 33.0) < 1.0 for sec in s["sections"])
    assert all(abs(abs(sec["horizontal_offset_m"]["phase_b"]) - 42.0) < 1.0 for sec in s["sections"])
    # mismatched option counts and duplicate conductor names are refused
    r = CliRunner().invoke(app, ["kmz-to-case", str(kmz_path), "--template", str(template), "--pipe", "Pipeline 24in", "--line", "Circuit 1", "--line", "Circuit 2", "--cross-section", str(xs1), "--out", str(out)])
    assert r.exit_code == 1 and "one --cross-section per --line" in r.output
    r = CliRunner().invoke(app, ["kmz-to-case", str(kmz_path), "--template", str(template), "--pipe", "Pipeline 24in", "--line", "Circuit 1", "--cross-section", str(xs1), "--line", "Circuit 2", "--cross-section", str(xs1), "--out", str(out)])
    assert r.exit_code == 1 and "used twice" in r.output
