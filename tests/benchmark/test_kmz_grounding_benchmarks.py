"""Benchmark: the IEEE Std 80 Annex B.1 grid generated from a KML (mesh inside a 70 m x 70 m
polygon placed with an Origin pin at its corner) lands in the IEEE80-X acceptance band of
tests/benchmark/test_grounding_benchmarks.py: Rg between the EPRI TR-100622 numerical value
(2.67 ohm) and Sverak's closed form (2.78 ohm) with margin, GPR = I Rg, corner-mesh touch voltage
within the EPRI band about 984.3 V, and the 1540 m of conductor of the published example.
"""

from __future__ import annotations

import numpy as np
import pytest

from emitool.engine.grounding import fields, mom
from emitool.engine.models import SoilModel
from emitool.io import kmz, loader

PIN = (-95.3700, 29.7600)
SQUARE = np.array([[0.0, 0.0], [70.0, 0.0], [70.0, 70.0], [0.0, 70.0], [0.0, 0.0]])


def _site_kml() -> str:
    """A 70 m square drawn in the local frame of an Origin pin at its south-west corner."""
    proj = kmz.local_projection(np.array([PIN]), "utm").with_origin(PIN)
    ring = " ".join(f"{lon:.12f},{lat:.12f},0" for lon, lat in proj.to_lonlat(SQUARE))
    return (
        '<?xml version="1.0" encoding="UTF-8"?><kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
        f"<Placemark><name>Origin</name><Point><coordinates>{PIN[0]:.12f},{PIN[1]:.12f},0</coordinates></Point></Placemark>"
        f"<Placemark><name>Site</name><Polygon><outerBoundaryIs><LinearRing><coordinates>{ring}</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark>"
        "</Document></kml>"
    )


def test_kml_mesh_ieee80_b1_band(examples_dir, tmp_path, record_property):
    site = tmp_path / "b1.kml"
    site.write_text(_site_kml(), encoding="utf-8")
    out = tmp_path / "b1_mesh.toml"
    built = kmz.build_grounding_case(loader.read_toml(examples_dir / "ieee80_b1_grid.toml"), kmz.read_kmz(site), out, mesh="Site", spacing_x_m=7.0, spacing_y_m=7.0, inject="site_perimeter")
    out.write_text(kmz.dump_toml(built["case"]), encoding="utf-8")
    assert built["info"]["origin"]["lon"] == pytest.approx(PIN[0]) and built["info"]["mesh"]["total_length_m"] == pytest.approx(1540.0, abs=1e-5)
    eng = loader.to_engine(loader.load_case(out))
    electrodes = [mom.Electrode(c.name, c.geometry, c.radius_m) for c in eng.conductors]
    sol = mom.solve_grounding(electrodes, SoilModel.uniform(400.0), injection_a=1908.0, max_segment_m=2.0)
    record_property("rg_ohm", sol.resistance_ohm)
    assert sol.segmentation.n == 770 and float(sol.segmentation.length.sum()) == pytest.approx(1540.0, abs=1e-5)
    assert 2.60 <= sol.resistance_ohm <= 2.85
    assert sol.gpr_v == pytest.approx(1908.0 * sol.resistance_ohm, rel=1e-12)
    touch = sol.touch_voltage(np.array([[3.5, 3.5, 0.0]]))[0]
    record_property("touch_corner_v", touch)
    assert 0.80 * 984.3 < touch < 1.10 * 984.3
    grid = fields.surface_grid(sol, np.linspace(0.0, 70.0, 71), np.linspace(0.0, 70.0, 71))
    assert grid.touch_max_v == pytest.approx(touch, rel=5e-2)
