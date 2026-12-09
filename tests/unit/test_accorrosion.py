"""Phase 8 acceptance: AC corrosion current density at a coating holiday (AMPP SP21424 / ISO 18086).

Anchor: the formula i_ac = 8 V / (pi rho d) follows from the spread resistance of a disc electrode,
R = rho / (4 a) = rho / (2 d), so the test re-derives it step by step; the worked number (10 V,
25 ohm-m, 1 cm2 holiday gives 90.27 A/m2) is the arithmetic of that formula.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from emitool.engine.criteria import accorrosion as ac


def test_formula_from_disc_spread_resistance():
    rho, v, area = 25.0, 10.0, 1.0e-4
    d = float(ac.holiday_diameter_m(area))
    assert d == pytest.approx(np.sqrt(4.0 * area / np.pi))
    r_disc = rho / (4.0 * (d / 2.0))  # Newman disc of radius a = d / 2
    assert float(ac.disc_spread_resistance_ohm(rho, d)) == pytest.approx(r_disc)
    j_expected = (v / r_disc) / area
    assert float(ac.ac_current_density_a_per_m2(v, rho, area)) == pytest.approx(j_expected, rel=1e-12)
    assert j_expected == pytest.approx(90.27, abs=0.01)  # 80 / (pi * 25 * 0.011284)


def test_vectorised_scaling_and_errors():
    v = np.array([0.0, 5.0, 10.0, 20.0])
    j = ac.ac_current_density_a_per_m2(v, 100.0, 1.0e-4)
    assert j[0] == 0.0 and np.allclose(j / j[2], v / 10.0)
    # halving the resistivity doubles the density; a four times larger holiday halves it (d doubles)
    assert float(ac.ac_current_density_a_per_m2(10.0, 50.0, 1.0e-4)) == pytest.approx(2.0 * float(ac.ac_current_density_a_per_m2(10.0, 100.0, 1.0e-4)))
    assert float(ac.ac_current_density_a_per_m2(10.0, 100.0, 4.0e-4)) == pytest.approx(0.5 * float(ac.ac_current_density_a_per_m2(10.0, 100.0, 1.0e-4)))
    with pytest.raises(ValueError):
        ac.ac_current_density_a_per_m2(10.0, 100.0, 0.0)
    with pytest.raises(ValueError):
        ac.ac_current_density_a_per_m2(10.0, -1.0, 1.0e-4)


def test_assessment_rows_and_peak_location():
    x = np.array([0.0, 100.0, 200.0, 300.0])
    v = np.array([2.0, 12.0, 6.0, 1.0])
    j, rows = ac.ac_corrosion_assessment(x, v, 25.0, 1.0e-4, 30.0, voltage_limit_v=15.0)
    assert j.shape == x.shape and j[1] == pytest.approx(90.27 * 1.2, abs=0.05)
    by = {r.name: r for r in rows}
    dens, volt = by["ac_corrosion_current_density_a_per_m2"], by["ac_corrosion_pipe_voltage_v"]
    assert dens.value == pytest.approx(float(j[1])) and dens.limit == 30.0 and not dens.passed and "chainage 100.0 m" in dens.note
    assert volt.value == 12.0 and volt.limit == 15.0 and volt.passed
    # without limits no rows are produced; the profile still is
    j2, rows2 = ac.ac_corrosion_assessment(x, v, 25.0, 1.0e-4, None)
    assert rows2 == [] and np.allclose(j2, j)


def test_steady_state_example_end_to_end(examples_dir, tmp_path):
    from typer.testing import CliRunner

    from emitool.cli.main import app

    r = CliRunner().invoke(app, ["run", str(examples_dir / "row_steady_state_demo.toml"), "--out", str(tmp_path), "--json"])
    assert r.exit_code == 0, r.output
    s = json.loads(r.output)
    assert s["kind"] == "inductive_lef" and s["mode"] == "steady_state"
    acs = s["ac_corrosion"]
    assert acs["holiday_area_m2"] == 1.0e-4 and acs["rho_ohm_m"] == 100.0 and acs["rho_source"] == "soil model top layer"
    assert acs["holiday_diameter_mm"] == pytest.approx(11.28, abs=0.01)
    j_from_v = 8.0 * s["v_max_v"] / (np.pi * 100.0 * np.sqrt(4.0e-4 / np.pi))
    assert acs["current_density_max_a_per_m2"] == pytest.approx(j_from_v, rel=1e-9)
    assert acs["chainage_m"] == pytest.approx(s["v_max_chainage_m"])
    names = {c["name"]: c for c in s["criteria"]}
    assert {"steady_state_touch_v", "ac_corrosion_current_density_a_per_m2", "ac_corrosion_pipe_voltage_v"} <= set(names)
    assert names["ac_corrosion_current_density_a_per_m2"]["limit"] == 30.0
    assert len(acs["profile_a_per_m2"]) == len(s["profile"]["chainage_m"])
    # the sweep reports the density as a headline metric and the report renders the criteria table
    r = CliRunner().invoke(app, ["sweep", str(examples_dir / "row_steady_state_demo.toml"), "conductors.pipe.coating.resistance_ohm_m2", "1e4,1e5", "--json"])
    assert r.exit_code == 0, r.output
    rows = json.loads(r.output)["rows"]
    assert all("j_ac_max_a_per_m2" in row for row in rows)
    run_dir = next(p for p in tmp_path.iterdir() if p.is_dir())
    r = CliRunner().invoke(app, ["report", str(run_dir)])
    assert r.exit_code == 0, r.output
    html = (run_dir / "report.html").read_text(encoding="utf-8")
    assert "ac_corrosion_current_density_a_per_m2" in html
