"""Phase 8 part 2 benchmarks: mitigation elements against published closed forms and the examples.

Anchors
-------
SUNDE      Sunde (Earth Conduction Effects, 1949), horizontal wire of length L, radius a, depth h:
           R = rho/(pi L) (ln(2L / sqrt(2 a h)) - 1); hand number rho = 100 ohm-m, L = 100 m,
           a = 0.01 m, h = 1 m: R = 0.3183 (ln(1414.2) - 1) = 0.3183 x 6.254 = 1.991 ohm.
COMMON     Two identical coupled lines driven by the same field and left open: the solution is the
           common mode of the 2x2 system, V_1 = V_2 = (E/gamma_c) sinh(gamma_c (x - L/2)) /
           cosh(gamma_c L/2) with gamma_c = sqrt((Z + Z_m) Y), and no bond carries current.
MONOTONE   Extending a distributed ribbon from zero to the full exposure of
           examples/row_steady_state_demo.toml, grown symmetrically about the exposure middle,
           lowers |V|max and the AC corrosion density monotonically (the metric of a mitigation
           sweep); grown from one end over the 3 km mitigation demo the sequence is monotone
           as well but starts above the unmitigated case (one-end grounding).
"""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
from typer.testing import CliRunner

from emitool.cli.main import app
from emitool.engine.grounding.greens import horizontal_wire_resistance_sunde
from emitool.engine.lines import mitigation as mit
from emitool.engine.lines import network, pul, tl
from emitool.io import loader
from emitool.io.tomlw import dump_toml

Z_PUL = 0.10e-3 + 0.61e-3j
Y_PUL = 0.027e-3 + 0.015e-3j


def test_sunde_hand_number_and_ribbon_conductance():
    r = horizontal_wire_resistance_sunde(100.0, 100.0, 0.01, 1.0)
    assert r == pytest.approx(100.0 / (np.pi * 100.0) * (np.log(200.0 / np.sqrt(0.02)) - 1.0), rel=1e-12)
    assert r == pytest.approx(1.991, abs=2e-3)
    g, src = mit.ribbon_conductance(100.0, radius_m=0.01, depth_m=1.0, rho_ohm_m=100.0)
    assert src == "sunde" and g == pytest.approx(1.0 / (1.991 * 100.0), rel=2e-3)


def test_two_identical_coupled_lines_common_mode_closed_form():
    length = 30000.0  # gamma_c L ~ 5: the ends are saturated and the mutual changes the answer by tens of percent
    e = 0.3 * np.exp(0.4j)
    z_m = 0.05e-3 + 0.38e-3j
    segs = [tl.Segment(10000.0, Z_PUL, Y_PUL, e) for _ in range(3)]
    line = network.CoupledLine(0.0, length, Z_PUL, z_m, Y_PUL, ((0.0, length, e),), ((0.0, 1.0), (15000.0, 1.0), (30000.0, 1.0)))
    sol = network.solve_coupled_lines(segs, [line])
    gamma_c, _ = pul.propagation(Z_PUL + z_m, Y_PUL)
    x = np.linspace(0.0, length, 61)
    v_ref = tl.uniform_open_line_potential(e, gamma_c, length, x)
    v_p = sol.profile(x)[1]
    v_r = sol.line_profile(0, x)[1]
    assert np.max(np.abs(v_p - v_ref)) < 1e-9 * np.max(np.abs(v_ref))
    assert np.max(np.abs(v_r - v_ref)) < 1e-9 * np.max(np.abs(v_ref))
    assert np.max(np.abs(sol.lines[0].bond_currents_a)) < 1e-9 * np.max(np.abs(sol.segment_start_currents))
    # the common-mode gamma is not the single-line gamma: the mutual matters
    gamma_s, _ = pul.propagation(Z_PUL, Y_PUL)
    v_single = tl.uniform_open_line_potential(e, gamma_s, length, x)
    assert np.max(np.abs(v_single - v_ref)) > 1e-1 * np.max(np.abs(v_ref))


# --------------------------------------------------------------------------------------
# Examples: mitigation demo end to end, monotone sweeps, fault and combined modes
# --------------------------------------------------------------------------------------
def _write_case(tmp_path, examples_dir, data, name="case.toml", sidecar="row_fault_demo_pipe.csv"):
    shutil.copy(examples_dir / sidecar, tmp_path / sidecar)
    p = tmp_path / name
    p.write_text(dump_toml(data), encoding="utf-8")
    return p


def _unmitigated_demo(tmp_path, examples_dir):
    data = loader.read_toml(examples_dir / "row_mitigation_demo.toml")
    data["mitigation"] = []
    return _write_case(tmp_path, examples_dir, data, "unmitigated.toml", "row_mitigation_demo_pipe.csv")


def test_mitigation_demo_end_to_end(examples_dir, tmp_path):
    case = examples_dir / "row_mitigation_demo.toml"
    r = CliRunner().invoke(app, ["run", str(case), "--out", str(tmp_path), "--json"])
    assert r.exit_code == 0, r.output
    s = json.loads(r.output)
    els = {e["name"]: e for e in s["mitigation"]}
    assert {e["kind"] for e in els.values()} == {"ribbon", "decoupler"}
    ribbons = [e for e in els.values() if e["kind"] == "ribbon"]
    assert ribbons and all(e["conductance_source"] == "sunde" for e in ribbons)
    zn = ribbons[0]
    r_sunde = horizontal_wire_resistance_sunde(100.0, zn["end_m"] - zn["start_m"], 0.008, 1.2)  # top layer at 1.2 m depth
    assert zn["conductance_s_per_m"] == pytest.approx(1.0 / (r_sunde * (zn["end_m"] - zn["start_m"])), rel=1e-12)
    assert zn["resistance_ohm"] == pytest.approx(r_sunde, rel=1e-12)
    # the decouplers at the pipe ends: current to earth = V_end / R from the profile
    prof = s["profile"]
    for e in els.values():
        if e["kind"] == "decoupler":
            k = int(np.argmin(np.abs(np.asarray(prof["chainage_m"]) - e["chainage_m"])))
            assert e["current_to_earth_a"]["magnitude"] == pytest.approx(prof["v_mag"][k] / e["resistance_ohm"], rel=1e-9)
    # the same exposure without mitigation fails both thresholds; the mitigated case passes them
    r0 = CliRunner().invoke(app, ["run", str(_unmitigated_demo(tmp_path, examples_dir)), "--out", str(tmp_path / "base"), "--json"])
    assert r0.exit_code == 0, r0.output
    s0 = json.loads(r0.output)
    assert s["v_max_v"] < 0.5 * s0["v_max_v"]
    assert s["ac_corrosion"]["current_density_max_a_per_m2"] < 0.5 * s0["ac_corrosion"]["current_density_max_a_per_m2"]
    assert s0["all_criteria_pass"] is False and s["all_criteria_pass"] is True
    # text summary, dataset, report
    r = CliRunner().invoke(app, ["run", str(case), "--out", str(tmp_path)])
    assert r.exit_code == 0 and "mitigation" in r.output and "sunde" in r.output
    run_dir = tmp_path / s["run_id"]
    from emitool.results import store

    ds = store.load_dataset(run_dir / "result.nc")
    try:
        assert ds.sizes["element"] == len(els)
        assert set(json.loads(ds.attrs["mitigation_json"]).keys()) >= set(els)
        assert np.allclose(np.sort(ds["mitigation_current_a"].values), np.sort([e["current_to_earth_a"]["magnitude"] for e in els.values()]))
    finally:
        ds.close()
    r = CliRunner().invoke(app, ["report", str(run_dir)])
    assert r.exit_code == 0, r.output
    html = (run_dir / "report.html").read_text(encoding="utf-8")
    assert "Mitigation" in html and all(nm in html for nm in els)


def test_symmetric_ribbon_growth_on_steady_state_demo_is_monotone_from_zero(examples_dir, tmp_path):
    """MONOTONE (module docstring) on examples/row_steady_state_demo.toml: a
    distributed ribbon of 2e-3 S/m grown from length 0 (the unmitigated case) to the full 500 m
    exposure. The ribbon is grown symmetrically about the exposure middle (250 m), so the potential
    zero of the symmetric exposure stays put and every step only adds leakage: |V|max and the AC
    corrosion density then fall monotonically from the unmitigated value, the driving field is
    unchanged, and the full ribbon gives the largest reduction.

    Why symmetric: grown from one end, the first steps ground that end only, move the potential
    zero towards it and raise the far end above the unmitigated |V|max (see the one-ended sweep
    below and docs/mitigation.md); the monotone decrease from zero holds for the symmetric
    growth. The total reduction on this 500 m exposure is small (about 0.5 %): gamma L is well
    below 1, so the pipe is a voltage source E L with the internal impedance Z L of about 0.34 ohm
    and the ribbon (1 S to earth in total, most of it where V is near zero) barely loads it; the
    steps are nevertheless 1e-5 V and larger against a 1e-12 relative solve, so the ordering is a
    real test of the physics and not of round-off."""
    base = loader.read_toml(examples_dir / "row_steady_state_demo.toml")
    mid = 250.0
    halves = [0.0, 25.0, 50.0, 100.0, 150.0, 200.0, 250.0]
    v, j, e = [], [], []
    for h in halves:
        ribbon = [] if h == 0.0 else [{"name": "zn", "kind": "ribbon", "model": "distributed", "start_m": mid - h, "end_m": mid + h, "conductance_s_per_m": 2.0e-3}]
        p = _write_case(tmp_path, examples_dir, {**base, "mitigation": ribbon}, f"sym_{h:g}.toml")
        r = CliRunner().invoke(app, ["run", str(p), "--out", str(tmp_path / f"out_{h:g}"), "--json"])
        assert r.exit_code == 0, r.output
        s = json.loads(r.output)
        assert len(s["mitigation"]) == (0 if h == 0.0 else 1)
        v.append(s["v_max_v"])
        j.append(s["ac_corrosion"]["current_density_max_a_per_m2"])
        e.append(s["e_max_v_per_km"])
    assert v[0] > 3.0 and j[0] > 8.0  # the unmitigated demo numbers (3.58 V, 8.08 A/m2)
    assert all(b < a - 1e-6 for a, b in zip(v, v[1:], strict=False)), v
    assert all(b < a - 1e-6 for a, b in zip(j, j[1:], strict=False)), j
    assert all(x == pytest.approx(e[0], rel=1e-12) for x in e)  # the driving field does not depend on the ribbon
    assert v[-1] < 0.997 * v[0] and j[-1] < 0.997 * j[0]  # the full ribbon takes about 0.5 % off a stiff short exposure
    # the steps grow with the ribbon: the outer parts of the exposure, where |V| is largest, leak most
    dv = [a - b for a, b in zip(v, v[1:], strict=False)]
    assert all(b > a for a, b in zip(dv, dv[1:], strict=False)), dv


def test_ribbon_extension_lowers_voltage_and_density_monotonically(examples_dir, tmp_path):
    """A distributed ribbon of given conductance grown from the pipe start over the 3 km exposure
    of the mitigation demo (open pipe ends, no decouplers): |V|max and the AC corrosion density fall
    monotonically with the ribbon length and the full-length ribbon beats the unmitigated pipe. A
    short ribbon at one end alone raises the far-end voltage above the unmitigated value (the pipe
    is then grounded at one end only), which is why the full exposure is the design target and why
    the monotone decrease from zero is tested with the symmetric growth above."""
    base = loader.read_toml(examples_dir / "row_mitigation_demo.toml")
    data = {**base, "mitigation": [{"name": "zn", "kind": "ribbon", "model": "distributed", "start_m": 0.0, "end_m": 300.0, "conductance_s_per_m": 2.0e-3}]}
    p = _write_case(tmp_path, examples_dir, data, sidecar="row_mitigation_demo_pipe.csv")
    values = [300.0, 600.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0]
    r = CliRunner().invoke(app, ["sweep", str(p), "mitigation.zn.end_m", ",".join(f"{v:g}" for v in values), "--json"])
    assert r.exit_code == 0, r.output
    rows = json.loads(r.output)["rows"]
    assert [row["value"] for row in rows] == values
    v = [row["v_max_v"] for row in rows]
    j = [row["j_ac_max_a_per_m2"] for row in rows]
    e = [row["e_max_v_per_km"] for row in rows]
    assert all(b < a for a, b in zip(v, v[1:], strict=False))
    assert all(b < a for a, b in zip(j, j[1:], strict=False))
    assert all(x == pytest.approx(e[0]) for x in e)  # the driving field does not depend on the ribbon
    r0 = CliRunner().invoke(app, ["run", str(_unmitigated_demo(tmp_path, examples_dir)), "--out", str(tmp_path / "base"), "--json"])
    s0 = json.loads(r0.output)
    assert v[-1] < s0["v_max_v"] and j[-1] < s0["ac_corrosion"]["current_density_max_a_per_m2"]
    assert v[0] > s0["v_max_v"]  # one-end grounding: the far end rises
    # conductance and decoupler resistance sweeps address the element by name as well
    r = CliRunner().invoke(app, ["sweep", str(p), "mitigation.zn.conductance_s_per_m", "1e-3,4e-3", "--json"])
    assert r.exit_code == 0, r.output
    rows = json.loads(r.output)["rows"]
    assert rows[1]["v_max_v"] != rows[0]["v_max_v"] and "j_ac_max_a_per_m2" in rows[0]
    data2 = {**base, "mitigation": [{"name": "ssd", "kind": "decoupler", "chainage_m": 0.0, "resistance_ohm": 5.0}, {"name": "ssd2", "kind": "decoupler", "chainage_m": 3000.0, "resistance_ohm": 5.0}]}
    p2 = _write_case(tmp_path, examples_dir, data2, "dec.toml", sidecar="row_mitigation_demo_pipe.csv")
    r = CliRunner().invoke(app, ["sweep", str(p2), "mitigation.ssd2.resistance_ohm", "1,10", "--json"])
    assert r.exit_code == 0, r.output
    rows = json.loads(r.output)["rows"]
    assert rows[0]["v_max_v"] != rows[1]["v_max_v"]
    # the text table carries the three sizing metrics
    r = CliRunner().invoke(app, ["sweep", str(p), "mitigation.zn.end_m", "1500,3000"])
    assert r.exit_code == 0 and all(k in r.output for k in ("v_max_v", "e_max_v_per_km", "j_ac_max_a_per_m2"))
    # an unknown element name is a clear error
    r = CliRunner().invoke(app, ["sweep", str(p), "mitigation.nothere.end_m", "1500"])
    assert r.exit_code == 1 and "nothere" in r.output


def test_fault_and_combined_modes_accept_mitigation(examples_dir, tmp_path):
    fault = loader.read_toml(examples_dir / "row_fault_demo.toml")
    data = {**fault, "mitigation": [
        {"name": "ssd_west", "kind": "decoupler", "chainage_m": 0.0, "resistance_ohm": 1.0},
        {"name": "ssd_east", "kind": "decoupler", "chainage_m": 500.0, "resistance_ohm": 1.0},
        {"name": "zn", "kind": "ribbon", "model": "distributed", "start_m": 150.0, "end_m": 350.0, "resistance_to_earth_ohm": 0.5},
    ]}
    p = _write_case(tmp_path, examples_dir, data, "fault.toml")
    r = CliRunner().invoke(app, ["run", str(p), "--out", str(tmp_path), "--json"])
    assert r.exit_code == 0, r.output
    s = json.loads(r.output)
    r0 = CliRunner().invoke(app, ["run", str(examples_dir / "row_fault_demo.toml"), "--out", str(tmp_path / "base"), "--json"])
    s0 = json.loads(r0.output)
    assert s["mode"] == "fault" and len(s["mitigation"]) == 3 and s["v_max_v"] < s0["v_max_v"]
    zn = next(e for e in s["mitigation"] if e["name"] == "zn")
    assert zn["conductance_source"] == "resistance_to_earth_ohm" and zn["conductance_s_per_m"] == pytest.approx(1.0 / (0.5 * 200.0))
    # shield_model = "fault_ladder" with a coupled ribbon
    fc = loader.read_toml(examples_dir / "fault_ladder_demo.toml")
    pipe_len = None
    for c in fc["conductors"]:
        if c["kind"] == "pipe" and "geometry" in c:
            pts = np.asarray(c["geometry"]["points_m"], float)
            pipe_len = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
    if pipe_len is None:
        pipe_len = 500.0
    # ribbon 1.0 m beside the axis of the 0.4318 m pipe at 1.2 m depth (centre distance 1.04 m, outside the steel)
    data_fc = {**fc, "mitigation": [{"name": "zn", "kind": "ribbon", "model": "coupled", "start_m": 0.0, "end_m": pipe_len, "radius_m": 0.008, "depth_m": 1.2, "offset_m": 1.0, "material": {"sigma_c": 1.67e7, "mu_r": 1.0}, "bond_resistance_ohm": 0.05, "bond_spacing_m": 100.0}]}
    for c in data_fc["conductors"]:
        if "geometry_file" in c:
            shutil.copy(examples_dir / c["geometry_file"], tmp_path / c["geometry_file"])
    pfc = tmp_path / "fault_ladder.toml"
    pfc.write_text(dump_toml(data_fc), encoding="utf-8")
    r = CliRunner().invoke(app, ["run", str(pfc), "--out", str(tmp_path), "--json"])
    assert r.exit_code == 0, r.output
    s = json.loads(r.output)
    assert s["shield_model"] == "fault_ladder" and s["mitigation"][0]["model"] == "coupled" and s["mitigation"][0]["ribbon_profile"]["chainage_m"]
    run_dir = tmp_path / s["run_id"]
    r = CliRunner().invoke(app, ["report", str(run_dir)])
    assert r.exit_code == 0, r.output
    assert "Ribbon potential" in (run_dir / "report.html").read_text(encoding="utf-8")
    # combined mode: the inductive part carries the mitigation
    comb = loader.read_toml(examples_dir / "fault_combined_demo.toml")
    data_c = {**comb, "mitigation": [{"name": "ssd_end", "kind": "decoupler", "chainage_m": 500.0, "resistance_ohm": 1.0}, {"name": "ssd_start", "kind": "decoupler", "chainage_m": 0.0, "resistance_ohm": 1.0}]}
    pc = tmp_path / "combined.toml"
    pc.write_text(dump_toml(data_c), encoding="utf-8")
    r = CliRunner().invoke(app, ["run", str(pc), "--out", str(tmp_path), "--json"])
    assert r.exit_code == 0, r.output
    s = json.loads(r.output)
    r0 = CliRunner().invoke(app, ["run", str(examples_dir / "fault_combined_demo.toml"), "--out", str(tmp_path / "base"), "--json"])
    s0 = json.loads(r0.output)
    assert s["inductive"]["mitigation"][0]["name"] == "ssd_end" and s["inductive"]["v_max_v"] < s0["inductive"]["v_max_v"]
