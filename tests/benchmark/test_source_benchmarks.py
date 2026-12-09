"""Source model consistency on the example cases (Phase 5 follow-on).

* Given-current reproduction: the LEF result of the steady-state ROW circuit wired through the
  source model is identical (1e-12 on |V|) to the same case energized with the currents the source
  solve produced, entered as given currents. The source model is only a different way of stating
  the phase currents; the LEF engine must not see any difference.
* ``[fault_ladder]`` consistency: the fault example rewritten with a source model hands
  i_from_terminal_1 and i_from_terminal_2 from the source solve to the ladder, so the ladder's
  fault current equals the source model's total fault current, in the inductive run and in the
  standalone ladder mode.
* Fault with pre-fault load currents: the engine integrates the phasor set the source solve
  produced (the fault phasor keeps its solved angle against the unfaulted phases), so the section
  currents equal summary["source"]["currents_a"], the engine's shield current equals the Kron-factor
  value of the solve, and the physically identical given-current case (the same set rigidly rotated
  so that I_f is the 0 deg reference) gives the same |V| profile.
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
from typer.testing import CliRunner

from emitool.cli.main import _execute, _write_run, app
from emitool.io import loader, schema
from emitool.results import store


def _engine(data: dict, path):
    cf = schema.validate_case_dict(data)
    loaded = loader.LoadedCase(cf, path, schema.case_sha256(cf))
    return loaded, loader.to_engine(loaded)


def test_given_current_reproduction_of_the_source_solve(examples_dir):
    path = examples_dir / "row_source_model_demo.toml"
    base = loader.read_toml(path)
    loaded, eng = _engine(base, path)
    summary_src, _, _ = _execute(loaded, eng, "src")
    src = summary_src["source"]
    assert src["model"] == "voltage_impedance" and src["line_length_source"] == "case file"
    currents = src["currents_a"]
    assert set(currents) == {"phase_a", "phase_b", "phase_c"}
    # the 138 kV circuit with the demo load carries of the order of a thousand amps
    assert 500.0 < currents["phase_a"]["magnitude"] < 2000.0
    # the shield current implied by the Kron reduction is reported and the LEF engine computed the same
    assert "shield_w" in src["shield_currents_a"]
    sec0 = summary_src["sections"][0]
    assert sec0["currents_a"]["shield_w"]["magnitude"] == pytest.approx(src["shield_currents_a"]["shield_w"]["magnitude"], rel=1e-6)
    # rewire with the same currents entered as given phasors
    given = copy.deepcopy(base)
    del given["energization"]["source"]
    given["energization"]["currents"] = [{"conductor": nm, "magnitude_a": c["magnitude"], "angle_deg": c["angle_deg"]} for nm, c in currents.items()]
    loaded_g, eng_g = _engine(given, path)
    summary_g, _, _ = _execute(loaded_g, eng_g, "given")
    assert "source" not in summary_g
    v_src = np.asarray(summary_src["profile"]["v_mag"])
    v_g = np.asarray(summary_g["profile"]["v_mag"])
    assert v_src.shape == v_g.shape and np.allclose(v_src, v_g, rtol=1e-12, atol=0.0)
    assert summary_src["v_max_v"] == pytest.approx(summary_g["v_max_v"], rel=1e-12)
    assert summary_src["e_max_v_per_km"] == pytest.approx(summary_g["e_max_v_per_km"], rel=1e-12)
    assert any(n.startswith("source model:") for n in summary_src["notes"])
    assert not any(n.startswith("source model:") for n in summary_g["notes"])


def test_fault_with_pre_fault_load_reaches_the_engine_as_solved(examples_dir):
    """Steady-state ROW example switched to a bolted mid-line fault with the terminal-2 load kept:
    the unfaulted phases carry their pre-fault current and I_f sits about 80 deg from the EMF
    reference. The engine must see exactly the solved set; a given-current case states the same set
    rotated rigidly so that I_f is at 0 deg (a given total_fault_a is the reference phasor), and |V|,
    |E| and the shield current magnitude are invariant under that rotation."""
    path = examples_dir / "row_source_model_demo.toml"
    data = loader.read_toml(path)
    data["energization"]["mode"] = "fault"
    data["energization"]["fault"] = {"faulted_phase": "phase_a", "split_factor": 0.6}
    data["energization"]["source"]["fault_chainage_m"] = 10000.0
    data["energization"]["source"]["fault_impedance_ohm"] = {"r": 0.0, "x": 0.0}
    data["criteria"] = {"fault_coating_stress_v": 3000.0, "fault_structural_v": 5000.0, "fault_clearing_s": 0.5, "body_mass_kg": 70}
    loaded, eng = _engine(data, path)
    summary, _, _ = _execute(loaded, eng, "src-fault")
    src = summary["source"]
    i_f = src["fault"]["i_fault_a"]
    assert abs(i_f["angle_deg"]) > 10.0 and src["currents_a"]["phase_b"]["magnitude"] > 100.0

    def phasor(p):
        return p["magnitude"] * np.exp(1j * np.radians(p["angle_deg"]))

    sec0 = summary["sections"][0]["currents_a"]
    for nm in ("phase_a", "phase_b", "phase_c"):
        assert phasor(sec0[nm]) == pytest.approx(phasor(src["currents_a"][nm]), rel=1e-9)
    # the engine's computed shield current is the Kron-factor value of the solve, angle included
    assert phasor(sec0["shield_w"]) == pytest.approx(phasor(src["shield_currents_a"]["shield_w"]), rel=1e-6)
    # the physically identical given-current case
    rot = -i_f["angle_deg"]
    given = copy.deepcopy(data)
    del given["energization"]["source"]
    given["energization"]["fault"]["total_fault_a"] = i_f["magnitude"]
    given["energization"]["currents"] = [{"conductor": nm, "magnitude_a": c["magnitude"], "angle_deg": c["angle_deg"] + rot} for nm, c in src["currents_a"].items() if nm != "phase_a"]
    loaded_g, eng_g = _engine(given, path)
    summary_g, _, _ = _execute(loaded_g, eng_g, "given-fault")
    assert "source" not in summary_g
    assert summary["v_max_v"] == pytest.approx(summary_g["v_max_v"], rel=1e-9)
    assert summary["e_max_v_per_km"] == pytest.approx(summary_g["e_max_v_per_km"], rel=1e-9)
    assert np.allclose(summary["profile"]["v_mag"], summary_g["profile"]["v_mag"], rtol=1e-9, atol=1e-9 * summary["v_max_v"])  # |V| crosses zero along the pipe
    assert sec0["shield_w"]["magnitude"] == pytest.approx(summary_g["sections"][0]["currents_a"]["shield_w"]["magnitude"], rel=1e-9)
    # and the given case is itself rotated by exactly -angle(I_f): the shield phasor too
    assert phasor(summary_g["sections"][0]["currents_a"]["shield_w"]) == pytest.approx(phasor(sec0["shield_w"]) * np.exp(1j * np.radians(rot)), rel=1e-6)


def test_source_model_feeds_the_fault_ladder(examples_dir, tmp_path):
    path = examples_dir / "fault_source_model_demo.toml"
    r = CliRunner().invoke(app, ["run", str(path), "--out", str(tmp_path), "--json"])
    assert r.exit_code == 0, r.output
    s = json.loads(r.output)
    assert s["kind"] == "inductive_lef" and s["shield_model"] == "fault_ladder"
    src = s["source"]
    flt = src["fault"]
    assert flt["faulted_phase"] == "phase_a"
    assert flt["chainage_source"].startswith("[fault_ladder] fault tower")
    assert flt["chainage_m"] == pytest.approx(50 * 300.0)
    i1, i2, i_f = flt["i_from_terminal_1_a"]["magnitude"], flt["i_from_terminal_2_a"]["magnitude"], flt["i_fault_a"]["magnitude"]
    assert i1 > 0 and i2 > 0 and 1000.0 < i_f < 50000.0
    # the ladder received the two contributions from the source solve
    fc = s["fault_ladder"]
    assert fc["i_from_terminal_1_a"] == pytest.approx(i1, rel=1e-12)
    assert fc["i_from_terminal_2_a"] == pytest.approx(i2, rel=1e-12)
    assert fc["fault_current_a"] == pytest.approx(i_f, rel=1e-12)
    # KCL in the phasor domain, not only in magnitude
    c1 = i1 * np.exp(1j * np.radians(flt["i_from_terminal_1_a"]["angle_deg"]))
    c2 = i2 * np.exp(1j * np.radians(flt["i_from_terminal_2_a"]["angle_deg"]))
    assert abs(c1 + c2) == pytest.approx(i_f, rel=1e-9)
    # the exposure faces the terminal-1 side of the fault: the section phase current is I_1
    assert s["sections"][0]["currents_a"]["phase_a"]["magnitude"] == pytest.approx(i1, rel=1e-9)
    # text summary carries the source line
    r2 = CliRunner().invoke(app, ["run", str(path), "--out", str(tmp_path)])
    assert r2.exit_code == 0, r2.output
    assert "source model:" in r2.output
    # standalone ladder mode gives the same fault current from the same source solve
    text = path.read_text(encoding="utf-8").replace('mode = "inductive_lef"', 'mode = "fault_distribution"')
    case = tmp_path / "fd.toml"
    case.write_text(text, encoding="utf-8")
    r3 = CliRunner().invoke(app, ["run", str(case), "--out", str(tmp_path), "--json"])
    assert r3.exit_code == 0, r3.output
    s3 = json.loads(r3.output)
    assert s3["kind"] == "fault_distribution"
    assert s3["fault_current_a"] == pytest.approx(i_f, rel=1e-12)
    assert s3["source"]["fault"]["i_fault_a"]["magnitude"] == pytest.approx(i_f, rel=1e-12)
    assert s3["split_factor"] == pytest.approx(s["fault_ladder"]["split_factor"], rel=1e-12)


def test_combined_case_takes_the_source_fault_current(examples_dir, tmp_path):
    """fault_combined without [fault_ladder]: the source model's total fault current replaces
    total_fault_a and the split factor from the case scales it into the electrodes, exactly as a
    given fault."""
    path = examples_dir / "fault_combined_demo.toml"
    base = loader.read_toml(path)
    data = copy.deepcopy(base)
    i_total = data["energization"]["fault"].pop("total_fault_a")
    data["energization"]["source"] = {
        "model": "voltage_impedance",
        "line_length_m": 20000.0,
        "terminal_1": {"kind": "source", "voltage_kv_ll": 138.0, "angle_deg": 0.0, "z1_ohm": {"r": 0.5, "x": 5.0}, "z0_ohm": {"r": 1.0, "x": 10.0}},
        "terminal_2": {"kind": "open"},
        "fault_chainage_m": 10000.0,
        "fault_impedance_ohm": {"r": 0.0, "x": 0.0},
    }
    loaded, eng = _engine(data, path)
    summary, _, _ = _execute(loaded, eng, "cmb")
    i_f = summary["source"]["fault"]["i_fault_a"]["magnitude"]
    assert i_f > 0 and i_f != pytest.approx(i_total)
    split = base["energization"]["fault"]["split_factor"]
    assert summary["earth_current_a"] == pytest.approx(split * i_f, rel=1e-9)
    # the same case with the solved current entered as total_fault_a reproduces the result
    given = copy.deepcopy(base)
    given["energization"]["fault"]["total_fault_a"] = i_f
    loaded_g, eng_g = _engine(given, path)
    summary_g, _, _ = _execute(loaded_g, eng_g, "cmb-given")
    assert summary["coating_stress_max_v"] == pytest.approx(summary_g["coating_stress_max_v"], rel=1e-9)
    assert summary["inductive"]["v_max_v"] == pytest.approx(summary_g["inductive"]["v_max_v"], rel=1e-9)


def test_report_carries_the_source_table(examples_dir, tmp_path):
    pytest.importorskip("matplotlib")
    from emitool.results import report

    path = examples_dir / "row_source_model_demo.toml"
    loaded = loader.load_case(path)
    eng = loader.to_engine(loaded)
    run_id = store.new_run_id()
    summary, ds, prov = _execute(loaded, eng, run_id)
    summary["run_id"] = run_id
    _write_run(summary, ds, prov, tmp_path / run_id, store)
    html = report.build_report(tmp_path / run_id).read_text(encoding="utf-8")
    assert "Source model" in html and "terminal 1" in html and "138" in html
    assert f"{summary['source']['currents_a']['phase_a']['magnitude']:.4g}" in html
    # item S: the model name and the charging current with its share are in the table
    assert "charging on" in html and "charging current" in html
    t1 = summary["source"]["terminal_1"]
    assert f"{t1['charging_current_a']['phase_a']['magnitude']:.4g} A ({100.0 * t1['charging_share']['phase_a']:.1f} %)" in html
    assert prov["settings"]["source_model"]["charging"] is True and prov["settings"]["source_model"]["fault_solve"] is None


def test_fault_solve_models_and_charging_on_the_examples(examples_dir):
    """Item S on the shipped examples (the measured numbers).

    Steady-state ROW example (138 kV, 30 km, load at terminal 2): the charging current is 3.9 A of
    the 908 A terminal current at terminal 1 (share 0.43 %, 0.37 % at terminal 2) and lowers the
    series current by 0.11 % against the series-only solve.
    Fault example (one conductor, both terminals sources at the same angle, no pre-fault current):
    full and frozen_prefault coincide to 1e-9 (the radial unloaded identity), charging raises I_f
    by 0.010 % (7693.9 against 7693.1 A).
    ROW example as a bolted mid-line fault with the load kept (pre-fault currents of about 900 A):
    the frozen model gives I_f 2.0 % below the full solve (5108 against 5210 A), moves the
    unfaulted phases by 12 and 5 degrees (4 and 16 % in magnitude) and puts the pipe |V|max 5.7 %
    above the full solve (297 against 281 V); charging changes I_f by 0.012 %."""

    def variant(data, path, tag, **source_fields):
        d = copy.deepcopy(data)
        d["energization"]["source"].update(source_fields)
        loaded, eng = _engine(d, path)
        return _execute(loaded, eng, tag)[0]

    # steady state
    path = examples_dir / "row_source_model_demo.toml"
    base = loader.read_toml(path)
    on = variant(base, path, "on")
    off = variant(base, path, "off", charging=False)
    t1, t2 = on["source"]["terminal_1"], on["source"]["terminal_2"]
    assert on["source"]["charging"] is True and off["source"]["charging"] is False
    assert 0.003 < t1["charging_share"]["phase_a"] < 0.006 and 0.003 < t2["charging_share"]["phase_a"] < 0.006
    assert 3.0 < t1["charging_current_a"]["phase_a"]["magnitude"] < 5.0
    assert all(v == 0.0 for v in off["source"]["terminal_1"]["charging_share"].values())
    i_on, i_off = on["source"]["currents_a"]["phase_a"]["magnitude"], off["source"]["currents_a"]["phase_a"]["magnitude"]
    assert 0.0005 < 1.0 - i_on / i_off < 0.002
    assert "charging on" in on["source"]["headline"] and "charging off" in off["source"]["headline"]
    # the fault example: no pre-fault current, both models agree; charging is a 1e-4 effect
    path_f = examples_dir / "fault_source_model_demo.toml"
    fault = loader.read_toml(path_f)
    full = variant(fault, path_f, "full")
    full_off = variant(fault, path_f, "full-off", charging=False)
    frozen = variant(fault, path_f, "frozen", charging=False, fault_solve="frozen_prefault")
    assert full["source"]["fault_solve"] == "full" and frozen["source"]["fault_solve"] == "frozen_prefault"
    assert "fault solve full" in full["source"]["headline"] and "fault solve frozen_prefault" in frozen["source"]["headline"]
    i_full, i_full_off, i_frozen = (s["source"]["fault"]["i_fault_a"]["magnitude"] for s in (full, full_off, frozen))
    assert i_frozen == pytest.approx(i_full_off, rel=1e-9)
    assert 5e-5 < i_full / i_full_off - 1.0 < 5e-4
    assert full["fault_ladder"]["fault_current_a"] == pytest.approx(i_full, rel=1e-12)
    assert frozen["v_max_v"] == pytest.approx(full_off["v_max_v"], rel=1e-9)
    # the ROW example as a loaded mid-line fault: the frozen model's error
    data = copy.deepcopy(base)
    data["energization"]["mode"] = "fault"
    data["energization"]["fault"] = {"faulted_phase": "phase_a", "split_factor": 0.6}
    data["energization"]["source"]["fault_chainage_m"] = 10000.0
    data["energization"]["source"]["fault_impedance_ohm"] = {"r": 0.0, "x": 0.0}
    data["criteria"] = {"fault_coating_stress_v": 3000.0, "fault_structural_v": 5000.0, "fault_clearing_s": 0.5, "body_mass_kg": 70}
    full = variant(data, path, "row-full", fault_solve="full")
    full_off = variant(data, path, "row-full-off", charging=False)
    frozen = variant(data, path, "row-frozen", charging=False, fault_solve="frozen_prefault")
    i_full, i_full_off, i_frozen = (s["source"]["fault"]["i_fault_a"]["magnitude"] for s in (full, full_off, frozen))
    assert 0.97 < i_frozen / i_full_off < 0.99
    assert 1.03 < frozen["v_max_v"] / full_off["v_max_v"] < 1.08
    assert abs(i_full / i_full_off - 1.0) < 5e-4

    def phasor(p):
        return p["magnitude"] * np.exp(1j * np.radians(p["angle_deg"]))

    for nm, (lo_deg, hi_deg) in (("phase_b", (8.0, 16.0)), ("phase_c", (3.0, 8.0))):
        r = phasor(full_off["source"]["currents_a"][nm]) / phasor(frozen["source"]["currents_a"][nm])
        assert lo_deg < abs(np.degrees(np.angle(r))) < hi_deg, (nm, r)
        assert 1.02 < abs(r) < 1.2, (nm, r)
    # the engine still sees exactly the solved set with the full model (section 1 of the exposure)
    sec0 = full["sections"][0]["currents_a"]
    for nm in ("phase_a", "phase_b", "phase_c"):
        assert phasor(sec0[nm]) == pytest.approx(phasor(full["source"]["currents_a"][nm]), rel=1e-9)
    assert any("full phase-domain fault solve" in n for n in full["source"]["notes"])
