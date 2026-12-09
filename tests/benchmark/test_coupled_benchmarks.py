"""Phase 9b item C benchmarks: the coupled conductive fault case end to end.

* the example ``fault_coupled_demo.toml`` runs through the CLI with the dataset, the JSON summary
  (coupled and superposed values side by side, ribbon conductive current, pipe leakage profile,
  appurtenance touch values, solve time) and the HTML report with the coupled-against-superposed
  figure;
* ``coupling = "superposition"`` reproduces the superposition model (``combined.combined_fault``)
  on the combined demo;
* the coupled solve of the combined demo (well coated pipe, no ribbon) stays within a small band
  of the superposition, the pipe leakage balances, and the N-layer kernel path runs (three-layer
  soil) with KCL intact;
* the pipe piece length is a converged numerical control on the example;
* the example's coupled solve time is reported and bounded.
"""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
from typer.testing import CliRunner

from emitool.cli.main import app
from emitool.engine.combined import combined_fault
from emitool.engine.coupled import coupled_fault
from emitool.io import loader
from emitool.results import store

runner = CliRunner()


@pytest.fixture(scope="module")
def eng_demo(examples_dir):
    return loader.to_engine(loader.load_case(examples_dir / "fault_coupled_demo.toml"))


@pytest.fixture(scope="module")
def eng_combined(examples_dir):
    return loader.to_engine(loader.load_case(examples_dir / "fault_combined_demo.toml"))


def test_coupled_example_end_to_end(examples_dir, tmp_path):
    r = runner.invoke(app, ["run", str(examples_dir / "fault_coupled_demo.toml"), "--out", str(tmp_path), "--json", "--report"])
    assert r.exit_code == 0, r.output
    s = json.loads(r.output)
    assert s["kind"] == "fault_combined" and s["coupling"] == "coupled"
    assert s["coating_stress_max_v"] > 0 and s["superposition"]["coating_stress_max_v"] > 0
    assert s["coating_stress_max_v"] < s["superposition"]["coating_stress_max_v"]
    assert s["touch_max_v"] > 0 and s["superposition"]["touch_max_v"] > 0
    assert s["grounding"]["resistance_ohm"] > 0 and s["gpr_v"] > 0
    assert s["ribbons"] and s["ribbons"][0]["current_to_earth_a"]["magnitude"] > 0
    assert s["appurtenances"] and all(a["touch_v"] >= 0 and a["touch_superposed_v"] >= 0 for a in s["appurtenances"])
    assert len(s["pipe_leakage"]["start_m"]) == len(s["pipe_leakage"]["leakage_a"]) > 10
    assert s["timing"]["solve_time_s"] >= 0 and s["n_unknowns"] > 100
    names = {c["name"] for c in s["criteria"]}
    assert {"fault_coating_stress_v", "fault_touch_v_ieee80", "fault_touch_appurtenance_v_ieee80"} <= names
    run_dir = tmp_path / s["run_id"]
    assert (run_dir / "result.nc").exists()
    ds = store.load_dataset(run_dir / "result.nc")
    try:
        for name in ("coating_stress_v", "coating_stress_superposed_v", "touch_v", "touch_superposed_v", "v_mag", "v_mag_inductive", "earth_potential_mag", "earth_potential_superposed_mag", "pipe_leakage_a", "leakage_a", "segment_kind"):
            assert name in ds, name
        assert ds.attrs["coupling"] == "coupled"
        assert np.allclose(ds["coating_stress_v"].values, s["profile"]["coating_stress_v"])
        assert np.allclose(ds["coating_stress_superposed_v"].values, s["profile"]["coating_stress_superposed_v"])
    finally:
        ds.close()
    html = (run_dir / "report.html").read_text(encoding="utf-8")
    assert "Coupled against superposed coating stress" in html
    assert "Appurtenances" in html and "Ribbon conductive currents" in html
    # the text summary of the CLI names both values
    r2 = runner.invoke(app, ["run", str(examples_dir / "fault_coupled_demo.toml"), "--out", str(tmp_path)])
    assert r2.exit_code == 0, r2.output
    assert "superposed" in r2.output and "coupled" in r2.output and "appurtenance" in r2.output


def test_combined_profile_figure_labels_the_pipe_profile_by_coupling(eng_demo, eng_combined):
    """``store.combined_dataset`` writes the coupled pipe profile into ``v_mag`` for coupled runs
    (the inductive one into ``v_mag_inductive``), so the combined fault profile figure labels the
    lines by the run's coupling: coupled runs show '|V| pipe (coupled)' with the inductive profile
    as a second line, superposition runs '|V| pipe (inductive)' only."""
    from emitool.results import plots

    res = coupled_fault(eng_demo)
    figs = dict(plots.combined_figures(store.combined_dataset(res, {}, []), store.combined_summary(res)))
    lines = {ln.get_label(): ln for ln in figs["Combined fault profile"].axes[0].get_lines()}
    assert "|V| pipe (coupled)" in lines and "|V| pipe (inductive)" in lines
    assert np.allclose(lines["|V| pipe (coupled)"].get_ydata(), np.abs(res.profile_v))
    assert np.allclose(lines["|V| pipe (inductive)"].get_ydata(), np.abs(res.lef.profile_v))
    sup = combined_fault(eng_combined)
    figs = dict(plots.combined_figures(store.combined_dataset(sup, {}, []), store.combined_summary(sup)))
    labels = [ln.get_label() for ln in figs["Combined fault profile"].axes[0].get_lines()]
    assert "|V| pipe (inductive)" in labels and not any("coupled" in lb for lb in labels)
    plots._plt().close("all")


def test_superposition_switch_reproduces_the_superposition_model(
    examples_dir, tmp_path, eng_combined
):
    text = (examples_dir / "fault_combined_demo.toml").read_text(encoding="utf-8").replace('mode = "fault_combined"', 'mode = "fault_combined"\ncoupling = "superposition"')
    p = tmp_path / "sup.toml"
    p.write_text(text, encoding="utf-8")
    r = runner.invoke(app, ["run", str(p), "--out", str(tmp_path), "--json"])
    assert r.exit_code == 0, r.output
    s = json.loads(r.output)
    assert s["coupling"] == "superposition"
    ref = combined_fault(eng_combined)
    assert s["coating_stress_max_v"] == pytest.approx(ref.coating_stress_max_v, rel=1e-9)
    assert s["touch_max_v"] == pytest.approx(ref.touch_max_v, rel=1e-9)
    assert "superposition" not in s


def test_well_coated_pipe_is_a_short_floating_electrode(eng_combined):
    """The combined demo (500 m, 1e5 ohm m2 coating, no ribbon, gamma L = 0.07) with the EMF off:
    KCL of a short floating pipe with the uniform coating admittance Y = G + j omega C, the
    coating conductance leaking to the local earth potential and the capacitance to remote earth,
    gives ``int (Y V - G phi) dx = 0``, so the pipe metal sits at ``V = (G / Y) mean(phi)`` (closed
    form, met to 1e-3 with the trapezoid mean over the 5 m profile; 1.2e-5 measured 2026-12-08)
    and is nearly uniform. With the EMF on, that collected potential (1231 V against a 7634 V peak
    of the footing's field at the pipe depth) lowers the coating stress at the footing well below
    the superposition (13.9 % measured), while the footing GPR barely moves (the pipe draws about
    9 A of 6000 A)."""
    con = coupled_fault(eng_combined, inductive_scale=0.0)
    c = con.lef.pul.g_s_per_m / con.lef.pul.y_s_per_m
    x = con.profile_x_m
    v_closed = c * np.trapezoid(con.earth_potential_v, x) / (x[-1] - x[0])
    assert abs(np.mean(con.profile_v) - v_closed) <= 1e-3 * abs(v_closed)
    assert np.max(np.abs(con.profile_v)) - np.min(np.abs(con.profile_v)) <= 1e-3 * abs(v_closed)
    assert abs(v_closed) > 0.1 * np.max(np.abs(con.earth_potential_v))
    res = coupled_fault(eng_combined)
    sup = res.superposition
    rel = (sup.coating_stress_max_v - res.coating_stress_max_v) / sup.coating_stress_max_v
    assert 0.05 < rel < 0.25
    assert abs(np.sum(res.pipe_leakage_a) + res.current_balance["remote_earth_total_a"]) <= 1e-9 * abs(res.earth_current_a)
    assert res.gpr_v == pytest.approx(sup.gpr_v, rel=1e-3)  # the coated pipe barely loads the footing


def test_three_layer_soil_runs_through_the_layered_kernel(eng_combined):
    from emitool.engine.models import SoilModel

    soil = SoilModel((100.0, 30.0, 300.0), (0.8, 3.0))
    eng = replace(eng_combined, soil=soil, extras={**eng_combined.extras, "line_rho_ohm_m": 100.0, "pipe_segment_m": 10.0})
    res = coupled_fault(eng)
    assert res.segmentation.n > 0 and res.soil.kind == "layered"
    bal = res.current_balance
    assert abs(bal["residual_a"]) <= 1e-10 * abs(res.earth_current_a)
    assert res.coating_stress_max_v > 0


def test_pipe_piece_length_is_converged(eng_demo):
    """The documented default of 5 m against 2.5 m pieces on the example (docs/combined.md table:
    3.2e-4 on the coating stress maximum, 5.5e-3 on the ribbon's net current, 7.7e-4 on its gross
    current, 1.0 % on the rod test station's touch voltage, 4.3e-4 on the ungrounded one's)."""
    default = coupled_fault(eng_demo)
    assert default.pipe_segment_m == 5.0
    fine = coupled_fault(replace(eng_demo, extras={**eng_demo.extras, "pipe_segment_m": 2.5}))
    assert fine.n_unknowns > 1.5 * default.n_unknowns
    assert abs(default.coating_stress_max_v - fine.coating_stress_max_v) <= 2e-3 * fine.coating_stress_max_v
    assert abs(default.touch_max_v - fine.touch_max_v) <= 2e-3 * fine.touch_max_v
    rd, rf = default.ribbons[0], fine.ribbons[0]
    assert abs(rd.current_to_earth_a - rf.current_to_earth_a) <= 1e-2 * abs(rf.current_to_earth_a)
    assert abs(rd.current_gross_a - rf.current_gross_a) <= 2e-3 * rf.current_gross_a
    for ad, af in zip(default.appurtenances, fine.appurtenances, strict=True):
        assert abs(ad.touch_v - af.touch_v) <= (2e-2 if ad.ground == "electrode" else 1e-3) * af.touch_v


def test_example_solve_time(eng_demo):
    """The example's coupled solve: 388 unknowns, a fraction of a second (about 0.05 s in all and
    0.008 s in the dense complex solve, measured 2026-12-08 on a 16-thread machine with one BLAS
    thread)."""
    res = coupled_fault(eng_demo)
    assert res.n_unknowns > 100
    assert res.timing["solve_time_s"] < 20.0
    assert res.timing["total_s"] < 60.0
    assert res.timing["solve_time_s"] <= res.timing["total_s"]
    s = res.summary()
    assert s["timing"]["solve_time_s"] == res.timing["solve_time_s"] and s["n_unknowns"] == res.n_unknowns
