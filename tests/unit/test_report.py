"""Phase 4: plots, HTML/PDF report and the 3-D export from run directories."""

from __future__ import annotations

import json

import pytest

from emitool.cli.main import _execute, _write_run
from emitool.io import loader
from emitool.results import report, store, view3d


def _run(examples_dir, name, out_dir):
    loaded = loader.load_case(examples_dir / name)
    eng = loader.to_engine(loaded)
    run_id = store.new_run_id()
    summary, ds, prov = _execute(loaded, eng, run_id)
    summary["run_id"] = run_id
    _write_run(summary, ds, prov, out_dir / run_id, store)
    return out_dir / run_id


@pytest.mark.parametrize(
    "example", ["soil_wenner_demo.toml", "row_fault_demo.toml", "ieee80_b1_grid.toml"]
)
def test_html_report_from_run_dir(examples_dir, tmp_path, example):
    pytest.importorskip("matplotlib")
    run_dir = _run(examples_dir, example, tmp_path)
    html = report.build_report(run_dir)
    assert html.exists() and html.suffix == ".html"
    text = html.read_text(encoding="utf-8")
    summary = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert summary["run_id"] in text
    assert f"<p class='note'>{report.LIMITATION_NOTE} Run {summary['run_id']}.</p>" in text
    assert text.count("data:image/png;base64,") >= 1
    assert "provenance" in text.lower() and "sha256" in text.lower()
    if summary["kind"] == "inductive_lef":
        assert f"{summary['v_max_v']:.4g}" in text
    if summary["kind"] == "lf_grounding":
        assert f"{summary['resistance_ohm']:.4g}" in text
    pdf = report.build_report(run_dir, pdf=True)
    assert pdf.suffix == ".pdf" and pdf.read_bytes()[:4] == b"%PDF"
    prov = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
    cover = report._pdf_cover_lines(summary, prov)
    assert cover[0].startswith("EMI Tool report: ") and report.LIMITATION_NOTE in cover
    assert len(cover) == 5 + len(summary.get("criteria", [])) + len(summary.get("notes", []))


def test_cli_summary_prints_the_review_note_under_the_criteria(examples_dir, tmp_path):
    """The text summary of a run with criteria closes the criteria table with the review note,
    which the limitation statement of the HTML report and the PDF cover contains."""
    from typer.testing import CliRunner

    from emitool.cli.main import CRITERIA_NOTE, app

    r = CliRunner().invoke(app, ["run", str(examples_dir / "row_fault_demo.toml"), "--out", str(tmp_path)])
    assert r.exit_code == 0, r.output
    lines = r.output.splitlines()
    k = lines.index(CRITERIA_NOTE)
    assert lines[k - 1].rstrip().endswith(("PASS", "FAIL"))
    assert CRITERIA_NOTE in report.LIMITATION_NOTE


def test_source_report_renders_summaries_without_terminal_currents_and_open_terminals(
    examples_dir, tmp_path
):
    """`emitool report <run_dir>` must rebuild the HTML of a source-model run whose summary lacks
    terminal_current_a, charging_current_a, charging_share and terminal_current_sign, and print no
    percentage for the undefined share of an open terminal."""
    pytest.importorskip("matplotlib")
    run_dir = _run(examples_dir, "row_source_model_demo.toml", tmp_path)
    result = run_dir / "result.json"
    summary = json.loads(result.read_text(encoding="utf-8"))
    for key in ("terminal_1", "terminal_2"):
        for drop in ("terminal_current_a", "charging_current_a", "charging_share", "terminal_current_sign"):
            summary["source"][key].pop(drop)
    result.write_text(json.dumps(summary), encoding="utf-8")
    text = report.build_report(run_dir).read_text(encoding="utf-8")
    assert "Source model" in text and "Terminal current sign" not in text
    # an open terminal: the share is null in the summary and named, not a number, in the table
    summary["source"]["terminal_2"]["charging_share"] = {"phase_a": None, "phase_b": None, "phase_c": None}
    summary["source"]["terminal_2"]["charging_current_a"] = {nm: {"magnitude": 2.0, "angle_deg": 90.0} for nm in ("phase_a", "phase_b", "phase_c")}
    summary["source"]["terminal_2"]["terminal_current_sign"] = "positive from the line into terminal 2 (the terminal 1 to terminal 2 series direction)"
    result.write_text(json.dumps(summary), encoding="utf-8")
    text = report.build_report(run_dir).read_text(encoding="utf-8")
    assert "phase_a 2 A (open terminal, no share)" in text and "Terminal current sign: terminal 2" in text
    assert "e+1" not in text.split("Source model")[1].split("Solved currents")[0]


def test_vtk_export_of_grounding_run(examples_dir, tmp_path):
    run_dir = _run(examples_dir, "ieee80_b1_grid.toml", tmp_path)
    files = view3d.export_vtk(run_dir)
    names = {p.name for p in files}
    assert "conductors.vtk" in names and "surface_grid0.vtk" in names
    cond = (run_dir / "conductors.vtk").read_text(encoding="ascii")
    assert cond.startswith("# vtk DataFile Version 3.0") and "LINES 770" in cond and "leakage_density" in cond
    surf = (run_dir / "surface_grid0.vtk").read_text(encoding="ascii")
    assert "DATASET STRUCTURED_GRID" in surf and "DIMENSIONS 71 71 1" in surf and "touch_v" in surf


def test_vtk_export_of_lef_run(examples_dir, tmp_path):
    run_dir = _run(examples_dir, "row_fault_demo.toml", tmp_path)
    files = view3d.export_vtk(run_dir)
    text = (run_dir / "pipe_profile.vtk").read_text(encoding="ascii")
    assert "POLYDATA" in text and "v_mag" in text and files
