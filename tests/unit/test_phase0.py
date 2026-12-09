"""Phase 0 acceptance: schema, loader, CLI validate/schema, provenance, F05 guardrail."""

from __future__ import annotations

import json

import numpy as np
import pytest
from typer.testing import CliRunner

from emitool import __version__
from emitool.cli.main import app
from emitool.engine.geometry import Polyline
from emitool.engine.models import SoilModel, Sounding
from emitool.io import loader, schema
from emitool.io.f05 import InteropBoundaryError, assert_f05_input
from emitool.results import store

runner = CliRunner()


def test_row_fault_example_validates_and_converts(examples_dir):
    loaded = loader.load_case(examples_dir / "row_fault_demo.toml")
    assert loaded.case.meta.name == "row-fault-demo"
    assert len(loaded.sha256) == 64
    eng = loader.to_engine(loaded)
    assert eng.mode == "inductive_lef"
    assert eng.soil == SoilModel.two_layer(100.0, 300.0, 2.5)
    names = [c.name for c in eng.conductors]
    assert names == ["phase_a", "shield_w", "pipe"]
    pipe = eng.conductors[2]
    assert pipe.geometry.length_m == pytest.approx(500.0)
    assert pipe.coating is not None and pipe.coating.resistance_ohm_m2 == 1.0e5
    assert eng.energization.fault.split_factor == 0.6


def test_soil_examples_validate(examples_dir):
    for name in ("soil_wenner_demo.toml", "soil_malagash_telford.toml"):
        loaded = loader.load_case(examples_dir / name)
        eng = loader.to_engine(loaded)
        assert eng.mode == "soil_inversion"
        assert isinstance(eng.sounding, Sounding)
        assert eng.sounding.array == "wenner"


def test_structured_validation_errors():
    bad = {"meta": {"name": "x"}, "analysis": {"mode": "soil_inversion"}}
    errs = schema.validation_errors(bad)
    assert errs and any("sounding" in e["msg"] for e in errs)
    unknown = {"meta": {"name": "x", "typo": 1}, "analysis": {"mode": "soil_inversion"},
               "sounding": {"array": "wenner", "spacing_m": [1, 2], "rho_a_ohm_m": [10, 20]}}
    errs = schema.validation_errors(unknown)
    assert any(e["loc"].startswith("meta") for e in errs)


def test_canonical_json_is_deterministic(examples_dir):
    a = loader.load_case(examples_dir / "soil_wenner_demo.toml")
    b = loader.load_case(examples_dir / "soil_wenner_demo.toml")
    assert schema.canonical_json(a.case) == schema.canonical_json(b.case)
    assert a.sha256 == b.sha256


def test_json_schema_export():
    s = schema.case_json_schema()
    assert s["title"] == "EMI Tool case file"
    assert {"meta", "analysis", "sounding", "soil", "conductors"} <= set(s["properties"])
    json.dumps(s)  # serialisable


def test_cli_validate_schema_version(examples_dir, tmp_path):
    r = runner.invoke(app, ["validate", str(examples_dir / "row_fault_demo.toml")])
    assert r.exit_code == 0, r.output
    assert "OK" in r.output
    r = runner.invoke(app, ["validate", str(examples_dir / "soil_wenner_demo.toml"), "--json"])
    assert r.exit_code == 0
    assert json.loads(r.output)["ok"] is True
    bad = tmp_path / "bad.toml"
    bad.write_text('[meta]\nname = "bad"\n[analysis]\nmode = "soil_inversion"\n', encoding="utf-8")
    r = runner.invoke(app, ["validate", str(bad), "--json"])
    assert r.exit_code == 1
    out = tmp_path / "case.schema.json"
    r = runner.invoke(app, ["schema", "--out", str(out)])
    assert r.exit_code == 0 and out.exists()
    r = runner.invoke(app, ["version"])
    assert r.exit_code == 0 and __version__ in r.output


def test_cli_every_schema_mode_is_implemented_and_misused_em_fields_is_refused(examples_dir, tmp_path):
    """Every mode the schema lists is implemented (em_fields is the Phase 9c mode), so a ROW case
    switched to em_fields fails validation (exit 1) instead of exiting 2."""
    from typing import get_args

    from emitool.cli.main import IMPLEMENTED_MODES
    from emitool.io.schema import AnalysisMode

    assert set(get_args(AnalysisMode)) == set(IMPLEMENTED_MODES)
    text = (examples_dir / "row_fault_demo.toml").read_text(encoding="utf-8").replace('mode = "inductive_lef"', 'mode = "em_fields"')
    case = tmp_path / "em_fields.toml"
    case.write_text(text, encoding="utf-8")
    (tmp_path / "row_fault_demo_pipe.csv").write_text((examples_dir / "row_fault_demo_pipe.csv").read_text(encoding="utf-8"), encoding="utf-8")
    r = runner.invoke(app, ["validate", str(case)])
    assert r.exit_code == 1 and "em_fields" in r.output
    r = runner.invoke(app, ["run", str(case), "--out", str(tmp_path / "runs")])
    assert r.exit_code == 1
    r = runner.invoke(app, ["sweep", str(case), "energization.fault.split_factor", "0.5,0.6"])
    assert r.exit_code == 1
    r = runner.invoke(app, ["sweep", str(examples_dir / "row_fault_demo.toml"), "no.such.key", "1"])
    assert r.exit_code == 1
    # an engine refusal (the segment-length rule) exits 1 with the message, not a traceback
    rod = (examples_dir / "rod_harmonic_impedance.toml").read_text(encoding="utf-8").replace("max_segment_m = 0.5", "max_segment_m = 2.0")
    coarse = tmp_path / "coarse_rod.toml"
    coarse.write_text(rod, encoding="utf-8")
    r = runner.invoke(app, ["run", str(coarse), "--out", str(tmp_path / "runs")])
    assert r.exit_code == 1 and "segment-length rule" in r.output
    assert r.exception is None or isinstance(r.exception, SystemExit)


def test_provenance_record(examples_dir):
    loaded = loader.load_case(examples_dir / "soil_wenner_demo.toml")
    prov = store.provenance_record(loaded, run_id="test", settings={"x": 1})
    assert prov["tool_version"] == __version__
    assert prov["case_sha256"] == loaded.sha256
    assert {"numpy", "scipy", "pydantic", "xarray"} <= set(prov["dependencies"])
    assert prov["threads"]["OMP_NUM_THREADS"] == "1"
    assert prov["settings"] == {"x": 1}


def test_f05_guardrail(tmp_path):
    for bad in ("x.F21", "x.X21", "SF_x.F11", "x.F09", "x.txt"):
        p = tmp_path / bad
        p.write_bytes(b"abc")
        with pytest.raises(InteropBoundaryError):
            assert_f05_input(p)
    # the decks use the invented module keyword of the f05 tests (DEMOSOIL)
    binary = tmp_path / "bin.F05"
    binary.write_bytes(b"DEMOSOIL\x00\x01\x02")
    with pytest.raises(InteropBoundaryError):
        assert_f05_input(binary)
    ok = tmp_path / "ok.F05"
    ok.write_text("DEMOSOIL\nSURVEY\n", encoding="ascii")
    assert assert_f05_input(ok) == ok
    r = runner.invoke(app, ["f05-import", str(binary)])
    assert r.exit_code == 1
    # without a grammar the structure summary still works; mapping to a case needs the grammar
    r = runner.invoke(app, ["f05-import", str(ok), "--specs", str(tmp_path / "nospecs")])
    assert r.exit_code == 0 and "DEMOSOIL" in r.output
    r = runner.invoke(app, ["f05-import", str(ok), "--specs", str(tmp_path / "nospecs"), "--out", str(tmp_path / "case.toml")])
    assert r.exit_code == 2
    r = runner.invoke(app, ["f05-skeleton", str(ok), "--out", str(tmp_path / "skel.toml")])
    assert r.exit_code == 0 and (tmp_path / "skel.toml").exists()
    r = runner.invoke(app, ["f05-skeleton", str(binary)])
    assert r.exit_code == 1


def test_cli_output_commands_create_missing_folders(examples_dir, tmp_path):
    """schema, f05-import and f05-export create the folder of --out, as run, f05-skeleton and the
    kmz commands do, so commands that write under runs/ work in a fresh clone (the F05 steps on
    the invented demo deck and its grammar)."""
    out = tmp_path / "new" / "case.schema.json"
    r = runner.invoke(app, ["schema", "--out", str(out)])
    assert r.exit_code == 0, r.output
    assert json.loads(out.read_text(encoding="utf-8"))["title"] == "EMI Tool case file"
    deck = examples_dir / "f05_demo" / "soil_demo.F05"
    grammar = examples_dir / "f05_demo" / "grammar"
    case = tmp_path / "f05" / "imported.toml"
    r = runner.invoke(app, ["f05-import", str(deck), "--specs", str(grammar), "--out", str(case)])
    assert r.exit_code == 0 and case.exists(), r.output
    exported = tmp_path / "f05" / "export" / "exported.F05"
    r = runner.invoke(app, ["f05-export", str(case), "--template", str(deck), "--specs", str(grammar), "--out", str(exported)])
    assert r.exit_code == 0 and exported.exists(), r.output


def test_polyline_csv_and_resample(tmp_path):
    p = tmp_path / "line.csv"
    p.write_text("x,y,z\n0,0,-1\n3,4,-1\n", encoding="utf-8")
    pl = Polyline.from_csv(p)
    assert pl.length_m == pytest.approx(5.0)
    rs = pl.resample(1.0)
    assert rs.n_points == 6
    assert np.allclose(rs.point_at(2.5), [1.5, 2.0, -1.0])


def test_soil_model_derived_quantities():
    m = SoilModel((100.0, 25.0, 400.0), (2.0, 10.0))
    assert m.kind == "multilayer"
    assert np.allclose(m.reflection_coefficients, [(25 - 100) / 125, (400 - 25) / 425])
    dz = m.dar_zarrouk()
    assert np.allclose(dz["S_siemens"], [0.02, 0.4])
    assert np.allclose(dz["Tr_ohm_m2"], [200.0, 250.0])
    with pytest.raises(ValueError):
        SoilModel((100.0, 25.0), (2.0, 3.0))
    with pytest.raises(ValueError):
        SoilModel((100.0, -25.0), (2.0,))


def test_sounding_validation():
    with pytest.raises(ValueError):
        Sounding.wenner([1.0, 2.0], [10.0, -1.0])
    with pytest.raises(ValueError):
        Sounding.schlumberger([1.0, 2.0], [10.0, 20.0], mn_m=[3.0, 3.0])  # MN >= AB
    s = Sounding.schlumberger([10.0, 20.0], [10.0, 20.0], mn_m=[2.0, 2.0])
    assert np.allclose(s.geometric_factor_m, np.pi * (np.array([10.0, 20.0]) ** 2 - 1.0) / 2.0)
