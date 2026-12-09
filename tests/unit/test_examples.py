"""Shipped examples (Phase 10, release checklist item 3): every case file under examples/ validates
through the schema and converts through the loader's engine conversion without being run, every
shipped file is named in the guide, and both walkthrough scripts run every case file except the
ones listed here as named but not run.

Acceptance:
  (a) every examples/*.toml that is a case file (holds an [analysis] table) gives no
      ``schema.validation_errors`` and converts through ``loader.to_engine`` with the mode of its
      [analysis] table; the TOML files that are not case files are exactly NOT_CASE_FILES;
  (b) every examples/*.toml, examples/*.kml and the F05 demo deck is named in docs/guide.md;
  (c) scripts/guide_walkthrough.sh and scripts/guide_walkthrough.ps1 name every case file except
      NAMED_NOT_RUN, and none of NAMED_NOT_RUN (so the list cannot go stale).
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from emitool.io import loader, schema

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = REPO / "examples"
GUIDE = REPO / "docs" / "guide.md"
SCRIPTS = [REPO / "scripts" / "guide_walkthrough.sh", REPO / "scripts" / "guide_walkthrough.ps1"]

# TOML files under examples/ that are inputs of a command rather than case files.
NOT_CASE_FILES = {"row_cross_section_demo.toml"}  # kmz-to-case --cross-section
# Case files the guide names without running them in the walkthrough (the guide states why).
NAMED_NOT_RUN = {"grid_harmonic_impedance.toml"}  # 400-segment full-wave sweep, about 40 s

TOMLS = sorted(p.name for p in EXAMPLES.glob("*.toml"))
CASE_FILES = [n for n in TOMLS if n not in NOT_CASE_FILES]


def test_example_inventory():
    assert len(TOMLS) >= 17, TOMLS
    without_analysis = {
        n for n in TOMLS if "analysis" not in tomllib.loads((EXAMPLES / n).read_text(encoding="utf-8"))
    }
    assert without_analysis == NOT_CASE_FILES
    assert NAMED_NOT_RUN <= set(CASE_FILES)


@pytest.mark.parametrize("name", CASE_FILES)
def test_example_validates_and_converts_without_running(name):
    path = EXAMPLES / name
    data = loader.read_toml(path)
    assert schema.validation_errors(data) == []
    loaded = loader.load_case(path)
    eng = loader.to_engine(loaded)
    assert eng.mode == data["analysis"]["mode"]
    assert loaded.sha256 == schema.case_sha256(loaded.case)


def test_every_shipped_example_is_named_in_the_guide():
    text = GUIDE.read_text(encoding="utf-8")
    shipped = sorted(
        p.relative_to(REPO).as_posix()
        for pattern in ("*.toml", "*.kml", "f05_demo/*.F05")
        for p in EXAMPLES.glob(pattern)
    )
    assert len(shipped) >= 20, shipped
    missing = [s for s in shipped if s not in text]
    assert missing == [], f"docs/guide.md does not name {missing}"


@pytest.mark.parametrize("script", SCRIPTS, ids=[p.name for p in SCRIPTS])
def test_walkthrough_scripts_name_every_case_file(script):
    text = script.read_text(encoding="utf-8")
    missing = [n for n in CASE_FILES if n not in NAMED_NOT_RUN and f"examples/{n}" not in text]
    assert missing == [], f"{script.name} does not run {missing}"
    stale = [n for n in NAMED_NOT_RUN if f"examples/{n}" in text]
    assert stale == [], f"{script.name} runs {stale}, which NAMED_NOT_RUN lists as not run"
