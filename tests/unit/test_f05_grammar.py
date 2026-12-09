"""Phase 4: spec-driven F05 grammar interpretation, mapping and writing (design 5.2).

The grammar is DATA supplied by the user. These tests use an invented deck syntax (module keyword
``DEMOSOIL``): every keyword, field layout and value in the deck and in the grammar below is made
up for the tests, and the grammar is written to a temporary file, so the repository contains no
command table of any program. The deck is imperial (feet, ohm-ft, readings V/I in ohm); its
readings are the forward response of its own three-layer model (600, 300 and 100 ohm-ft, layers
of 5 ft and 10 ft) rounded to whole ohms. The same code paths then run on the user's own grammar
under specs/.
"""

from __future__ import annotations

import numpy as np
import pytest

from emitool.engine.models import SoilModel, Sounding
from emitool.io.f05 import grammar as gr
from emitool.io.f05 import mapping, reader, writer

DECK = (
    b"DEMOSOIL\r\n"
    b"  PREAMBLE\r\n"
    b"    CAPTION, demo\r\n"
    b"    LENGTHS, FEET\r\n"
    b"  SURVEY, OHMS\r\n"
    b"    PATTERN, EQUAL\r\n"
    b"! PROBE fields: spacing ft, spare, V/I ohm, status\r\n"
    b"    PROBE, 2.5, , 37, OK\r\n"
    b"    PROBE, 5, , 17, OK\r\n"
    b"! read again after a probe check\r\n"
    b"    PROBE, 10, , 6, OK\r\n"
    b"  STRATA\r\n"
    b"    STRATUM, UPPER, 5, 600\r\n"
    b"    STRATUM, MIDDLE, 10, 300\r\n"
    b"    STRATUM, LOWER, , 100\r\n"
    b"END-DEMO"
)

GRAMMAR = """
[module]
name = "soil"
keyword = "DEMOSOIL"
terminator = "END-DEMO"
comment_prefix = "!"

[[records]]
name = "units"
path = ["PREAMBLE", "LENGTHS"]
fields = { system = 1 }
[records.values.system]
FEET = "imperial"
METRES = "si"

[[records]]
name = "measurement_kind"
path = ["SURVEY"]
fields = { quantity = 1 }
[records.values.quantity]
OHMS = "resistance"
RHO = "resistivity"

[[records]]
name = "method"
path = ["SURVEY", "PATTERN"]
fields = { array = 1 }
[records.values.array]
EQUAL = "wenner"
NESTED = "schlumberger"

[[records]]
name = "reading"
path = ["SURVEY", "PROBE"]
fields = { spacing = 1, value = 3 }
types = { spacing = "float", value = "float" }

[[records]]
name = "layer"
path = ["STRATA", "STRATUM"]
fields = { position = 1, thickness = 2, resistivity = 3 }
types = { thickness = "float", resistivity = "float" }
[records.values.position]
UPPER = "top"
MIDDLE = "middle"
LOWER = "bottom"

[[emit]]
record = "reading"
template = ["{spacing}", "", "{value}", "OK"]

[[emit]]
record = "layer"
template = ["{position}", "{thickness}", "{resistivity}"]
"""


@pytest.fixture
def grammar(tmp_path):
    p = tmp_path / "soil.toml"
    p.write_text(GRAMMAR, encoding="utf-8")
    return gr.load_grammar_file(p)


def test_grammar_loads_and_interprets(grammar):
    assert grammar.module.keyword == "DEMOSOIL" and grammar.module.name == "soil"
    deck = reader.parse_f05_bytes(DECK)
    recs = grammar.interpret(deck)
    assert [r.name for r in recs["reading"]] == ["reading"] * 3
    assert recs["reading"][0].values == {"spacing": 2.5, "value": 37.0}
    assert recs["units"][0].values == {"system": "imperial"}
    assert recs["method"][0].values == {"array": "wenner"}
    assert recs["measurement_kind"][0].values == {"quantity": "resistance"}
    layers = recs["layer"]
    assert [lay.values["position"] for lay in layers] == ["top", "middle", "bottom"]
    assert layers[-1].values["thickness"] is None  # empty field
    assert recs["layer"][0].node.line_number == 13


def test_grammar_rejects_unknown_translations_and_missing_fields(grammar):
    bad = DECK.replace(b"LENGTHS, FEET", b"LENGTHS, FURLONGS")
    with pytest.raises(gr.GrammarError):
        grammar.interpret(reader.parse_f05_bytes(bad))
    short = DECK.replace(b"PROBE, 10, , 6, OK", b"PROBE, 10")
    with pytest.raises(gr.GrammarError):
        grammar.interpret(reader.parse_f05_bytes(short))


def test_mapping_to_sounding_and_soil(grammar):
    deck = reader.parse_f05_bytes(DECK)
    snd = mapping.deck_to_sounding(deck, grammar)
    assert snd.array == "wenner"
    # imperial deck: spacings in feet -> metres; apparent resistance (ohm) -> rho_a = 2 pi a V/I
    assert np.allclose(snd.spacing_m, np.array([2.5, 5.0, 10.0]) * 0.3048)
    assert np.allclose(snd.rho_a_ohm_m, 2 * np.pi * snd.spacing_m * np.array([37.0, 17.0, 6.0]))
    soil = mapping.deck_to_soil(deck, grammar)
    assert soil.n_layers == 3
    assert np.allclose(soil.rho, np.array([600.0, 300.0, 100.0]) * 0.3048)  # ohm-ft -> ohm-m
    assert np.allclose(soil.thickness, np.array([5.0, 10.0]) * 0.3048)
    case = mapping.deck_to_case_dict(deck, grammar, name="imported")
    assert case["analysis"]["mode"] == "soil_inversion" and case["sounding"]["array"] == "wenner"
    assert case["soil"]["model"] == "multilayer"


def test_writer_replaces_records_red_pencil(grammar):
    deck = reader.parse_f05_bytes(DECK)
    snd = Sounding.wenner([1.0, 2.0, 4.0, 8.0], [50.0, 40.0, 30.0, 25.0])
    out = writer.emit_sounding(deck, grammar, snd)
    text = out.serialize()
    assert text.count(b"    PROBE, ") == 4
    assert text.startswith(b"DEMOSOIL\r\n  PREAMBLE\r\n") and text.endswith(b"END-DEMO")
    assert b"STRATUM, UPPER, 5, 600" in text  # untouched lines are byte-identical
    # the deck is imperial: metres -> feet, rho_a -> apparent resistance V/I = rho_a / (2 pi a)
    back = mapping.deck_to_sounding(out, grammar)
    assert np.allclose(back.spacing_m, snd.spacing_m) and np.allclose(back.rho_a_ohm_m, snd.rho_a_ohm_m, rtol=1e-9)
    soil_out = writer.emit_soil(out, grammar, SoilModel((100.0, 300.0), (2.0,)))
    layers = grammar.interpret(soil_out)["layer"]
    assert [lay.values["position"] for lay in layers] == ["top", "bottom"]
    assert b"STRATUM, UPPER, " in soil_out.serialize() and b"STRATUM, LOWER, " in soil_out.serialize()
    assert layers[0].values["resistivity"] == pytest.approx(100.0 / 0.3048)
    assert layers[0].values["thickness"] == pytest.approx(2.0 / 0.3048)
    back_soil = mapping.deck_to_soil(soil_out, grammar)
    assert np.allclose(back_soil.rho, [100.0, 300.0], rtol=1e-12) and np.allclose(back_soil.thickness, [2.0], rtol=1e-12)


def test_skeleton_lists_paths_without_meanings():
    deck = reader.parse_f05_bytes(DECK)
    skel = gr.skeleton_from_deck(deck)
    assert skel["module"]["keyword"] == "DEMOSOIL"
    paths = {tuple(r["path"]) for r in skel["records"]}
    assert ("SURVEY", "PROBE") in paths and ("STRATA", "STRATUM") in paths
    rec = next(r for r in skel["records"] if tuple(r["path"]) == ("SURVEY", "PROBE"))
    assert rec["field_count"] == 4 and rec["occurrences"] == 3 and rec["name"] == "TODO"
    assert skel["module"]["terminator"] == "END-DEMO"
    # a deck without a terminator line gets the neutral default, which the reader also accepts
    bare = gr.skeleton_from_deck(reader.parse_f05_bytes(b"DEMOSOIL\r\n  SURVEY, OHMS\r\n"))
    assert bare["module"]["terminator"] == gr.DEFAULT_TERMINATOR == "END"
    assert 'terminator = "END"' in gr.skeleton_toml(bare)


def test_find_grammar_files_and_skip_when_absent(tmp_path):
    assert gr.find_grammar_files(tmp_path) == {}
    with pytest.raises(FileNotFoundError):
        gr.load_grammar(tmp_path)
    (tmp_path / "demo.toml").write_text(GRAMMAR, encoding="utf-8")
    loaded = gr.load_grammar(tmp_path)
    assert "soil" in loaded and loaded["soil"].module.keyword == "DEMOSOIL"
