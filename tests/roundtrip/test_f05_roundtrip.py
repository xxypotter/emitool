"""Phase 4 acceptance: lossless F05 round trip (design 5.2, 6.3).

The parser keeps every byte of every line (indentation, separators, comments, blank lines, line
endings, a missing final newline) so that serialising an unedited deck reproduces it exactly, and
an edited field re-renders only its own line (red-pencil editing). The deck below is invented for
the test: its keywords (module keyword ``DEMOSOIL``), field layouts, round-number values and quoted
path are made up. The user's own sample decks under tests/data/private/f05/ (git-ignored) are
exercised when present.
"""

from __future__ import annotations

import pytest

from emitool.io.f05 import reader

SYNTHETIC = (
    b"DEMOSOIL\r\n"
    b"!\r\n"
    b"  STAMP, EMITOOL, demo\r\n"
    b" \r\n"
    b"  PREAMBLE\r\n"
    b"    CAPTION, demo case 1\r\n"
    b"    LENGTHS, METRES\r\n"
    b"  SURVEY, RHO\r\n"
    b"    PATTERN, EQUAL\r\n"
    b"    PROBE, 1, , 140, OK\r\n"
    b"! a comment with, commas, inside\r\n"
    b"    PROBE, 2, , 115, OK\n"
    b"  STRATA\r\n"
    b"    STRATUM, UPPER, 1.5, 150\r\n"
    b"    STRATUM, LOWER, , 60\r\n"
    b'  EXPORT, TABLE, "$DEMO$\\some dir, copy\\out.txt"\r\n'
    b"END-DEMO"
)


def test_round_trip_is_byte_identical():
    deck = reader.parse_f05_bytes(SYNTHETIC)
    assert deck.serialize() == SYNTHETIC
    assert deck.n_lines == 17
    assert deck.root.keyword == "DEMOSOIL"
    kinds = [ln.kind for ln in deck.lines]
    assert kinds.count("comment") == 2 and kinds.count("blank") == 1 and kinds[-1] == "terminator"


def test_tree_structure_and_fields():
    deck = reader.parse_f05_bytes(SYNTHETIC)
    reads = deck.find(["SURVEY", "PROBE"])
    assert len(reads) == 2
    assert reads[0].fields == ["1", "", "140", "OK"]
    assert reads[0].path == ("DEMOSOIL", "SURVEY", "PROBE")
    assert reads[0].parent.keyword == "SURVEY" and reads[0].parent.fields[0] == "RHO"
    layers = deck.find(["STRATA", "STRATUM"])
    assert [ln.fields[0] for ln in layers] == ["UPPER", "LOWER"]
    assert deck.find(["PREAMBLE", "LENGTHS"])[0].fields == ["METRES"]
    quoted = deck.find(["EXPORT"])[0]
    assert quoted.fields == ["TABLE", '"$DEMO$\\some dir, copy\\out.txt"']  # the comma inside the quotes stays
    assert deck.find(["SURVEY", "PATTERN"])[0].depth == 2


def test_red_pencil_edit_touches_one_line_only():
    deck = reader.parse_f05_bytes(SYNTHETIC)
    node = deck.find(["SURVEY", "PROBE"])[1]  # the LF-terminated line
    node.set_field(2, "110")
    out = deck.serialize()
    before = SYNTHETIC.split(b"\n")
    after = out.split(b"\n")
    assert len(before) == len(after)
    diffs = [k for k, (x, y) in enumerate(zip(before, after, strict=True)) if x != y]
    assert diffs == [11]
    assert after[11] == b"    PROBE, 2, , 110, OK"  # indentation, separators and LF ending kept
    # inserting a sibling after a node keeps its indentation and line ending style
    new = node.insert_after(["4", "", "80", "OK"])
    assert new.keyword == "PROBE" and deck.serialize().count(b"    PROBE, ") == 3
    node.remove()
    assert deck.serialize().count(b"    PROBE, ") == 2


def test_tolerates_lf_only_and_final_newline():
    lf = SYNTHETIC.replace(b"\r\n", b"\n") + b"\n"
    deck = reader.parse_f05_bytes(lf)
    assert deck.serialize() == lf


def test_user_samples_round_trip(data_dir):
    folder = data_dir / "private" / "f05"
    samples = sorted(p for p in folder.glob("*") if p.suffix.lower() == ".f05") if folder.exists() else []
    if not samples:
        pytest.skip("no user F05 samples under tests/data/private/f05/")
    for p in samples:
        raw = p.read_bytes()
        deck = reader.parse_f05(p)
        assert deck.serialize() == raw, p.name
        assert deck.root is not None and deck.lines[-1].kind == "terminator"
