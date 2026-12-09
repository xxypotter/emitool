"""Conservative, red-pencil F05 serializer (design 5.2).

Writing never starts from a blank page: an existing deck of the user's (a template) is edited in
place through the grammar. Record lines of a given kind are replaced as a block, keeping the
indentation and line endings of the lines they replace; the comment and blank lines that follow a
replaced line up to the next command line go with it, and every other line of the deck is
reproduced verbatim. ``emit_sounding`` and ``emit_soil`` carry the unit conversions implied by the
deck's ``units`` record.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from emitool.engine.models import SoilModel, Sounding
from emitool.engine.units import M_PER_FT
from emitool.io.f05.grammar import Grammar, GrammarError
from emitool.io.f05.mapping import deck_measurement_kind, deck_units
from emitool.io.f05.reader import Deck


def write_f05(deck: Deck, path: str | Path) -> Path:
    return deck.write(path)


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return format(value, ".12g")
    return str(value)


def render_row(template: tuple[str, ...], row: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for item in template:
        if item.startswith("{") and item.endswith("}"):
            out.append(_fmt(row.get(item[1:-1])))
        else:
            out.append(item)
    return out


def emit_records(deck: Deck, grammar: Grammar, record_name: str, rows: list[dict[str, Any]]) -> Deck:
    """Return a copy of ``deck`` whose ``record_name`` lines are replaced by ``rows``."""
    if record_name not in grammar.records:
        raise GrammarError(f"grammar has no record {record_name!r}")
    spec = grammar.records[record_name]
    template = grammar.emit_template(record_name)
    out = deck.copy()
    root = out.module(grammar.module.keyword)
    if root is None:
        raise GrammarError(f"template deck has no {grammar.module.keyword!r} module")

    rendered_rows: list[list[str]] = []
    for row in rows:
        r = dict(row)
        for fname in spec.values:  # EMI Tool values back to deck keywords
            if fname in r and r[fname] is not None:
                inv = spec.inverse_values(fname)
                if r[fname] not in inv:
                    raise GrammarError(f"{record_name}.{fname}={r[fname]!r} has no keyword in the grammar's value table")
                r[fname] = inv[r[fname]]
        rendered_rows.append(render_row(template, r))

    keyword = spec.path[-1]
    existing = root.find(spec.path)
    if existing:
        parent = existing[0].parent
        assert parent is not None
        sib = parent.children
        first, last = sib.index(existing[0]), sib.index(existing[-1])
        indent, ending = existing[0].indent, existing[0].ending
        line_index = out.lines.index(existing[0])
        for n in list(sib[first : last + 1]):  # the block and each record's trailing comments
            n.remove()
        out.insert_block(parent, first, line_index, rendered_rows, keyword, indent, ending)
        return out

    parents = root.find(spec.path[:-1]) if len(spec.path) > 1 else [root]
    if not parents:
        raise GrammarError(f"template deck has no {' / '.join(spec.path[:-1])!r} block to receive {record_name!r} records")
    parent = parents[0]
    ref = parent.last_descendant()
    indent = parent.indent + out.indent_step
    out.insert_block(parent, len(parent.children), out.lines.index(ref) + 1, rendered_rows, keyword, indent, ref.ending or out.dominant_ending)
    return out


# --------------------------------------------------------------------------------------
# Engine objects -> deck
# --------------------------------------------------------------------------------------
def emit_sounding(deck: Deck, grammar: Grammar, sounding: Sounding) -> Deck:
    """Replace the reading lines (and the method keyword) of a template deck with ``sounding``."""
    units = deck_units(deck, grammar)
    kind = deck_measurement_kind(deck, grammar)
    if sounding.array not in ("wenner", "schlumberger"):
        raise GrammarError("only Wenner and Schlumberger soundings can be written")
    length_factor = 1.0 / M_PER_FT if units == "imperial" else 1.0
    if kind == "resistance":
        k_geo = sounding.geometric_factor_m
        if not np.all(np.isfinite(k_geo)):
            raise GrammarError("an ideal Schlumberger sounding has no geometric factor; give mn_m to write V/I readings")
        values = sounding.rho_a_ohm_m / k_geo  # ohm, the same in both unit systems
    else:
        values = sounding.rho_a_ohm_m * (1.0 / M_PER_FT if units == "imperial" else 1.0)
    rows = [{"spacing": float(s * length_factor), "value": float(v)} for s, v in zip(sounding.spacing_m, values, strict=True)]
    out = emit_records(deck, grammar, "reading", rows)
    if "method" in grammar.records:
        out = emit_records(out, grammar, "method", [{"array": sounding.array}])
    return out


def emit_soil(deck: Deck, grammar: Grammar, soil: SoilModel) -> Deck:
    """Replace the layer lines of a template deck with ``soil`` (top .. bottom)."""
    units = deck_units(deck, grammar)
    f = 1.0 / M_PER_FT if units == "imperial" else 1.0
    n = soil.n_layers
    rows = []
    for i in range(n):
        position = "bottom" if i == n - 1 else ("top" if i == 0 else "middle")
        rows.append(
            {
                "position": position,
                "resistivity": float(soil.rho[i] * f),
                "thickness": None if i == n - 1 else float(soil.thickness[i] * f),
            }
        )
    return emit_records(deck, grammar, "layer", rows)
