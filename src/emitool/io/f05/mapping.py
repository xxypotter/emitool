"""Internal model <-> F05 module decks through the user's grammar (design 5.2).

Semantic records (see ``grammar``): ``units``, ``measurement_kind``, ``method``, ``reading``,
``layer``. Unit conventions: an ``imperial`` deck carries lengths in feet and resistivities in
ohm-ft; apparent *resistance* readings are V/I in ohms and are converted to apparent resistivity
with the array's geometric factor.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from emitool.engine.models import SoilModel, Sounding
from emitool.engine.units import M_PER_FT
from emitool.io.f05.grammar import Grammar, GrammarError
from emitool.io.f05.reader import Deck

_POSITION_ORDER = {"top": 0, "middle": 1, "bottom": 2}


def _single(records: dict, name: str, deck_name: str) -> dict[str, Any] | None:
    items = records.get(name, [])
    if not items:
        return None
    if len(items) > 1:
        raise GrammarError(f"{deck_name}: expected one {name!r} record, found {len(items)}")
    return items[0].values


def deck_units(deck: Deck, grammar: Grammar) -> str:
    recs = grammar.interpret(deck)
    u = _single(recs, "units", "deck")
    if u is None:
        raise GrammarError("the deck has no units record; the grammar must bind one (si | imperial)")
    system = u.get("system")
    if system not in ("si", "imperial"):
        raise GrammarError(f"units record must translate to 'si' or 'imperial', got {system!r}")
    return system


def deck_measurement_kind(deck: Deck, grammar: Grammar) -> str:
    recs = grammar.interpret(deck)
    k = _single(recs, "measurement_kind", "deck")
    if k is None:
        return "resistivity"
    q = k.get("quantity")
    if q not in ("resistance", "resistivity"):
        raise GrammarError(f"measurement_kind must translate to 'resistance' or 'resistivity', got {q!r}")
    return q


def deck_to_sounding(deck: Deck, grammar: Grammar, label: str = "") -> Sounding:
    recs = grammar.interpret(deck)
    units = deck_units(deck, grammar)
    kind = deck_measurement_kind(deck, grammar)
    method = _single(recs, "method", "deck")
    array = method.get("array") if method else None
    if array not in ("wenner", "schlumberger"):
        raise GrammarError(f"method record must translate to 'wenner' or 'schlumberger', got {array!r}")
    readings = recs.get("reading", [])
    if not readings:
        raise GrammarError("no reading records found")
    length_factor = M_PER_FT if units == "imperial" else 1.0
    spacing = np.array([r.values["spacing"] for r in readings], dtype=float) * length_factor
    values = np.array([r.values["value"] for r in readings], dtype=float)
    if np.any(~np.isfinite(spacing)) or np.any(~np.isfinite(values)):
        raise GrammarError("reading records with empty spacing or value fields")
    if kind == "resistance":
        if array == "wenner":
            rho_a = 2.0 * np.pi * spacing * values
        else:
            raise GrammarError("Schlumberger V/I readings need the MN separation; bind an 'mn' field (not yet supported)")
    else:
        rho_a = values * (M_PER_FT if units == "imperial" else 1.0)
    label = label or (str(deck.source_path.name) if deck.source_path else "f05 import")
    if array == "wenner":
        return Sounding.wenner(spacing, rho_a, label=label)
    return Sounding.schlumberger(spacing, rho_a, label=label)


def deck_to_soil(deck: Deck, grammar: Grammar) -> SoilModel | None:
    recs = grammar.interpret(deck)
    layers = recs.get("layer", [])
    if not layers:
        return None
    units = deck_units(deck, grammar)
    f = M_PER_FT if units == "imperial" else 1.0
    ordered = sorted(layers, key=lambda r: (_POSITION_ORDER.get(r.values.get("position"), 1), r.node.line_number))
    rho = []
    thickness = []
    for k, r in enumerate(ordered):
        rho.append(float(r.values["resistivity"]) * f)
        th = r.values.get("thickness")
        if k < len(ordered) - 1:
            if th is None:
                raise GrammarError(f"line {r.node.line_number}: a non-bottom layer needs a thickness")
            thickness.append(float(th) * f)
    return SoilModel(tuple(rho), tuple(thickness))


def deck_to_case_dict(deck: Deck, grammar: Grammar, name: str = "f05-import") -> dict[str, Any]:
    """A case-file dictionary (TOML-able) for a soil inversion of the deck's sounding."""
    snd = deck_to_sounding(deck, grammar)
    case: dict[str, Any] = {
        "meta": {"name": name, "description": f"imported from {deck.source_path.name if deck.source_path else 'F05 deck'} via grammar {grammar.module.name}", "schema_version": "0.1"},
        "analysis": {"mode": "soil_inversion"},
        "sounding": {
            "array": snd.array,
            "spacing_m": [float(v) for v in snd.spacing_m],
            "rho_a_ohm_m": [float(v) for v in snd.rho_a_ohm_m],
            "label": snd.label,
            "source": f"F05 deck {deck.source_path} (grammar {grammar.source})",
        },
    }
    soil = deck_to_soil(deck, grammar)
    if soil is not None:
        case["soil"] = {
            "model": soil.kind,
            "rho_ohm_m": [float(v) for v in soil.rho],
            "thickness_m": [float(v) for v in soil.thickness],
        }
    return case
