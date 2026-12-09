"""User-supplied F05 grammar: loading, interpretation, skeletons (design 5.2).

The shipped package contains no command or qualifier tables. The user transcribes the
meaning of each command from their licensed documentation into ``specs/<module>.toml`` (JSON is
accepted too). A grammar file binds keyword paths to EMI Tool's own semantic records; words in
angle brackets stand for the keywords and constants of the user's decks::

    [module]
    name = "soil"             # the grammar's key (named in imported cases)
    keyword = "<MODULE>"      # column-0 keyword of the deck (as it appears in your decks)
    terminator = "<END-KEYWORD>"
    comment_prefix = "!"

    [[records]]
    name = "reading"          # semantic record known to emitool.io.f05.mapping
    path = ["<COMMAND>", "<SUBCOMMAND>"]     # keyword chain below the module keyword
    fields = { spacing = 1, value = 3 }      # 1-based field positions after the keyword
    types = { spacing = "float", value = "float" }
    [records.values.<field>]                 # optional keyword -> EMI Tool value translation
    <KEYWORD> = "wenner"

    [[emit]]                  # writer template for a record (constants verbatim, "{field}" filled)
    record = "reading"
    template = ["{spacing}", "", "{value}", "<CONSTANT>"]

Records used by the mapping layer: ``units`` (field ``system`` -> "si" | "imperial"),
``measurement_kind`` (``quantity`` -> "resistance" | "resistivity"), ``method`` (``array`` ->
"wenner" | "schlumberger"), ``reading`` (``spacing``, ``value``), ``layer``
(``position`` -> "top" | "middle" | "bottom", ``resistivity``, ``thickness``).
``skeleton_from_deck`` lists the keyword paths of one of your decks so that you can annotate them.
``examples/f05_demo/grammar/soil.toml`` is a complete grammar for an invented deck syntax.
"""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from emitool.io.f05.reader import Deck, Node

DEFAULT_SPECS_DIR = Path("specs")
#: terminator assumed when a grammar file names none and written into a skeleton when the deck
#: has none; the reader closes a module on any column-0 keyword that starts with END
DEFAULT_TERMINATOR = "END"
_TYPES = {"float": float, "int": int, "str": str}


class GrammarError(ValueError):
    """A deck does not fit the grammar, or the grammar file is malformed."""


@dataclass(frozen=True)
class ModuleSpec:
    name: str
    keyword: str
    terminator: str = DEFAULT_TERMINATOR
    comment_prefix: str = "!"


@dataclass(frozen=True)
class RecordSpec:
    name: str
    path: tuple[str, ...]
    fields: dict[str, int]
    types: dict[str, str] = field(default_factory=dict)
    values: dict[str, dict[str, str]] = field(default_factory=dict)

    def inverse_values(self, field_name: str) -> dict[str, str]:
        return {v: k for k, v in self.values.get(field_name, {}).items()}


@dataclass(frozen=True)
class EmitSpec:
    record: str
    template: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class Record:
    name: str
    values: dict[str, Any]
    node: Node


@dataclass(frozen=True)
class Grammar:
    module: ModuleSpec
    records: dict[str, RecordSpec]
    emits: dict[str, EmitSpec]
    source: Path | None = None

    def interpret(self, deck: Deck) -> dict[str, list[Record]]:
        """Bind every record of the grammar found in ``deck`` (keyed by record name)."""
        root = deck.module(self.module.keyword)
        if root is None:
            raise GrammarError(f"deck has no {self.module.keyword!r} module (roots: {[r.keyword for r in deck.roots]})")
        out: dict[str, list[Record]] = {name: [] for name in self.records}
        for spec in self.records.values():
            for node in root.find(spec.path):
                out[spec.name].append(Record(spec.name, self._bind(spec, node), node))
        return out

    def _bind(self, spec: RecordSpec, node: Node) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for fname, pos in spec.fields.items():
            if pos < 1 or pos > len(node.fields):
                raise GrammarError(
                    f"line {node.line_number}: record {spec.name!r} needs field {pos} ({fname}); the line has {len(node.fields)}"
                )
            raw = node.fields[pos - 1]
            if fname in spec.values:
                table = spec.values[fname]
                if raw not in table:
                    raise GrammarError(f"line {node.line_number}: {fname}={raw!r} is not in the grammar's value table {sorted(table)}")
                values[fname] = table[raw]
                continue
            if raw == "":
                values[fname] = None
                continue
            conv = _TYPES.get(spec.types.get(fname, "str"), str)
            try:
                values[fname] = conv(raw)
            except ValueError as exc:
                raise GrammarError(f"line {node.line_number}: field {fname}={raw!r} is not a {spec.types.get(fname)}") from exc
        return values

    def emit_template(self, record: str) -> tuple[str, ...]:
        if record in self.emits:
            return self.emits[record].template
        spec = self.records[record]
        n = max(spec.fields.values())
        template = [""] * n
        for fname, pos in spec.fields.items():
            template[pos - 1] = "{" + fname + "}"
        return tuple(template)


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
def _read_spec(path: Path) -> dict[str, Any]:
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def grammar_from_dict(data: dict[str, Any], source: Path | None = None) -> Grammar:
    try:
        m = data["module"]
        module = ModuleSpec(str(m["name"]), str(m["keyword"]), str(m.get("terminator", DEFAULT_TERMINATOR)), str(m.get("comment_prefix", "!")))
        records: dict[str, RecordSpec] = {}
        for r in data.get("records", []):
            spec = RecordSpec(
                name=str(r["name"]),
                path=tuple(str(k) for k in r["path"]),
                fields={str(k): int(v) for k, v in r["fields"].items()},
                types={str(k): str(v) for k, v in r.get("types", {}).items()},
                values={str(k): {str(a): str(b) for a, b in v.items()} for k, v in r.get("values", {}).items()},
            )
            if spec.name in records:
                raise GrammarError(f"duplicate record {spec.name!r}")
            records[spec.name] = spec
        emits: dict[str, EmitSpec] = {}
        for e in data.get("emit", []):
            if e["record"] not in records:
                raise GrammarError(f"emit template for unknown record {e['record']!r}")
            emits[str(e["record"])] = EmitSpec(str(e["record"]), tuple(str(t) for t in e["template"]))
    except KeyError as exc:
        raise GrammarError(f"grammar {source}: missing key {exc}") from exc
    return Grammar(module, records, emits, source)


def load_grammar_file(path: str | Path) -> Grammar:
    p = Path(path)
    return grammar_from_dict(_read_spec(p), p)


def find_grammar_files(specs_dir: str | Path = DEFAULT_SPECS_DIR) -> dict[str, Path]:
    """Map file stem -> grammar file for every *.toml / *.json under ``specs_dir``."""
    d = Path(specs_dir)
    if not d.exists():
        return {}
    out: dict[str, Path] = {}
    for p in sorted(d.iterdir()):
        if p.suffix.lower() in (".toml", ".json") and not p.name.endswith(".skeleton.toml"):
            out[p.stem] = p
    return out


def load_grammar(specs_dir: str | Path = DEFAULT_SPECS_DIR) -> dict[str, Grammar]:
    """All grammars under ``specs_dir`` keyed by their module name."""
    files = find_grammar_files(specs_dir)
    if not files:
        raise FileNotFoundError(
            f"No F05 grammar files found in {Path(specs_dir).resolve()}. Transcribe the meaning of "
            "each command from your own licensed documentation into specs/<module>.toml (see "
            "specs/README.md, also at "
            "https://github.com/xxypotter/emitool/blob/main/specs/README.md)."
        )
    out: dict[str, Grammar] = {}
    for p in files.values():
        g = load_grammar_file(p)
        out[g.module.name] = g
    return out


def grammar_for_deck(deck: Deck, grammars: dict[str, Grammar]) -> Grammar:
    for g in grammars.values():
        if deck.module(g.module.keyword) is not None:
            return g
    raise GrammarError(f"no grammar matches the deck's modules {[r.keyword for r in deck.roots]}")


# --------------------------------------------------------------------------------------
# Skeletons
# --------------------------------------------------------------------------------------
def skeleton_from_deck(deck: Deck) -> dict[str, Any]:
    """Keyword paths of a deck as a grammar skeleton (names and meanings left as TODO)."""
    root = deck.root
    if root is None:
        raise GrammarError("empty deck")
    paths: dict[tuple[str, ...], dict[str, Any]] = {}
    for n in deck.lines:
        if n.kind != "command" or n.path[0] != root.keyword:
            continue
        rel = n.path[1:]
        entry = paths.setdefault(rel, {"name": "TODO", "path": list(rel), "field_count": 0, "occurrences": 0, "example": list(n.fields)})
        entry["field_count"] = max(entry["field_count"], len(n.fields))
        entry["occurrences"] += 1
    terminator = next((n.keyword for n in deck.lines if n.kind == "terminator"), DEFAULT_TERMINATOR)
    return {
        "module": {"name": "TODO", "keyword": root.keyword, "terminator": terminator, "comment_prefix": "!"},
        "records": list(paths.values()),
    }


def skeleton_toml(skel: dict[str, Any]) -> str:
    """Render a skeleton as an annotated TOML grammar draft for the user to complete."""
    m = skel["module"]
    out = [
        "# F05 grammar skeleton generated from one of your decks. Fill in record names, field",
        "# meanings and value translations from your own licensed documentation; delete paths you",
        "# do not need. Field positions are 1-based and count from the first comma after the keyword.",
        "",
        "[module]",
        f'name = "{m["name"]}"',
        f'keyword = "{m["keyword"]}"',
        f'terminator = "{m["terminator"]}"',
        f'comment_prefix = "{m["comment_prefix"]}"',
        "",
    ]
    for r in skel["records"]:
        path = ", ".join(f'"{k}"' for k in r["path"])
        out.append("[[records]]")
        out.append(f'name = "{r["name"]}"   # occurrences: {r["occurrences"]}, example fields: {r["example"]}')
        out.append(f"path = [{path}]")
        fields = ", ".join(f"field{k + 1} = {k + 1}" for k in range(r["field_count"]))
        out.append(f"fields = {{ {fields} }}" if fields else "fields = {}")
        out.append("")
    return "\n".join(out)
