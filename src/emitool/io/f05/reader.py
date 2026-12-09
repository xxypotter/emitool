"""Lossless, span-preserving F05 reader (design 5.2).

The F05 deck is a plain-ASCII, line-oriented command file: a column-0 module keyword, commands
nested by indentation, comma-separated fields, ``!`` comment lines, blank lines, and a column-0
terminator keyword (``END...``). This reader is generic: it learns nothing about what the keywords
mean (that is the user-supplied grammar), it only keeps the structure and every original byte.

Every physical line becomes a :class:`Node`. Unedited nodes serialise from their captured raw
bytes, so an untouched deck round-trips byte for byte, including indentation, separators, mixed
line endings and a missing final newline. Edited or inserted nodes re-render with the deck's
conventions (indent, ``", "`` separators, the sibling's line ending): red-pencil editing.

The interoperability guardrail (``assert_f05_input``) refuses output and database files of other
programs and binary content before anything is read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

#: File types the tool never opens: computation databases, share files, outputs.
FORBIDDEN_SUFFIXES = frozenset(
    {".f21", ".x21", ".f11", ".f09", ".f17", ".f30", ".f08", ".srp", ".f12", ".f27", ".f33"}
)
ALLOWED_SUFFIXES = frozenset({".f05"})
DEFAULT_COMMENT_PREFIXES = ("!",)
FIELD_SEPARATOR = ", "


class InteropBoundaryError(RuntimeError):
    """Raised when an operation would cross the F05-input-only interoperability boundary."""


class F05SyntaxError(ValueError):
    """Structural problem in a deck (not a grammar/semantic problem)."""


def assert_f05_input(path: str | Path) -> Path:
    """Return ``path`` if it is an ASCII F05 input deck; refuse anything else."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in FORBIDDEN_SUFFIXES:
        raise InteropBoundaryError(
            f"{p.name}: output and database files ({suffix}) are outside the interop boundary; only .F05 input decks are read"
        )
    if suffix not in ALLOWED_SUFFIXES:
        raise InteropBoundaryError(f"{p.name}: only .F05 input decks are accepted")
    with open(p, "rb") as fh:
        head = fh.read(4096)
    if b"\x00" in head:
        raise InteropBoundaryError(f"{p.name}: binary content detected; refusing to parse")
    return p


# --------------------------------------------------------------------------------------
# Nodes and decks
# --------------------------------------------------------------------------------------
def split_fields(text: str) -> list[str]:
    """Split a comma-separated remainder, honouring double-quoted strings; fields are stripped."""
    out: list[str] = []
    cur: list[str] = []
    quoted = False
    for ch in text:
        if ch == '"':
            quoted = not quoted
            cur.append(ch)
        elif ch == "," and not quoted:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur).strip())
    return out


@dataclass(eq=False)
class Node:
    raw: bytes
    ending: bytes
    kind: str  # "module" | "command" | "comment" | "blank" | "terminator"
    indent: int
    keyword: str
    fields: list[str]
    deck: Deck = field(repr=False)
    parent: Node | None = field(default=None, repr=False)
    children: list[Node] = field(default_factory=list, repr=False)
    dirty: bool = False

    # ---- structure ----
    @property
    def line_number(self) -> int:
        return self.deck.lines.index(self) + 1

    @property
    def depth(self) -> int:
        d, n = 0, self.parent
        while n is not None:
            d += 1
            n = n.parent
        return d

    @property
    def path(self) -> tuple[str, ...]:
        keys: list[str] = []
        n: Node | None = self
        while n is not None:
            keys.append(n.keyword)
            n = n.parent
        return tuple(reversed(keys))

    @property
    def is_command(self) -> bool:
        return self.kind in ("module", "command")

    def command_children(self) -> list[Node]:
        return [c for c in self.children if c.is_command]

    def find(self, path: list[str] | tuple[str, ...]) -> list[Node]:
        """Descendants matching the keyword chain ``path`` (relative to this node)."""
        if not path:
            return [self]
        out: list[Node] = []
        for c in self.children:
            if c.is_command and c.keyword == path[0]:
                out.extend(c.find(path[1:]))
        return out

    def last_descendant(self) -> Node:
        n = self
        while n.children:
            n = n.children[-1]
        return n

    # ---- editing ----
    def set_field(self, index: int, value: str) -> None:
        while len(self.fields) <= index:
            self.fields.append("")
        self.fields[index] = str(value)
        self.dirty = True

    def set_fields(self, values: list[str]) -> None:
        self.fields = [str(v) for v in values]
        self.dirty = True

    def rendered(self) -> bytes:
        if not self.dirty:
            return self.raw
        if self.kind in ("comment", "blank"):
            return self.raw
        text = " " * self.indent + self.keyword
        if self.fields:
            text += FIELD_SEPARATOR + FIELD_SEPARATOR.join(self.fields)
        return text.encode("latin-1")

    def insert_after(self, fields: list[str], keyword: str | None = None) -> Node:
        """Insert a sibling command after this node (and its descendants), same indent and ending."""
        if self.parent is None:
            raise F05SyntaxError("cannot insert a sibling of a module root")
        if self.ending == b"":
            self.ending = self.deck.dominant_ending
        new = Node(b"", self.ending, "command", self.indent, keyword or self.keyword, [str(v) for v in fields], self.deck, self.parent, [], True)
        sib = self.parent.children
        sib.insert(sib.index(self) + 1, new)
        lines = self.deck.lines
        lines.insert(lines.index(self.last_descendant()) + 1, new)
        self.deck._fix_last_line_ending()
        return new

    def append_child(self, fields: list[str], keyword: str, indent: int | None = None) -> Node:
        """Append a command as the last child of this node."""
        ref = self.children[-1] if self.children else self
        ind = indent if indent is not None else (ref.indent if ref is not self and ref.is_command else self.indent + self.deck.indent_step)
        ending = ref.ending or self.deck.dominant_ending
        new = Node(b"", ending, "command", ind, keyword, [str(v) for v in fields], self.deck, self, [], True)
        self.children.append(new)
        lines = self.deck.lines
        lines.insert(lines.index(ref.last_descendant() if ref is not self else self) + 1, new)
        self.deck._fix_last_line_ending()
        return new

    def remove(self) -> None:
        """Remove this node and its descendants."""
        if self.parent is None:
            raise F05SyntaxError("cannot remove a module root")
        for n in self._subtree():
            self.deck.lines.remove(n)
        self.parent.children.remove(self)
        self.deck._fix_last_line_ending()

    def _subtree(self) -> list[Node]:
        out = [self]
        for c in self.children:
            out.extend(c._subtree())
        return out


@dataclass(eq=False)
class Deck:
    lines: list[Node] = field(default_factory=list)
    roots: list[Node] = field(default_factory=list)
    source_path: Path | None = None
    dominant_ending: bytes = b"\r\n"
    indent_step: int = 2

    @property
    def root(self) -> Node | None:
        return self.roots[0] if self.roots else None

    @property
    def n_lines(self) -> int:
        return len(self.lines)

    def find(self, path: list[str] | tuple[str, ...], module: str | None = None) -> list[Node]:
        """Command nodes matching ``path`` under the module roots (optionally one module keyword)."""
        out: list[Node] = []
        for r in self.roots:
            if module is None or r.keyword == module:
                out.extend(r.find(path))
        return out

    def module(self, keyword: str) -> Node | None:
        for r in self.roots:
            if r.keyword == keyword:
                return r
        return None

    def serialize(self) -> bytes:
        return b"".join(n.rendered() + n.ending for n in self.lines)

    def write(self, path: str | Path) -> Path:
        p = Path(path)
        if p.suffix.lower() not in ALLOWED_SUFFIXES:
            raise InteropBoundaryError(f"{p.name}: decks are written with the .F05 extension only")
        p.write_bytes(self.serialize())
        return p

    def copy(self) -> Deck:
        return parse_f05_bytes(self.serialize(), source_path=self.source_path)

    def _fix_last_line_ending(self) -> None:
        """Keep the 'no final newline' convention on whichever line is last."""
        if not self.lines:
            return
        if self._had_no_final_newline:
            self.lines[-1].ending = b""
        for n in self.lines[:-1]:
            if n.ending == b"":
                n.ending = self.dominant_ending

    def insert_block(self, parent: Node, child_index: int, line_index: int, rows: list[list[str]], keyword: str, indent: int, ending: bytes) -> list[Node]:
        """Insert rendered command rows as children of ``parent`` at ``child_index`` / ``line_index``."""
        new_nodes = []
        for k, fields in enumerate(rows):
            node = Node(b"", ending or self.dominant_ending, "command", indent, keyword, [str(v) for v in fields], self, parent, [], True)
            parent.children.insert(child_index + k, node)
            self.lines.insert(line_index + k, node)
            new_nodes.append(node)
        self._fix_last_line_ending()
        return new_nodes

    _had_no_final_newline: bool = False


# --------------------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------------------
def _split_lines(raw: bytes) -> list[tuple[bytes, bytes]]:
    out: list[tuple[bytes, bytes]] = []
    pos = 0
    n = len(raw)
    while pos < n:
        nl = raw.find(b"\n", pos)
        if nl < 0:
            out.append((raw[pos:], b""))
            break
        body = raw[pos:nl]
        if body.endswith(b"\r"):
            out.append((body[:-1], b"\r\n"))
        else:
            out.append((body, b"\n"))
        pos = nl + 1
    return out


def parse_f05_bytes(raw: bytes, source_path: Path | None = None, comment_prefixes=DEFAULT_COMMENT_PREFIXES) -> Deck:
    if b"\x00" in raw:
        raise InteropBoundaryError("binary content detected; refusing to parse")
    deck = Deck(source_path=source_path)
    pairs = _split_lines(raw)
    deck._had_no_final_newline = bool(pairs) and pairs[-1][1] == b""
    endings = [e for _, e in pairs if e]
    if endings:
        deck.dominant_ending = max(set(endings), key=endings.count)
    stack: list[Node] = []  # open command nodes, increasing indent
    indents: set[int] = set()
    for body, ending in pairs:
        text = body.decode("latin-1")
        stripped = text.strip()
        indent = len(text) - len(text.lstrip(" "))
        if stripped == "":
            node = Node(body, ending, "blank", indent, "", [], deck)
            if stack:
                node.parent = stack[-1]
                stack[-1].children.append(node)
            deck.lines.append(node)
            continue
        if any(stripped.startswith(c) for c in comment_prefixes):
            node = Node(body, ending, "comment", indent, "", [], deck)
            if stack:
                node.parent = stack[-1]
                stack[-1].children.append(node)
            deck.lines.append(node)
            continue
        parts = split_fields(stripped)
        keyword, fields = parts[0], parts[1:]
        if indent == 0:
            if keyword.upper().startswith("END") and stack:
                node = Node(body, ending, "terminator", 0, keyword, fields, deck)
                root = stack[0]
                node.parent = root
                root.children.append(node)
                deck.lines.append(node)
                stack = []
                continue
            node = Node(body, ending, "module", 0, keyword, fields, deck)
            deck.roots.append(node)
            deck.lines.append(node)
            stack = [node]
            continue
        if not stack:
            raise F05SyntaxError(f"indented command before any module keyword: {stripped!r}")
        while len(stack) > 1 and stack[-1].indent >= indent:
            stack.pop()
        parent = stack[-1]
        node = Node(body, ending, "command", indent, keyword, fields, deck, parent)
        parent.children.append(node)
        deck.lines.append(node)
        stack.append(node)
        indents.add(indent)
    steps = sorted(indents)
    if steps:
        deck.indent_step = steps[0]
    return deck


def parse_f05(path: str | Path, comment_prefixes=DEFAULT_COMMENT_PREFIXES) -> Deck:
    """Parse an F05 input deck from disk (guardrail applied)."""
    p = assert_f05_input(path)
    return parse_f05_bytes(p.read_bytes(), source_path=p, comment_prefixes=comment_prefixes)


def structure_summary(deck: Deck) -> dict:
    """Keyword-level summary (counts per path) with no interpretation of meanings."""
    counts: dict[tuple[str, ...], int] = {}
    for n in deck.lines:
        if n.kind == "command":
            counts[n.path] = counts.get(n.path, 0) + 1
    return {
        "source": str(deck.source_path) if deck.source_path else None,
        "lines": deck.n_lines,
        "modules": [r.keyword for r in deck.roots],
        "commands": sum(1 for n in deck.lines if n.kind == "command"),
        "comments": sum(1 for n in deck.lines if n.kind == "comment"),
        "paths": [{"path": list(k), "count": v} for k, v in counts.items()],
    }
