"""F05 ASCII input deck interoperability, input only (design Section 5).

The grammar is user-supplied data under ``specs/``; this package ships no command tables.
Binary, database and output files are refused at the boundary.
"""

from emitool.io.f05.grammar import Grammar, GrammarError, load_grammar, load_grammar_file
from emitool.io.f05.reader import (
    Deck,
    F05SyntaxError,
    InteropBoundaryError,
    Node,
    assert_f05_input,
    parse_f05,
    parse_f05_bytes,
)

__all__ = [
    "Deck",
    "F05SyntaxError",
    "Grammar",
    "GrammarError",
    "InteropBoundaryError",
    "Node",
    "assert_f05_input",
    "load_grammar",
    "load_grammar_file",
    "parse_f05",
    "parse_f05_bytes",
]
