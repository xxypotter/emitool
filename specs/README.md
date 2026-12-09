# specs/ : user-populated grammar of the F05 ASCII input deck

This directory holds the grammar files that give meaning to F05 command lines. The shipped code
contains **no** command tables. You transcribe the per-module syntax from your own licensed
documentation into `*.toml` (or `*.json`) files here; everything in this directory except this
README is git-ignored.

Start from a skeleton generated from one of your decks:

```
uv run emitool f05-skeleton path/to/your_deck.F05
```

which writes `specs/<module>.skeleton.toml` listing every keyword path with its field count and an
example line. Rename it (for example `soil.toml`), then for each path you need: give the record its
semantic name, name the fields, and add value translations. `examples/f05_demo/grammar/soil.toml`
is a complete grammar for the invented deck syntax of `examples/f05_demo/soil_demo.F05`.

## Format

Words in angle brackets stand for the keywords and constants of your own decks; the field
positions and the template follow the invented reading line of the demo deck.

```toml
[module]
name = "soil"               # your key for this grammar, unique within specs/
keyword = "<MODULE>"        # column-0 keyword exactly as it appears in your decks
terminator = "<END-KEYWORD>"    # column-0 keyword that closes the module
comment_prefix = "!"

[[records]]
name = "reading"            # semantic record (see below)
path = ["<COMMAND>", "<SUBCOMMAND>"]    # keyword chain below the module keyword
fields = { spacing = 1, value = 3 }     # 1-based positions after the keyword
types = { spacing = "float", value = "float" }

[[records]]
name = "method"
path = ["<COMMAND>", "<KEYWORD>"]
fields = { array = 1 }
[records.values.array]                  # deck keyword -> EMI Tool value
"<WENNER-KEYWORD>" = "wenner"
"<SCHLUMBERGER-KEYWORD>" = "schlumberger"

[[emit]]                                # writer template (constants verbatim, "{field}" filled)
record = "reading"
template = ["{spacing}", "", "{value}", "<CONSTANT>"]
```

Without an `[[emit]]` entry the writer writes the bound fields only, with empty fields in the
unbound positions between them.

Semantic records the mapping layer understands:

| record | fields | EMI Tool values |
|---|---|---|
| `units` | `system` | `si`, `imperial` (feet, ohm-ft) |
| `measurement_kind` | `quantity` | `resistance` (V/I in ohm), `resistivity` |
| `method` | `array` | `wenner`, `schlumberger` |
| `reading` | `spacing`, `value` | numbers in the deck's units |
| `layer` | `position`, `resistivity`, `thickness` | position `top`, `middle`, `bottom` |

The F05 reader refuses binary, database and output files; only plain-ASCII input decks are
read.
