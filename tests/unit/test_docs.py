"""Documentation consistency (Phase 10 item R): the guide's commands run on shipped files, the
walkthrough scripts carry the guide's commands in order and nothing else, every module note is
indexed and the verification record names every test file.

Acceptance:
  (a) every fenced ``bash`` block of docs/guide.md holds ``uv run emitool <command> ...`` lines whose
      command is a registered CLI command and whose ``examples/``, ``scripts/`` and ``docs/`` paths
      exist; the guide uses every CLI command at least once (so the check cannot pass on an empty
      guide);
  (b) scripts/guide_walkthrough.sh and scripts/guide_walkthrough.ps1 contain the guide's commands
      in the guide's order, compared token by token (command, files, flags, sweep parameters and
      values) after dropping only the guide's ``<run_id>`` placeholder and the shell variable that
      stands for it in the scripts, and run no emitool command the guide lacks unless it is listed
      in SCRIPT_ONLY_COMMANDS;
  (c) every docs/*.md other than the index is listed in docs/index.md;
  (d) docs/verification.md names every test file of every tier.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import typer.main

from emitool.cli.main import app

REPO = Path(__file__).resolve().parents[2]
DOCS = REPO / "docs"
GUIDE = DOCS / "guide.md"
INDEX = DOCS / "index.md"
VERIFICATION = DOCS / "verification.md"
SCRIPTS = [REPO / "scripts" / "guide_walkthrough.sh", REPO / "scripts" / "guide_walkthrough.ps1"]

# emitool commands a walkthrough script may run although the guide does not show them (keys as
# ``command_key`` builds them). None: every script command is a guide command.
SCRIPT_ONLY_COMMANDS: set[tuple[str, ...]] = set()

_FENCE = re.compile(r"^```(\w*)\s*$")
_PATH_TOKEN = re.compile(r"(?:examples|scripts|docs)/[\w./-]+")


def fenced_blocks(text: str) -> list[tuple[str, list[str]]]:
    """(info string, lines) for every fenced block of a Markdown text."""
    blocks: list[tuple[str, list[str]]] = []
    info: str | None = None
    lines: list[str] = []
    for line in text.splitlines():
        m = _FENCE.match(line.strip())
        if m and info is None:
            info, lines = m.group(1), []
        elif m:
            blocks.append((info, lines))
            info = None
        elif info is not None:
            lines.append(line)
    assert info is None, "unterminated fenced block"
    return blocks


def emitool_commands(lines: list[str]) -> list[list[str]]:
    """Tokenised ``uv run emitool ...`` commands of a block or script (prompts stripped)."""
    out = []
    for raw in lines:
        line = raw.strip()
        if line.startswith("$ "):
            line = line[2:]
        if "uv run emitool" not in line:
            continue
        line = line[line.index("uv run emitool") :]
        tokens = line.split()
        if tokens[-1] == "}":  # the closing brace of a PowerShell script block
            tokens = tokens[:-1]
        out.append(tokens)
    return out


def command_name(tokens: list[str]) -> str:
    return tokens[3] if len(tokens) > 3 and not tokens[3].startswith("-") else ""


def example_files(tokens: list[str]) -> tuple[str, ...]:
    return tuple(sorted(t.strip("\"'") for t in tokens if t.strip("\"'").startswith("examples/")))


def command_key(tokens: list[str]) -> tuple[str, ...]:
    """The command and every argument in order (files, flags, sweep parameter and values), less the
    guide's ``<run_id>`` placeholder and the shell or PowerShell variable (``"$steady"``) that
    stands for it in the scripts."""
    return tuple(t for t in tokens[3:] if "<" not in t and not t.strip("\"'").startswith("$"))


@pytest.fixture(scope="module")
def cli_commands() -> set[str]:
    return set(typer.main.get_command(app).commands)


@pytest.fixture(scope="module")
def guide_commands() -> list[list[str]]:
    cmds = []
    for info, lines in fenced_blocks(GUIDE.read_text(encoding="utf-8")):
        if info == "bash":
            cmds.extend(emitool_commands(lines))
    return cmds


def test_guide_commands_name_existing_cli_commands_and_files(cli_commands, guide_commands):
    assert len(guide_commands) >= 36
    used = set()
    for tokens in guide_commands:
        name = command_name(tokens)
        if not name:
            assert tokens[3:] == ["--help"], f"{' '.join(tokens)}: no command"
            continue
        assert name in cli_commands, f"{' '.join(tokens)}: {name!r} is not an emitool command"
        used.add(name)
        for tok in tokens:
            for path in _PATH_TOKEN.findall(tok):
                if "<" in tok:
                    continue  # a placeholder such as runs/guide/<run_id>
                assert (REPO / path).exists(), f"{' '.join(tokens)}: {path} does not exist"
    assert used == cli_commands, f"guide does not use {sorted(cli_commands - used)}"


def test_guide_paths_in_prose_exist():
    """Every examples/, scripts/ or docs/ path the guide mentions anywhere exists."""
    text = GUIDE.read_text(encoding="utf-8")
    missing = sorted({p for p in _PATH_TOKEN.findall(text) if "<" not in p and not (REPO / p.rstrip(".,;:)")).exists()})
    assert missing == [], missing


@pytest.mark.parametrize("script", SCRIPTS, ids=[p.name for p in SCRIPTS])
def test_walkthrough_scripts_carry_the_guide_commands_in_order(script, guide_commands, cli_commands):
    assert script.exists(), script
    script_cmds = emitool_commands(script.read_text(encoding="utf-8").splitlines())
    assert script_cmds, f"{script.name} holds no emitool command"
    for tokens in script_cmds:
        assert command_name(tokens) in cli_commands or tokens[3:] == ["--help"], " ".join(tokens)
        for f in example_files(tokens):
            assert (REPO / f).exists(), f"{script.name}: {f} does not exist"
    want = [command_key(t) for t in guide_commands]
    have = [command_key(t) for t in script_cmds]
    k = 0
    for item in have:
        if k < len(want) and item == want[k]:
            k += 1
    assert k == len(want), f"{script.name} misses or reorders the guide command: {' '.join(want[k])}"
    extra = [item for item in have if item not in want and item not in SCRIPT_ONLY_COMMANDS]
    assert extra == [], f"{script.name} runs commands the guide lacks: {[' '.join(e) for e in extra]}"


def test_every_doc_is_listed_in_the_index():
    index = INDEX.read_text(encoding="utf-8")
    listed = set(re.findall(r"`([\w-]+\.md)`", index))
    docs = sorted(p.name for p in DOCS.glob("*.md") if p.name != "index.md")
    assert docs, "no module notes under docs/"
    missing = [name for name in docs if name not in listed]
    assert missing == [], f"not listed in docs/index.md: {missing}"


def test_verification_record_names_every_test_file():
    text = VERIFICATION.read_text(encoding="utf-8")
    for tier in ("unit", "benchmark", "needs_confirmation", "oracle", "roundtrip"):
        for p in sorted((REPO / "tests" / tier).glob("test_*.py")):
            assert f"{tier}/{p.name}" in text, f"docs/verification.md does not name tests/{tier}/{p.name}"
    assert "needs_confirmation" in text and "oracle" in text
