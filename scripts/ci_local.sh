#!/bin/sh
# Local CI: the steps of .github/workflows/ci.yml (sync, ruff, pytest with pinned threads), then
# `uv build` into dist/ and a smoke test of the wheel in a fresh virtual environment through the
# installed `emitool` console script (`emitool version` and one example run). Stops at the first
# failing step.
#   sh scripts/ci_local.sh            exactly the CI environment (dev extra, no numba)
#   sh scripts/ci_local.sh --fast     also installs the fast extra (compiled kernels)
# Git Bash is the tested route on Windows; scripts/ci_local.ps1 is the PowerShell form (its header
# gives the launchers).
# After a run without --fast, `uv sync --extra dev --extra fast` restores the compiled kernels.

set -eu
cd "$(dirname "$0")/.."

# Thread pins of the workflow (last-digit reproducibility of the benchmark asserts).
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONHASHSEED=0

extras="--extra dev"
if [ "${1:-}" = "--fast" ]; then
    extras="$extras --extra fast"
fi

step() {
    echo ""
    echo "== $1"
}

t_start=$(date +%s)
# shellcheck disable=SC2086
step "uv sync";             uv sync --locked $extras
step "ruff check";          uv run ruff check .
step "pytest (not oracle)"; uv run pytest -m "not oracle" --durations=10
t_tests=$(date +%s)

rm -rf dist
step "uv build"; uv build
wheel=$(ls dist/*.whl | head -n 1)
[ -n "$wheel" ] || { echo "uv build produced no wheel under dist/"; exit 1; }
echo "wheel: $wheel"

venv="${TMPDIR:-/tmp}/emitool-smoke-$$"
cleanup() { rm -rf "$venv"; }
trap cleanup EXIT
step "fresh venv";    uv venv "$venv"
# POSIX venvs hold bin/python and bin/emitool, Windows ones Scripts/python.exe and Scripts/emitool.exe.
if [ -x "$venv/bin/python" ]; then
    python="$venv/bin/python"; emitool_bin="$venv/bin/emitool"
else
    python="$venv/Scripts/python.exe"; emitool_bin="$venv/Scripts/emitool.exe"
fi
step "install wheel"; uv pip install --python "$python" "$wheel"
# The console script of [project.scripts], not `python -m`: a broken entry point must fail here.
[ -x "$emitool_bin" ] || { echo "the wheel installed no emitool console script at $emitool_bin"; exit 1; }
step "smoke: emitool version"; "$emitool_bin" version
rm -rf runs/ci_smoke
step "smoke: run an example";  "$emitool_bin" run examples/soil_wenner_demo.toml --out runs/ci_smoke

t_end=$(date +%s)
echo ""
echo "local CI passed: sync + ruff + pytest $((t_tests - t_start)) s, build + smoke $((t_end - t_tests)) s"
