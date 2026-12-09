# Local CI: the steps of .github/workflows/ci.yml (sync, ruff, pytest with pinned threads), then
# `uv build` into dist/ and a smoke test of the wheel in a fresh virtual environment through the
# installed `emitool` console script (`emitool version` and one example run). Stops at the first
# failing step.
#   pwsh scripts/ci_local.ps1            exactly the CI environment (dev extra, no numba)   (PowerShell 7)
#   pwsh scripts/ci_local.ps1 -Fast      also installs the fast extra (compiled kernels)
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts/ci_local.ps1 [-Fast]   (Windows PowerShell 5.1:
#       its default execution policy refuses .ps1 files, so a plain `powershell -File` fails)
# `sh scripts/ci_local.sh` under Git Bash is the tested route on Windows.
# After a run without -Fast, `uv sync --extra dev --extra fast` restores the compiled kernels.

param([switch]$Fast)

# Native tools (uv, pytest) write progress to stderr, which Windows PowerShell would turn into
# terminating errors under "Stop"; every step is checked through its exit code instead.
$ErrorActionPreference = "Continue"
Set-Location (Join-Path $PSScriptRoot "..")

# Thread pins of the workflow (last-digit reproducibility of the benchmark asserts).
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:PYTHONHASHSEED = "0"

$timings = @()

function Invoke-CiStep {
    param([string]$Label, [scriptblock]$Command)
    Write-Host ""
    Write-Host "== $Label"
    $t0 = Get-Date
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "step failed ($LASTEXITCODE): $Label" }
    $script:timings += [pscustomobject]@{ step = $Label; seconds = [math]::Round(((Get-Date) - $t0).TotalSeconds) }
}

$extras = @("--extra", "dev")
if ($Fast) { $extras += @("--extra", "fast") }

Invoke-CiStep "uv sync" { uv sync --locked @extras }
Invoke-CiStep "ruff check" { uv run ruff check . }
Invoke-CiStep "pytest (not oracle)" { uv run pytest -m "not oracle" --durations=10 }

if (Test-Path "dist") { Remove-Item -Recurse -Force "dist" }
Invoke-CiStep "uv build" { uv build }
$wheel = Get-ChildItem "dist/*.whl" | Select-Object -First 1
if (-not $wheel) { throw "uv build produced no wheel under dist/" }
Write-Host "wheel: $($wheel.Name)"

$venv = Join-Path ([System.IO.Path]::GetTempPath()) ("emitool-smoke-" + [System.Diagnostics.Process]::GetCurrentProcess().Id)
try {
    Invoke-CiStep "fresh venv" { uv venv "$venv" }
    # Windows venvs hold Scripts/python.exe and Scripts/emitool.exe, POSIX ones bin/python and
    # bin/emitool; decide after the venv exists.
    $python = Join-Path $venv "Scripts/python.exe"
    $emitool = Join-Path $venv "Scripts/emitool.exe"
    if (-not (Test-Path $python)) { $python = Join-Path $venv "bin/python"; $emitool = Join-Path $venv "bin/emitool" }
    if (-not (Test-Path $python)) { throw "uv venv left no interpreter under $venv" }
    Invoke-CiStep "install wheel" { uv pip install --python "$python" "$($wheel.FullName)" }
    # The console script of [project.scripts], not `python -m`: a broken entry point must fail here.
    if (-not (Test-Path $emitool)) { throw "the wheel installed no emitool console script at $emitool" }
    Invoke-CiStep "smoke: emitool version" { & $emitool version }
    if (Test-Path "runs/ci_smoke") { Remove-Item -Recurse -Force "runs/ci_smoke" }
    Invoke-CiStep "smoke: run an example" { & $emitool run examples/soil_wenner_demo.toml --out runs/ci_smoke }
}
finally {
    if (Test-Path $venv) { Remove-Item -Recurse -Force $venv -ErrorAction SilentlyContinue }
}

Write-Host ""
Write-Host "local CI passed"
$timings | Format-Table -AutoSize | Out-String | Write-Host
