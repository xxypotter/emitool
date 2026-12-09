# Runs every command of docs/guide.md in order (steps 0 to 9) on the shipped examples.
# Outputs go under runs/guide/ (git-ignored). Stops at the first failing command.
#   pwsh scripts/guide_walkthrough.ps1                                                 (PowerShell 7)
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts/guide_walkthrough.ps1  (Windows PowerShell 5.1:
#       its default execution policy refuses .ps1 files, so a plain `powershell -File` fails)
# `sh scripts/guide_walkthrough.sh` under Git Bash is the tested route on Windows.

# Native tools write progress to stderr, which Windows PowerShell would turn into terminating
# errors under "Stop"; every step is checked through its exit code instead.
$ErrorActionPreference = "Continue"
Set-Location (Join-Path $PSScriptRoot "..")

function Invoke-Step {
    param([string]$Label, [scriptblock]$Command)
    Write-Host ""
    Write-Host "== $Label"
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "step failed ($LASTEXITCODE): $Label" }
}

function Get-RunDir {
    param([string]$Out)
    $dirs = Get-ChildItem -Path $Out -Directory | Sort-Object Name
    if ($dirs.Count -ne 1) { throw "expected exactly one run under $Out, found $($dirs.Count)" }
    return $dirs[0].FullName
}

$started = Get-Date
if (Test-Path "runs/guide") { Remove-Item -Recurse -Force "runs/guide" }
New-Item -ItemType Directory -Force "runs/guide" | Out-Null

# Step 0: install and check
Invoke-Step "0 version" { uv run emitool version }
Invoke-Step "0 help" { uv run emitool --help }
Invoke-Step "0 schema" { uv run emitool schema --out runs/guide/case.schema.json }
Invoke-Step "0 validate" { uv run emitool validate examples/row_fault_demo.toml }

# Step 1: soil
Invoke-Step "1 validate soil" { uv run emitool validate examples/soil_wenner_demo.toml }
Invoke-Step "1 run soil" { uv run emitool run examples/soil_wenner_demo.toml --out runs/guide/soil --report }
Invoke-Step "1 run malagash" { uv run emitool run examples/soil_malagash_telford.toml --out runs/guide/soil_malagash }
Invoke-Step "1 f05 skeleton" { uv run emitool f05-skeleton examples/f05_demo/soil_demo.F05 --out runs/guide/f05/skeleton.toml }
Invoke-Step "1 f05 structure" { uv run emitool f05-import examples/f05_demo/soil_demo.F05 }
Invoke-Step "1 f05 import" { uv run emitool f05-import examples/f05_demo/soil_demo.F05 --specs examples/f05_demo/grammar --out runs/guide/f05/imported.toml }
Invoke-Step "1 run imported" { uv run emitool run runs/guide/f05/imported.toml --out runs/guide/f05 }
Invoke-Step "1 f05 export" { uv run emitool f05-export runs/guide/f05/imported.toml --template examples/f05_demo/soil_demo.F05 --specs examples/f05_demo/grammar --out runs/guide/f05/exported.F05 }

# Step 2: route and circuits
Invoke-Step "2 kmz list" { uv run emitool kmz-list examples/row_demo.kml }
Invoke-Step "2 kmz to case" { uv run emitool kmz-to-case examples/row_demo.kml --template examples/fault_ladder_demo.toml --pipe "P1 Demo 24in" --line "C1 Demo 345 kV" --cross-section examples/row_cross_section_demo.toml --towers vertices --fault-tower 3 --out runs/guide/row/case.toml }
Invoke-Step "2 validate row" { uv run emitool validate runs/guide/row/case.toml }
Invoke-Step "2 run row" { uv run emitool run runs/guide/row/case.toml --out runs/guide/row --report }

# Step 3: energization
Invoke-Step "3 run source model" { uv run emitool run examples/row_source_model_demo.toml --out runs/guide/energization }
Invoke-Step "3 sweep load" { uv run emitool sweep examples/row_source_model_demo.toml energization.source.terminal_2.load_impedance_ohm.r 40,60,80 }

# Step 4: steady state
Invoke-Step "4 validate steady" { uv run emitool validate examples/row_steady_state_demo.toml }
Invoke-Step "4 run steady" { uv run emitool run examples/row_steady_state_demo.toml --out runs/guide/steady --report }

# Step 5: fault
Invoke-Step "5 run fault" { uv run emitool run examples/row_fault_demo.toml --out runs/guide/fault --report }
Invoke-Step "5 sweep split factor" { uv run emitool sweep examples/row_fault_demo.toml energization.fault.split_factor 0.4,0.6,0.8 }
Invoke-Step "5 run fault_ladder" { uv run emitool run examples/fault_ladder_demo.toml --out runs/guide/fault_ladder --report }
Invoke-Step "5 run fault source model" { uv run emitool run examples/fault_source_model_demo.toml --out runs/guide/fault_source }

# Step 6: mitigation
Invoke-Step "6 validate mitigation" { uv run emitool validate examples/row_mitigation_demo.toml }
Invoke-Step "6 run mitigation" { uv run emitool run examples/row_mitigation_demo.toml --out runs/guide/mitigation --report }
Invoke-Step "6 sweep ribbon end" { uv run emitool sweep examples/row_mitigation_demo.toml mitigation.zn_ribbon.end_m 1000,2000,3000 }
Invoke-Step "6 sweep decoupler" { uv run emitool sweep examples/row_mitigation_demo.toml mitigation.ssd_east.resistance_ohm 0.5,2,10 }

# Step 7: combined fault (coupled by default), the coupled demo and the appurtenance sweep
Invoke-Step "7 run combined" { uv run emitool run examples/fault_combined_demo.toml --out runs/guide/combined --report }
Invoke-Step "7 run coupled" { uv run emitool run examples/fault_coupled_demo.toml --out runs/guide/coupled --report }
Invoke-Step "7 sweep appurtenance" { uv run emitool sweep examples/fault_coupled_demo.toml appurtenances.ts_250.resistance_ohm 0,1,10 }

# Step 8: grounding from KMZ, LF and frequency-domain modes
Invoke-Step "8 kmz list" { uv run emitool kmz-list examples/substation_demo.kml }
Invoke-Step "8 kmz to grounding lf" { uv run emitool kmz-to-grounding examples/substation_demo.kml --template examples/substation_demo_grounding.toml --mesh Yard --spacing-x 7 --spacing-y 7 --bars Lead --rods Rod --inject yard_perimeter --margin-m 12 --out runs/guide/substation/case.toml }
Invoke-Step "8 run substation lf" { uv run emitool run runs/guide/substation/case.toml --out runs/guide/substation --report }
Invoke-Step "8 kmz to grounding freq" { uv run emitool kmz-to-grounding examples/substation_demo.kml --template examples/substation_demo_grounding_freq.toml --mesh Yard --spacing-x 7 --spacing-y 7 --bars Lead --rods Rod --inject yard_perimeter --margin-m 12 --out runs/guide/substation_freq/case.toml }
Invoke-Step "8 run substation freq" { uv run emitool run runs/guide/substation_freq/case.toml --out runs/guide/substation_freq --report }
Invoke-Step "8 run pole" { uv run emitool run examples/pole_ground_multilayer.toml --out runs/guide/pole --report }
Invoke-Step "8 run b1" { uv run emitool run examples/ieee80_b1_grid.toml --out runs/guide/b1 }
# Step 8b: full-wave harmonic impedance (the 40 s grid sweep is named in the guide, not run here)
Invoke-Step "8b run rod fullwave" { uv run emitool run examples/rod_harmonic_impedance.toml --out runs/guide/fullwave --report }
# Step 8c: transient GPR by the frequency-domain method
Invoke-Step "8c run rod lightning" { uv run emitool run examples/rod_lightning_demo.toml --out runs/guide/transient --report }

# Step 9: reports
$steady = Get-RunDir "runs/guide/steady"
Invoke-Step "9 report pdf vtk" { uv run emitool report "$steady" --pdf --vtk }

$elapsed = (Get-Date) - $started
Write-Host ""
Write-Host ("guide walkthrough passed in {0:N0} s; outputs under runs/guide/" -f $elapsed.TotalSeconds)
