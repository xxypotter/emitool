#!/bin/sh
# Runs every command of docs/guide.md in order (steps 0 to 9) on the shipped examples.
# Outputs go under runs/guide/ (git-ignored). Stops at the first failing command.
#   sh scripts/guide_walkthrough.sh      (Git Bash on Windows, any POSIX shell elsewhere; the
#                                         tested route on Windows)
# The same steps in PowerShell: scripts/guide_walkthrough.ps1 (its header gives the launchers).

set -eu
cd "$(dirname "$0")/.."

step() {
    echo ""
    echo "== $1"
}

started=$(date +%s)
rm -rf runs/guide
mkdir -p runs/guide

# Step 0: install and check
step "0 version";  uv run emitool version
step "0 help";     uv run emitool --help
step "0 schema";   uv run emitool schema --out runs/guide/case.schema.json
step "0 validate"; uv run emitool validate examples/row_fault_demo.toml

# Step 1: soil
step "1 validate soil";  uv run emitool validate examples/soil_wenner_demo.toml
step "1 run soil";       uv run emitool run examples/soil_wenner_demo.toml --out runs/guide/soil --report
step "1 run malagash";   uv run emitool run examples/soil_malagash_telford.toml --out runs/guide/soil_malagash
step "1 f05 skeleton";   uv run emitool f05-skeleton examples/f05_demo/soil_demo.F05 --out runs/guide/f05/skeleton.toml
step "1 f05 structure";  uv run emitool f05-import examples/f05_demo/soil_demo.F05
step "1 f05 import";     uv run emitool f05-import examples/f05_demo/soil_demo.F05 --specs examples/f05_demo/grammar --out runs/guide/f05/imported.toml
step "1 run imported";   uv run emitool run runs/guide/f05/imported.toml --out runs/guide/f05
step "1 f05 export";     uv run emitool f05-export runs/guide/f05/imported.toml --template examples/f05_demo/soil_demo.F05 --specs examples/f05_demo/grammar --out runs/guide/f05/exported.F05

# Step 2: route and circuits
step "2 kmz list";     uv run emitool kmz-list examples/row_demo.kml
step "2 kmz to case";  uv run emitool kmz-to-case examples/row_demo.kml --template examples/fault_ladder_demo.toml --pipe "P1 Demo 24in" --line "C1 Demo 345 kV" --cross-section examples/row_cross_section_demo.toml --towers vertices --fault-tower 3 --out runs/guide/row/case.toml
step "2 validate row"; uv run emitool validate runs/guide/row/case.toml
step "2 run row";      uv run emitool run runs/guide/row/case.toml --out runs/guide/row --report

# Step 3: energization
step "3 run source model"; uv run emitool run examples/row_source_model_demo.toml --out runs/guide/energization
step "3 sweep load";       uv run emitool sweep examples/row_source_model_demo.toml energization.source.terminal_2.load_impedance_ohm.r 40,60,80

# Step 4: steady state
step "4 validate steady"; uv run emitool validate examples/row_steady_state_demo.toml
step "4 run steady";      uv run emitool run examples/row_steady_state_demo.toml --out runs/guide/steady --report

# Step 5: fault
step "5 run fault";              uv run emitool run examples/row_fault_demo.toml --out runs/guide/fault --report
step "5 sweep split factor";     uv run emitool sweep examples/row_fault_demo.toml energization.fault.split_factor 0.4,0.6,0.8
step "5 run fault_ladder";       uv run emitool run examples/fault_ladder_demo.toml --out runs/guide/fault_ladder --report
step "5 run fault source model"; uv run emitool run examples/fault_source_model_demo.toml --out runs/guide/fault_source

# Step 6: mitigation
step "6 validate mitigation"; uv run emitool validate examples/row_mitigation_demo.toml
step "6 run mitigation";      uv run emitool run examples/row_mitigation_demo.toml --out runs/guide/mitigation --report
step "6 sweep ribbon end";    uv run emitool sweep examples/row_mitigation_demo.toml mitigation.zn_ribbon.end_m 1000,2000,3000
step "6 sweep decoupler";     uv run emitool sweep examples/row_mitigation_demo.toml mitigation.ssd_east.resistance_ohm 0.5,2,10

# Step 7: combined fault (coupled by default), the coupled demo and the appurtenance sweep
step "7 run combined";       uv run emitool run examples/fault_combined_demo.toml --out runs/guide/combined --report
step "7 run coupled";        uv run emitool run examples/fault_coupled_demo.toml --out runs/guide/coupled --report
step "7 sweep appurtenance"; uv run emitool sweep examples/fault_coupled_demo.toml appurtenances.ts_250.resistance_ohm 0,1,10

# Step 8: grounding from KMZ, LF and frequency-domain modes
step "8 kmz list";              uv run emitool kmz-list examples/substation_demo.kml
step "8 kmz to grounding lf";   uv run emitool kmz-to-grounding examples/substation_demo.kml --template examples/substation_demo_grounding.toml --mesh Yard --spacing-x 7 --spacing-y 7 --bars Lead --rods Rod --inject yard_perimeter --margin-m 12 --out runs/guide/substation/case.toml
step "8 run substation lf";     uv run emitool run runs/guide/substation/case.toml --out runs/guide/substation --report
step "8 kmz to grounding freq"; uv run emitool kmz-to-grounding examples/substation_demo.kml --template examples/substation_demo_grounding_freq.toml --mesh Yard --spacing-x 7 --spacing-y 7 --bars Lead --rods Rod --inject yard_perimeter --margin-m 12 --out runs/guide/substation_freq/case.toml
step "8 run substation freq";   uv run emitool run runs/guide/substation_freq/case.toml --out runs/guide/substation_freq --report
step "8 run pole";              uv run emitool run examples/pole_ground_multilayer.toml --out runs/guide/pole --report
step "8 run b1";                uv run emitool run examples/ieee80_b1_grid.toml --out runs/guide/b1
# Step 8b: full-wave harmonic impedance (the 40 s grid sweep is named in the guide, not run here)
step "8b run rod fullwave";     uv run emitool run examples/rod_harmonic_impedance.toml --out runs/guide/fullwave --report
# Step 8c: transient GPR by the frequency-domain method
step "8c run rod lightning";    uv run emitool run examples/rod_lightning_demo.toml --out runs/guide/transient --report

# Step 9: reports
steady=$(ls -d runs/guide/steady/*/ | head -n 1)
step "9 report pdf vtk"; uv run emitool report "$steady" --pdf --vtk

finished=$(date +%s)
echo ""
echo "guide walkthrough passed in $((finished - started)) s; outputs under runs/guide/"
