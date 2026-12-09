# Reports and 3-D export (Phase 4)

```
uv run emitool report runs/<run_id>            # report.html (figures embedded as PNG)
uv run emitool report runs/<run_id> --pdf      # report.pdf as well
uv run emitool report runs/<run_id> --vtk      # VTK legacy files for ParaView / PyVista
```

The report reads only EMI Tool's own artifacts (`result.json`, `result.nc`, `provenance.json`).
Its header and the PDF cover carry the limitation statement "Independent implementation of
published methods. PASS/FAIL rows compare results with the limits in the case file; results
require review by a qualified engineer. No warranty (MIT License)." The text summary of `run`
prints the second sentence of it under the criteria table.
The report carries the headline tables of the run kind (soil layers and fit, LEF profile and
sections, grounding resistance and surface grids, combined fault stresses with the coupled and
superposed values, appurtenance touch and ribbon conductive currents, docs/combined.md), the
criteria table with PASS/FAIL, the notes the solver recorded, the figures, the provenance record
(tool version, case file path, case SHA-256, timestamp, platform, dependency versions, thread pins)
and the solver settings.

VTK export: `conductors.vtk` (line cells with leakage density), `surface_grid<k>.vtk`
(structured grid with potential, touch and step), `pipe_profile.vtk` (polyline with |V|, |I|, |E|
and, for combined cases, coating stress and touch). PyVista is optional; the files open in ParaView.

Figures use matplotlib (dev / viz extra). The engine never imports plotting code.
