"""3-D export of run results as VTK legacy ASCII files (ParaView / PyVista readable).

No binary dependency: the files are plain text. Conductor networks become POLYDATA line cells
carrying leakage currents, surface grids become STRUCTURED_GRID point data (potential, touch,
step), pipe profiles become a polyline with |V|, |I|, |E| (and coating stress for combined cases).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import xarray as xr

_HEADER = "# vtk DataFile Version 3.0\n{title}\nASCII\n"


def _scalars(name: str, values: np.ndarray) -> str:
    vals = "\n".join(format(float(v), ".6g") for v in values)
    return f"SCALARS {name} float 1\nLOOKUP_TABLE default\n{vals}\n"


def _write_conductors(ds: xr.Dataset, path: Path) -> Path:
    a = np.column_stack([ds["segment_ax_m"].values, ds["segment_ay_m"].values, ds["segment_az_m"].values])
    b = np.column_stack([ds["segment_bx_m"].values, ds["segment_by_m"].values, ds["segment_bz_m"].values])
    n = a.shape[0]
    pts = np.vstack([a, b])
    lines = [_HEADER.format(title="EMI Tool conductor network"), "DATASET POLYDATA\n", f"POINTS {2 * n} float\n"]
    lines.append("\n".join(f"{p[0]:.6g} {p[1]:.6g} {p[2]:.6g}" for p in pts) + "\n")
    lines.append(f"LINES {n} {3 * n}\n" + "\n".join(f"2 {i} {i + n}" for i in range(n)) + "\n")
    lines.append(f"CELL_DATA {n}\n")
    lines.append(_scalars("leakage_density", ds["leakage_density_a_per_m"].values))
    lines.append(_scalars("leakage", ds["leakage_a"].values))
    path.write_text("".join(lines), encoding="ascii")
    return path


def _write_surface(ds: xr.Dataset, k: int, path: Path) -> Path:
    x, y = ds[f"grid{k}_x"].values, ds[f"grid{k}_y"].values
    nx, ny = x.size, y.size
    lines = [_HEADER.format(title=f"EMI Tool surface grid {k}"), "DATASET STRUCTURED_GRID\n", f"DIMENSIONS {nx} {ny} 1\n", f"POINTS {nx * ny} float\n"]
    lines.append("\n".join(f"{xv:.6g} {yv:.6g} 0" for yv in y for xv in x) + "\n")
    lines.append(f"POINT_DATA {nx * ny}\n")
    for var, name in ((f"grid{k}_potential_v", "potential_v"), (f"grid{k}_touch_v", "touch_v"), (f"grid{k}_step_v", "step_v")):
        if var in ds:
            lines.append(_scalars(name, ds[var].values.ravel()))
    path.write_text("".join(lines), encoding="ascii")
    return path


def _write_pipe(ds: xr.Dataset, path: Path) -> Path:
    pts = np.column_stack([ds["profile_x_m"].values, ds["profile_y_m"].values, ds["profile_z_m"].values])
    n = pts.shape[0]
    lines = [_HEADER.format(title="EMI Tool pipe profile"), "DATASET POLYDATA\n", f"POINTS {n} float\n"]
    lines.append("\n".join(f"{p[0]:.6g} {p[1]:.6g} {p[2]:.6g}" for p in pts) + "\n")
    lines.append(f"LINES 1 {n + 1}\n{n} " + " ".join(str(i) for i in range(n)) + "\n")
    lines.append(f"POINT_DATA {n}\n")
    for var, name in (("v_mag", "v_mag"), ("i_mag", "i_mag"), ("e_mag_v_per_m", "e_mag"), ("coating_stress_v", "coating_stress_v"), ("touch_v", "touch_v"), ("earth_potential_mag", "earth_potential_mag")):
        if var in ds:
            lines.append(_scalars(name, ds[var].values))
    path.write_text("".join(lines), encoding="ascii")
    return path


def export_vtk(run_dir: str | Path) -> list[Path]:
    """Write the VTK files a run supports into ``run_dir``; return the paths."""
    run_dir = Path(run_dir)
    ds = xr.open_dataset(run_dir / "result.nc", engine="scipy")
    out: list[Path] = []
    try:
        if "frequency" in ds.dims:  # full-wave sweep: export the lowest frequency
            ds = ds.isel(frequency=0)
        if "segment_ax_m" in ds:
            out.append(_write_conductors(ds, run_dir / "conductors.vtk"))
        k = 0
        while f"grid{k}_potential_v" in ds:
            out.append(_write_surface(ds, k, run_dir / f"surface_grid{k}.vtk"))
            k += 1
        if "profile_x_m" in ds:
            out.append(_write_pipe(ds, run_dir / "pipe_profile.vtk"))
    finally:
        ds.close()
    manifest = run_dir / "vtk_manifest.json"
    manifest.write_text(json.dumps([p.name for p in out], indent=2) + "\n", encoding="utf-8")
    return out


def view_surface_potential(run_dir: str | Path):
    """Interactive PyVista view (optional dependency); falls back to the VTK export."""
    files = export_vtk(run_dir)
    try:
        import pyvista as pv
    except ImportError as exc:  # pragma: no cover - optional
        raise ImportError("PyVista is not installed; the VTK files were written and open in ParaView") from exc
    plotter = pv.Plotter()
    for f in files:
        plotter.add_mesh(pv.read(str(f)))
    return plotter
