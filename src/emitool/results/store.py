"""xarray result store with a provenance record (design Section 2, agent operability).

Every run writes ``result.nc`` (NetCDF through SciPy's built-in writer, no extra binary
dependency), ``result.json`` (summary) and ``provenance.json`` (tool version, case SHA-256,
dependency versions, platform, solver settings, run id).
"""

from __future__ import annotations

import json
import os
import platform
import secrets
import sys
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from emitool import __version__

_DEPS = ("numpy", "scipy", "pydantic", "xarray", "typer", "pint")
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def new_run_id() -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{secrets.token_hex(3)}"


def _dep_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for name in _DEPS:
        try:
            out[name] = _pkg_version(name)
        except PackageNotFoundError:
            out[name] = "missing"
    return out


def provenance_record(loaded, run_id: str | None = None, settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """Provenance for a run of ``loaded`` (an ``emitool.io.loader.LoadedCase``)."""
    return {
        "tool": "emitool",
        "tool_version": __version__,
        "run_id": run_id or new_run_id(),
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "case_path": str(loaded.path),
        "case_name": loaded.case.meta.name,
        "case_sha256": loaded.sha256,
        "schema_version": loaded.case.meta.schema_version,
        "analysis_mode": loaded.case.analysis.mode,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "dependencies": _dep_versions(),
        "threads": {k: os.environ.get(k) for k in _THREAD_VARS},
        "settings": settings or {},
    }


# --------------------------------------------------------------------------------------
# Soil inversion results
# --------------------------------------------------------------------------------------
def _layer_rows(result) -> list[dict[str, Any]]:
    model = result.model
    n = model.n_layers
    ci_rho = getattr(result, "rho_ci95_factor", None)
    ci_th = getattr(result, "thickness_ci95_factor", None)
    rows = []
    for i in range(n):
        rows.append(
            {
                "rho_ohm_m": float(model.rho[i]),
                "rho_ci95_factor": None if ci_rho is None else float(ci_rho[i]),
                "thickness_m": None if i == n - 1 else float(model.thickness[i]),
                "thickness_ci95_factor": None if (ci_th is None or i == n - 1) else float(ci_th[i]),
                "depth_to_bottom_m": None if i == n - 1 else float(model.interface_depths_m[i]),
            }
        )
    return rows


def soil_inversion_summary(result) -> dict[str, Any]:
    """JSON-ready summary of an ``InversionResult`` or ``OccamResult``."""
    model = result.model
    dz = model.dar_zarrouk()
    out: dict[str, Any] = {
        "method": getattr(result, "method", ""),
        "residual": getattr(result, "residual", "log"),
        "n_layers": model.n_layers,
        "curve_type": getattr(result, "curve_type", ""),
        "converged": bool(getattr(result, "converged", True)),
        "message": getattr(result, "message", ""),
        "rms_log": float(result.rms_log),
        "rms_rel_pct": float(result.rms_rel_pct),
        "rmse_ohm_m": float(result.rmse_ohm_m),
        "chi2": float(result.chi2),
        "dof": int(getattr(result, "dof", 0)),
        "aic": None if getattr(result, "aic", None) is None else float(result.aic),
        "bic": None if getattr(result, "bic", None) is None else float(result.bic),
        "layers": _layer_rows(result),
        "dar_zarrouk": {k: [float(x) for x in np.atleast_1d(v)] for k, v in dz.items()},
        "rho_a_calc_ohm_m": [float(x) for x in result.rho_a_calc],
    }
    corr = getattr(result, "correlation", None)
    if corr is not None:
        out["parameter_names"] = list(getattr(result, "parameter_names", []))
        out["correlation"] = [[float(x) for x in row] for row in np.atleast_2d(corr)]
    return out


def soil_inversion_dataset(sounding, result, provenance: dict[str, Any]) -> xr.Dataset:
    model = result.model
    n = model.n_layers
    th = np.full(n, np.nan)
    th[: n - 1] = model.thickness
    rho_ci = getattr(result, "rho_ci95_factor", None)
    th_ci = getattr(result, "thickness_ci95_factor", None)
    ds = xr.Dataset(
        data_vars={
            "rho_a_obs": ("reading", sounding.rho_a_ohm_m.astype(float)),
            "rho_a_calc": ("reading", np.asarray(result.rho_a_calc, float)),
            "residual_log": ("reading", np.log(sounding.rho_a_ohm_m) - np.log(np.asarray(result.rho_a_calc, float))),
            "layer_rho": ("layer", model.rho.astype(float)),
            "layer_thickness": ("layer", th),
            "layer_rho_ci95_factor": ("layer", np.full(n, np.nan) if rho_ci is None else np.asarray(rho_ci, float)),
            "layer_thickness_ci95_factor": (
                "layer",
                np.full(n, np.nan) if th_ci is None else np.append(np.asarray(th_ci, float), np.nan),
            ),
        },
        coords={
            "reading": np.arange(sounding.n, dtype=np.int32),
            "abscissa_m": ("reading", sounding.abscissa_m.astype(float)),
            "layer": np.arange(n, dtype=np.int32),
        },
        attrs={
            "title": "EMI Tool soil resistivity inversion (layered earth)",
            "array": sounding.array,
            "method": str(getattr(result, "method", "")),
            "n_layers": int(n),
            "rms_log": float(result.rms_log),
            "rms_rel_pct": float(result.rms_rel_pct),
            "chi2": float(result.chi2),
            "curve_type": str(getattr(result, "curve_type", "")),
            "converged": int(bool(getattr(result, "converged", True))),
            "units_rho": "ohm*m",
            "units_length": "m",
            "provenance_json": json.dumps(provenance, default=str),
        },
    )
    return ds


def save_dataset(ds: xr.Dataset, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(p, engine="scipy", format="NETCDF3_64BIT")
    return p


def load_dataset(path: str | Path) -> xr.Dataset:
    return xr.open_dataset(path, engine="scipy")


def dump_json(obj: Any, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")
    return p


# --------------------------------------------------------------------------------------
# Grounding results
# --------------------------------------------------------------------------------------
def grounding_summary(solution, grids: list | None = None, criteria_results=None, ieee80_check: dict | None = None) -> dict[str, Any]:
    s = solution.summary()
    s["grids"] = [
        {
            "name": name,
            "x_min_m": float(g.x[0]),
            "x_max_m": float(g.x[-1]),
            "y_min_m": float(g.y[0]),
            "y_max_m": float(g.y[-1]),
            "spacing_m": float(g.x[1] - g.x[0]) if g.x.size > 1 else None,
            "stride_m": g.stride_m,
            "touch_max_v": g.touch_max_v,
            "touch_argmax_m": list(g.touch_argmax_m),
            "step_max_v": g.step_max_v,
            "step_argmax_m": list(g.step_argmax_m),
            "potential_max_v": g.potential_max_v,
            "method": g.method,
        }
        for name, g in (grids or [])
    ]
    # how the surface potentials were evaluated: "image" (image series), "layered_direct"
    # (digital-filter kernel) or "layered_tabulated" (grade-level table, engine.grounding.surface)
    s["surface_method"] = grids[0][1].method if grids else None
    s["criteria"] = [c.as_dict() for c in (criteria_results or [])]
    s["all_criteria_pass"] = all(c.passed for c in (criteria_results or [])) if criteria_results else None
    if ieee80_check is not None:
        s["ieee80_closed_forms"] = ieee80_check
    return s


def grounding_dataset(solution, provenance: dict[str, Any], grids: list | None = None, criteria_results=None) -> xr.Dataset:
    seg = solution.segmentation
    mid = seg.mid
    leak = np.asarray(solution.leakage_a)
    data_vars: dict[str, Any] = {
        "segment_x_m": ("segment", mid[:, 0]),
        "segment_y_m": ("segment", mid[:, 1]),
        "segment_z_m": ("segment", mid[:, 2]),
        "segment_ax_m": ("segment", seg.a[:, 0]),
        "segment_ay_m": ("segment", seg.a[:, 1]),
        "segment_az_m": ("segment", seg.a[:, 2]),
        "segment_bx_m": ("segment", seg.b[:, 0]),
        "segment_by_m": ("segment", seg.b[:, 1]),
        "segment_bz_m": ("segment", seg.b[:, 2]),
        "segment_length_m": ("segment", seg.length),
        "segment_electrode": ("segment", seg.electrode.astype(np.int32)),
        "leakage_a": ("segment", np.abs(leak)),
        "leakage_density_a_per_m": ("segment", np.abs(leak) / seg.length),
    }
    coords: dict[str, Any] = {"segment": np.arange(seg.n, dtype=np.int32)}
    if np.iscomplexobj(leak):
        data_vars["leakage_angle_deg"] = ("segment", np.degrees(np.angle(leak)))
        v = np.asarray(solution.node_potentials)
        data_vars["node_potential_v"] = ("node", np.abs(v))
        data_vars["node_potential_angle_deg"] = ("node", np.degrees(np.angle(v)))
        data_vars["node_x_m"] = ("node", seg.nodes[:, 0])
        data_vars["node_y_m"] = ("node", seg.nodes[:, 1])
        data_vars["node_z_m"] = ("node", seg.nodes[:, 2])
        coords["node"] = np.arange(seg.n_nodes, dtype=np.int32)
    for k, (_name, g) in enumerate(grids or []):
        xd, yd = f"grid{k}_x", f"grid{k}_y"
        coords[xd] = g.x
        coords[yd] = g.y
        data_vars[f"grid{k}_potential_v"] = ((yd, xd), g.potential_v)
        data_vars[f"grid{k}_touch_v"] = ((yd, xd), g.touch_v)
        data_vars[f"grid{k}_step_v"] = ((yd, xd), g.step_v)
    attrs: dict[str, Any] = {
        "title": "EMI Tool grounding solve (method of moments)",
        "units_v": "V to remote earth",
        "units_length": "m",
        "criteria_json": json.dumps([c.as_dict() for c in (criteria_results or [])], default=str),
        "provenance_json": json.dumps(provenance, default=str),
        "summary_json": json.dumps(solution.summary(), default=str),
    }
    if hasattr(solution, "resistance_ohm"):
        attrs["resistance_ohm"] = float(solution.resistance_ohm)
    else:
        z = solution.impedance_ohm
        attrs["impedance_real_ohm"] = float(z.real)
        attrs["impedance_imag_ohm"] = float(z.imag)
        attrs["frequency_hz"] = float(solution.frequency_hz)
    attrs["gpr_v"] = float(solution.gpr_v)
    attrs["injection_a"] = float(solution.injection_a)
    return xr.Dataset(data_vars=data_vars, coords=coords, attrs=attrs)


# --------------------------------------------------------------------------------------
# Full-wave (em_fields) sweep results
# --------------------------------------------------------------------------------------
def _grid_row(name: str, g, frequency_hz: float) -> dict[str, Any]:
    return {
        "name": name,
        "frequency_hz": float(frequency_hz),
        "x_min_m": float(g.x[0]),
        "x_max_m": float(g.x[-1]),
        "y_min_m": float(g.y[0]),
        "y_max_m": float(g.y[-1]),
        "spacing_m": float(g.x[1] - g.x[0]) if g.x.size > 1 else None,
        "stride_m": g.stride_m,
        "touch_max_v": g.touch_max_v,
        "touch_argmax_m": list(g.touch_argmax_m),
        "step_max_v": g.step_max_v,
        "step_argmax_m": list(g.step_argmax_m),
        "potential_max_v": g.potential_max_v,
        "method": g.method,
    }


def fullwave_summary(sweep, grids: list | None = None) -> dict[str, Any]:
    """Sweep summary (``FullwaveSweep.summary``) plus one grid row per surface grid and frequency;
    ``grids`` is ``[(name, [SurfaceGrid per sweep frequency]), ...]``."""
    s = sweep.summary()
    s["grids"] = [_grid_row(name, g, f) for name, per_f in (grids or []) for f, g in zip(sweep.frequencies_hz, per_f, strict=True)]
    s["surface_method"] = grids[0][1][0].method if grids else None
    s["criteria"] = []
    s["all_criteria_pass"] = None
    return s


def fullwave_dataset(sweep, provenance: dict[str, Any], grids: list | None = None) -> xr.Dataset:
    """Dataset with a ``frequency`` dimension: Z(f) (magnitude, angle, real, imaginary, the static
    reference where |k| D is within its bound and the gauge term), GPR, node potentials and segment
    currents per frequency, the segment geometry, and the surface grids as
    ``(frequency, grid{k}_y, grid{k}_x)``."""
    from emitool.engine.fullwave.solve import STATIC_REFERENCE_KD_MAX

    seg = sweep.segmentation
    mid = seg.mid
    freqs = np.asarray(sweep.frequencies_hz, dtype=float)
    z = sweep.impedance_ohm
    zs = sweep.impedance_static_reference_ohm
    c = np.array([sol.gauge_offset_ohm for sol in sweep.solutions], dtype=complex)
    v = np.stack([sol.node_potentials for sol in sweep.solutions])
    leak = np.stack([sol.leakage_a for sol in sweep.solutions])
    series = np.stack([sol.series_currents_a for sol in sweep.solutions])
    data_vars: dict[str, Any] = {
        "impedance_magnitude_ohm": ("frequency", np.abs(z)),
        "impedance_angle_deg": ("frequency", np.degrees(np.angle(z))),
        "impedance_real_ohm": ("frequency", z.real),
        "impedance_imag_ohm": ("frequency", z.imag),
        "impedance_static_reference_magnitude_ohm": ("frequency", np.abs(zs)),
        "impedance_static_reference_angle_deg": ("frequency", np.degrees(np.angle(zs))),
        "static_reference_kd": ("frequency", np.array([sol.static_reference_kd for sol in sweep.solutions], dtype=float)),
        "gauge_offset_real_ohm": ("frequency", c.real),
        "gauge_offset_imag_ohm": ("frequency", c.imag),
        "gpr_v": ("frequency", sweep.gpr_v),
        "skin_depth_m": ("frequency", np.array([sol.medium.skin_depth_m(f) for sol, f in zip(sweep.solutions, freqs, strict=True)])),
        "wavelength_m": ("frequency", np.array([sol.medium.wavelength_m(f) for sol, f in zip(sweep.solutions, freqs, strict=True)])),
        "node_potential_v": (("frequency", "node"), np.abs(v)),
        "node_potential_angle_deg": (("frequency", "node"), np.degrees(np.angle(v))),
        "leakage_a": (("frequency", "segment"), np.abs(leak)),
        "leakage_angle_deg": (("frequency", "segment"), np.degrees(np.angle(leak))),
        "leakage_density_a_per_m": (("frequency", "segment"), np.abs(leak) / seg.length[None, :]),
        "series_current_a": (("frequency", "segment"), np.abs(series)),
        "series_current_angle_deg": (("frequency", "segment"), np.degrees(np.angle(series))),
        "node_x_m": ("node", seg.nodes[:, 0]),
        "node_y_m": ("node", seg.nodes[:, 1]),
        "node_z_m": ("node", seg.nodes[:, 2]),
        "segment_x_m": ("segment", mid[:, 0]),
        "segment_y_m": ("segment", mid[:, 1]),
        "segment_z_m": ("segment", mid[:, 2]),
        "segment_ax_m": ("segment", seg.a[:, 0]),
        "segment_ay_m": ("segment", seg.a[:, 1]),
        "segment_az_m": ("segment", seg.a[:, 2]),
        "segment_bx_m": ("segment", seg.b[:, 0]),
        "segment_by_m": ("segment", seg.b[:, 1]),
        "segment_bz_m": ("segment", seg.b[:, 2]),
        "segment_length_m": ("segment", seg.length),
        "segment_electrode": ("segment", seg.electrode.astype(np.int32)),
    }
    coords: dict[str, Any] = {"frequency": freqs, "node": np.arange(seg.n_nodes, dtype=np.int32), "segment": np.arange(seg.n, dtype=np.int32)}
    for k, (_name, per_f) in enumerate(grids or []):
        xd, yd = f"grid{k}_x", f"grid{k}_y"
        coords[xd] = per_f[0].x
        coords[yd] = per_f[0].y
        data_vars[f"grid{k}_potential_v"] = (("frequency", yd, xd), np.stack([g.potential_v for g in per_f]))
        data_vars[f"grid{k}_touch_v"] = (("frequency", yd, xd), np.stack([g.touch_v for g in per_f]))
        data_vars[f"grid{k}_step_v"] = (("frequency", yd, xd), np.stack([g.step_v for g in per_f]))
    first = sweep.solutions[0]
    attrs: dict[str, Any] = {
        "title": "EMI Tool full-wave harmonic impedance sweep (em_fields)",
        "units_v": "V, Lorenz-gauge scalar potential",
        "units_length": "m",
        "units_frequency": "Hz",
        "injection_a": float(first.injection_a),
        "injection_node": int(first.injection_node),
        "rho_ohm_m": float(sweep.medium.rho_ohm_m),
        "eps_r": float(sweep.medium.eps_r),
        "static_reference_kd_max": float(STATIC_REFERENCE_KD_MAX),
        "static_reference_note": "impedance_static_reference_* is NaN where |k| D exceeds static_reference_kd_max (D the bounding-box diagonal of the nodes and their images)",
        "criteria_json": json.dumps([]),
        "provenance_json": json.dumps(provenance, default=str),
        "summary_json": json.dumps(sweep.summary(), default=str),
    }
    return xr.Dataset(data_vars=data_vars, coords=coords, attrs=attrs)


# --------------------------------------------------------------------------------------
# Transient (frequency-domain method) results
# --------------------------------------------------------------------------------------
def transient_summary(sol) -> dict[str, Any]:
    """``TransientSolution.summary`` with the harmonic sweep summary of the em_fields mode under
    ``"harmonic"``; no criteria (the transient outputs are crest values)."""
    s = sol.summary()
    s["harmonic"] = fullwave_summary(sol.sweep)
    s["criteria"] = []
    s["all_criteria_pass"] = None
    return s


def transient_dataset(sol, provenance: dict[str, Any]) -> xr.Dataset:
    """The full-wave sweep dataset plus ``time`` and ``fft_frequency`` coordinates: the current,
    the GPR and the transient impedance against time, the crest per node (and the node histories
    when stored), the probe potentials, touch and step with the probe coordinates, the current
    spectrum and the interpolated impedance on the FFT grid; the headline numbers as attributes."""
    ds = fullwave_dataset(sol.sweep, provenance)
    g = sol.grid
    ds = ds.assign_coords(time=g.time_s, fft_frequency=g.frequency_hz)
    spec = np.asarray(sol.current_spectrum_a_s, dtype=complex)
    h = np.asarray(sol.impedance_grid_ohm, dtype=complex)
    data_vars: dict[str, Any] = {
        "transient_current_a": ("time", np.asarray(sol.current_a, dtype=float)),
        "transient_gpr_v": ("time", np.asarray(sol.gpr_v, dtype=float)),
        "transient_impedance_ohm": ("time", np.asarray(sol.transient_impedance_ohm, dtype=float)),
        "node_crest_v": ("node", np.asarray(sol.node_crest_v, dtype=float)),
        "current_spectrum_a_s": ("fft_frequency", np.abs(spec)),
        "current_spectrum_angle_deg": ("fft_frequency", np.degrees(np.angle(spec))),
        "impedance_interpolated_magnitude_ohm": ("fft_frequency", np.abs(h)),
        "impedance_interpolated_angle_deg": ("fft_frequency", np.degrees(np.angle(h))),
    }
    if sol.node_potential_v is not None:
        data_vars["transient_node_potential_v"] = (("time", "node"), np.asarray(sol.node_potential_v, dtype=float))
    n_p = len(sol.probes)
    if n_p:
        ds = ds.assign_coords(probe=np.arange(n_p, dtype=np.int32))
        pts = np.stack([p.point_m for p in sol.probes])
        partner = np.array([p.step_to_m if p.step_to_m is not None else [np.nan, np.nan, np.nan] for p in sol.probes], dtype=float)
        data_vars.update(
            {
                "probe_potential_v": (("time", "probe"), np.asarray(sol.probe_potential_v, dtype=float)),
                "probe_touch_v": (("time", "probe"), np.asarray(sol.touch_v, dtype=float)),
                "probe_step_v": (("time", "probe"), np.asarray(sol.step_v, dtype=float)),
                "probe_name": ("probe", np.asarray([p.name for p in sol.probes], dtype=str)),
                "probe_x_m": ("probe", pts[:, 0]),
                "probe_y_m": ("probe", pts[:, 1]),
                "probe_z_m": ("probe", pts[:, 2]),
                "probe_step_x_m": ("probe", partner[:, 0]),
                "probe_step_y_m": ("probe", partner[:, 1]),
                "probe_step_z_m": ("probe", partner[:, 2]),
                "probe_transfer_dc_v_per_a": ("probe", np.asarray(sol.probe_transfer_dc_v_per_a, dtype=float)),
            }
        )
    ds = ds.assign(**data_vars)
    marks = sol.current_marks
    summary = transient_summary(sol)
    ds.attrs.update(
        {
            "title": "EMI Tool transient GPR by the frequency-domain method on the full-wave sweep (transient)",
            "units_time": "s",
            "units_fft_frequency": "Hz",
            "time_step_s": float(g.dt_s),
            "window_s": float(g.window_s),
            "n_fft": int(g.n_fft),
            "r_lf_ohm": sol.r_lf_ohm,
            "impulse_impedance_ohm": sol.impulse_impedance_ohm,
            "impulse_coefficient": sol.impulse_coefficient,
            "gpr_crest_v": sol.gpr_crest_v,
            "gpr_crest_time_s": sol.gpr_crest_time_s,
            "current_crest_a": marks["crest_a"],
            "current_crest_time_s": marks["crest_time_s"],
            "lag_s": sol.lag_s,
            "n_probes": int(n_p),
            "probe_names": ";".join(p.name for p in sol.probes),
            "waveform_json": json.dumps(sol.waveform.summary(), default=str),
            "checks_json": json.dumps(sol.checks, default=str),
            "summary_json": json.dumps(summary, default=str),
        }
    )
    return ds


# --------------------------------------------------------------------------------------
# Fault current distribution results
# --------------------------------------------------------------------------------------
def fault_ladder_summary(sol) -> dict[str, Any]:
    s = sol.summary()
    s["nodes"] = {
        "chainage_m": [float(v) for v in sol.line.node_chainage_m],
        "potential_v": [float(v) for v in np.abs(sol.node_potentials)],
        "earth_current_a": [float(v) for v in np.abs(sol.earth_currents)],
    }
    s["spans"] = {
        "shield_current_a": [float(v) for v in np.abs(sol.shield_currents)],
        "shield_current_angle_deg": [float(v) for v in np.degrees(np.angle(sol.shield_currents))],
        "net_current_a": [float(v) for v in np.abs(sol.net_span_currents())],
    }
    return s


def fault_ladder_dataset(sol, provenance: dict[str, Any]) -> xr.Dataset:
    line = sol.line
    return xr.Dataset(
        data_vars={
            "node_potential_v": ("node", np.abs(sol.node_potentials)),
            "node_potential_angle_deg": ("node", np.degrees(np.angle(sol.node_potentials))),
            "node_earth_current_a": ("node", np.abs(sol.earth_currents)),
            "node_resistance_ohm": ("node", line.node_resistances_ohm),
            "span_shield_current_a": ("span", np.abs(sol.shield_currents)),
            "span_shield_current_angle_deg": ("span", np.degrees(np.angle(sol.shield_currents))),
            "span_net_current_a": ("span", np.abs(sol.net_span_currents())),
            "span_length_m": ("span", line.span_lengths_m),
        },
        coords={"node": line.node_chainage_m, "span": 0.5 * (line.node_chainage_m[:-1] + line.node_chainage_m[1:])},
        attrs={
            "title": "EMI Tool fault current distribution (ladder network)",
            "fault_tower": int(sol.fault_tower),
            "fault_current_a": sol.fault_current,
            "split_factor": sol.split_factor,
            "gpr_fault_v": sol.gpr_fault_v,
            "units_v": "V to remote earth",
            "units_length": "m",
            "provenance_json": json.dumps(provenance, default=str),
        },
    )


# --------------------------------------------------------------------------------------
# Combined fault results
# --------------------------------------------------------------------------------------
def combined_summary(result, criteria_results=None) -> dict[str, Any]:
    """JSON-ready summary of a ``CombinedResult`` (superposition) or a ``CoupledResult``; the
    coupled one carries the superposed profiles beside its own."""
    s = result.summary()
    coupled = result.coupling == "coupled"
    v_pipe = result.profile_v if coupled else result.lef.profile_v
    s["profile"] = {
        "chainage_m": [float(v) for v in result.profile_x_m],
        "v_pipe_mag": [float(v) for v in np.abs(v_pipe)],
        "v_pipe_inductive_mag": [float(v) for v in np.abs(result.lef.profile_v)],
        "earth_potential_mag": [float(v) for v in np.abs(result.earth_potential_v)],
        "coating_stress_v": [float(v) for v in result.coating_stress_v],
        "touch_v": [float(v) for v in result.touch_v],
    }
    if coupled:
        sup = result.superposition
        s["profile"].update(
            {
                "earth_potential_superposed_mag": [float(v) for v in np.abs(sup.earth_potential_v)],
                "coating_stress_superposed_v": [float(v) for v in sup.coating_stress_v],
                "touch_superposed_v": [float(v) for v in sup.touch_v],
            }
        )
    s["criteria"] = [c.as_dict() for c in (criteria_results or [])]
    s["all_criteria_pass"] = all(c.passed for c in (criteria_results or [])) if criteria_results else None
    return s


def _segment_vars(seg, leak: np.ndarray, kinds: np.ndarray | None = None) -> dict[str, Any]:
    out = {
        "segment_ax_m": ("segment", seg.a[:, 0]),
        "segment_ay_m": ("segment", seg.a[:, 1]),
        "segment_az_m": ("segment", seg.a[:, 2]),
        "segment_bx_m": ("segment", seg.b[:, 0]),
        "segment_by_m": ("segment", seg.b[:, 1]),
        "segment_bz_m": ("segment", seg.b[:, 2]),
        "segment_length_m": ("segment", seg.length),
        "leakage_a": ("segment", np.abs(leak)),
        "leakage_angle_deg": ("segment", np.degrees(np.angle(leak))),
        "leakage_density_a_per_m": ("segment", np.abs(leak) / seg.length),
    }
    if kinds is not None:
        out["segment_kind"] = ("segment", np.asarray(kinds, dtype=str))
    return out


def combined_dataset(result, provenance: dict[str, Any], criteria_results=None) -> xr.Dataset:
    """NetCDF of the combined case. Superposition: the inductive pipe profile, the footing's earth
    potential, coating stress and touch, the footing segments. Coupled: ``v_*`` and ``i_*`` are the
    coupled pipe profile with ``v_mag_inductive`` beside, the superposed profiles carry the suffix
    ``_superposed``, the ``segment`` dimension holds every leaking element (``segment_kind``: footing,
    pipe, ribbon:<name>, decoupler:<name>, rod:<name>) and ``pipe_piece`` the pipe leakage."""
    coupled = result.coupling == "coupled"
    base = lef_dataset(result.lef, provenance, [])
    x = np.asarray(result.profile_x_m, float)
    phi = np.asarray(result.earth_potential_v, complex)
    phis = np.asarray(result.surface_potential_v, complex)
    base = base.assign(
        earth_potential_mag=("chainage", np.abs(phi)),
        earth_potential_angle_deg=("chainage", np.degrees(np.angle(phi))),
        surface_potential_mag=("chainage", np.abs(phis)),
        coating_stress_v=("chainage", np.asarray(result.coating_stress_v, float)),
        touch_v=("chainage", np.asarray(result.touch_v, float)),
    )
    attrs = dict(base.attrs)
    if coupled:
        sup = result.superposition
        v = np.asarray(result.profile_v, complex)
        i = np.asarray(result.profile_i, complex)
        base = base.assign(
            v_mag_inductive=("chainage", np.abs(np.asarray(result.lef.profile_v, complex))),
            v_real=("chainage", v.real),
            v_imag=("chainage", v.imag),
            v_mag=("chainage", np.abs(v)),
            v_angle_deg=("chainage", np.degrees(np.angle(v))),
            i_real=("chainage", i.real),
            i_imag=("chainage", i.imag),
            i_mag=("chainage", np.abs(i)),
            earth_potential_superposed_mag=("chainage", np.abs(np.asarray(sup.earth_potential_v, complex))),
            coating_stress_superposed_v=("chainage", np.asarray(sup.coating_stress_v, float)),
            touch_superposed_v=("chainage", np.asarray(sup.touch_v, float)),
        )
        seg = result.segmentation
        base = base.assign_coords(segment=np.arange(seg.n, dtype=np.int32)).assign(**_segment_vars(seg, np.asarray(result.leakage_a, complex), result.element_kind))
        leak = np.asarray(result.pipe_leakage_a, complex)
        base = base.assign_coords(pipe_piece=np.arange(leak.size, dtype=np.int32)).assign(
            pipe_piece_start_m=("pipe_piece", np.asarray(result.pipe_piece_start_m, float)),
            pipe_piece_end_m=("pipe_piece", np.asarray(result.pipe_piece_end_m, float)),
            pipe_leakage_a=("pipe_piece", np.abs(leak)),
            pipe_leakage_angle_deg=("pipe_piece", np.degrees(np.angle(leak))),
            pipe_leakage_density_a_per_m=("pipe_piece", np.abs(leak) / (np.asarray(result.pipe_piece_end_m) - np.asarray(result.pipe_piece_start_m))),
        )
        attrs.update(
            {
                "title": "EMI Tool combined fault case (coupled conductive solve, superposition beside it)",
                "coupled_footing_gpr_v": result.gpr_v,
                "coupled_footing_resistance_ohm": result.footing_resistance_ohm,
                "coating_stress_superposed_max_v": sup.coating_stress_max_v,
                "touch_superposed_max_v": sup.touch_max_v,
                "pipe_segment_m": result.pipe_segment_m,
                "n_unknowns": result.n_unknowns,
                "solve_time_s": result.timing["solve_time_s"],
                "ribbons_json": json.dumps([r.summary() for r in result.ribbons], default=str),
                "decouplers_json": json.dumps(list(result.decouplers), default=str),
            }
        )
    else:
        seg = result.grounding.segmentation
        leak = np.asarray(result.grounding.leakage_a) * abs(result.earth_current_a)
        base = base.assign_coords(segment=np.arange(seg.n, dtype=np.int32)).assign(**_segment_vars(seg, leak))
        attrs["title"] = "EMI Tool combined fault case (inductive + conductive superposition)"
    attrs.update(
        {
            "coupling": result.coupling,
            "earth_current_a": float(abs(result.earth_current_a)),
            "grounding_resistance_ohm": float(result.grounding.resistance_ohm),
            "grounding_gpr_v": result.superposition.gpr_v if coupled else result.gpr_v,
            "coating_stress_max_v": result.coating_stress_max_v,
            "touch_max_v": result.touch_max_v,
            "appurtenances_json": json.dumps([a.summary() for a in result.appurtenances], default=str),
            "criteria_json": json.dumps([c.as_dict() for c in (criteria_results or [])], default=str),
        }
    )
    base.attrs = attrs
    assert x.size == base.sizes["chainage"]
    return base


# --------------------------------------------------------------------------------------
# Inductive LEF results
# --------------------------------------------------------------------------------------
def _polar(c: complex) -> dict[str, float]:
    return {"magnitude": float(abs(c)), "angle_deg": float(np.degrees(np.angle(c)))}


def lef_summary(result, criteria_results=None) -> dict[str, Any]:
    """JSON-ready summary of an ``emitool.engine.lines.lef.LefResult``."""
    s = result.summary()
    s["sections"] = [
        {
            "start_m": r.section.start_m,
            "end_m": r.section.end_m,
            "e_v_per_km": _polar(r.e_v_per_m * 1e3),
            "e_phases_only_v_per_km": _polar(r.e_phases_only_v_per_m * 1e3),
            "shielding_factor": r.shielding_factor,
            "horizontal_offset_m": r.section.horizontal_offset_m,
            "conductor_z_m": r.section.conductor_z_m,
            "z_mutual_ohm_per_km": {nm: _polar(z * 1e3) for nm, z in r.z_mutual_ohm_per_m.items()},
            "currents_a": {nm: _polar(c) for nm, c in r.currents_a.items()},
        }
        for r in result.sections
    ]
    s["profile"] = {
        "chainage_m": [float(v) for v in result.profile_x_m],
        "v_mag": [float(v) for v in np.abs(result.profile_v)],
        "v_angle_deg": [float(v) for v in np.degrees(np.angle(result.profile_v))],
        "i_mag": [float(v) for v in np.abs(result.profile_i)],
        "e_v_per_km": [float(v) for v in np.abs(result.profile_e) * 1e3],
    }
    s["criteria"] = [c.as_dict() for c in (criteria_results or [])]
    s["all_criteria_pass"] = all(c.passed for c in (criteria_results or [])) if criteria_results else None
    return s


def _nc_name(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name)


def _mitigation_vars(result, x: np.ndarray, data_vars: dict, coords: dict, attrs: dict) -> None:
    """Per-element scalars on an ``element`` dimension, the element summaries (without profiles)
    as a JSON attribute, and each coupled ribbon's potential on the pipe chainage (NaN outside)."""
    els = getattr(result, "mitigation", None) or []
    if not els:
        return
    coords["element"] = np.arange(len(els), dtype=np.int32)
    cur = np.array([m.current_to_earth_a for m in els], dtype=complex)
    data_vars["mitigation_current_a"] = ("element", np.abs(cur))
    data_vars["mitigation_current_angle_deg"] = ("element", np.degrees(np.angle(cur)))
    data_vars["mitigation_start_m"] = ("element", np.array([m.start_m if m.start_m is not None else m.chainage_m for m in els], dtype=float))
    data_vars["mitigation_end_m"] = ("element", np.array([m.end_m if m.end_m is not None else m.chainage_m for m in els], dtype=float))
    data_vars["mitigation_resistance_ohm"] = ("element", np.array([m.resistance_ohm if m.resistance_ohm is not None else np.nan for m in els], dtype=float))
    attrs["mitigation_names"] = ";".join(m.name for m in els)
    attrs["mitigation_json"] = json.dumps({m.name: m.summary(profiles=False) for m in els}, default=str)
    for m in els:
        if m.ribbon_v is None:
            continue
        prof = np.full(x.size, np.nan)
        inside = (x >= m.start_m - 1e-9) & (x <= m.end_m + 1e-9)
        prof[inside] = np.interp(x[inside], np.asarray(m.ribbon_x_m, float), np.abs(np.asarray(m.ribbon_v, complex)))
        data_vars[f"ribbon_v_mag_{_nc_name(m.name)}"] = ("chainage", prof)


def lef_dataset(result, provenance: dict[str, Any], criteria_results=None) -> xr.Dataset:
    x = np.asarray(result.profile_x_m, float)
    v = np.asarray(result.profile_v, complex)
    i = np.asarray(result.profile_i, complex)
    e = np.asarray(result.profile_e, complex)
    data_vars: dict[str, Any] = {
        "v_real": ("chainage", v.real),
        "v_imag": ("chainage", v.imag),
        "v_mag": ("chainage", np.abs(v)),
        "v_angle_deg": ("chainage", np.degrees(np.angle(v))),
        "i_real": ("chainage", i.real),
        "i_imag": ("chainage", i.imag),
        "i_mag": ("chainage", np.abs(i)),
        "e_mag_v_per_m": ("chainage", np.abs(e)),
        "e_angle_deg": ("chainage", np.degrees(np.angle(e))),
    }
    for nm, off in result.profile_offsets_m.items():
        data_vars[f"offset_{nm}_m"] = ("chainage", np.asarray(off, float))
    if getattr(result, "profile_xyz_m", None) is not None and len(result.profile_xyz_m) == x.size:
        data_vars["profile_x_m"] = ("chainage", result.profile_xyz_m[:, 0])
        data_vars["profile_y_m"] = ("chainage", result.profile_xyz_m[:, 1])
        data_vars["profile_z_m"] = ("chainage", result.profile_xyz_m[:, 2])
    secs = result.sections
    data_vars.update(
        {
            "section_start_m": ("section", np.array([r.section.start_m for r in secs])),
            "section_end_m": ("section", np.array([r.section.end_m for r in secs])),
            "section_e_mag_v_per_m": ("section", np.array([abs(r.e_v_per_m) for r in secs])),
            "section_shielding_factor": ("section", np.array([r.shielding_factor for r in secs])),
        }
    )
    crit = [c.as_dict() for c in (criteria_results or [])]
    coords: dict[str, Any] = {"chainage": x, "section": np.arange(len(secs), dtype=np.int32)}
    extra_attrs: dict[str, Any] = {}
    _mitigation_vars(result, x, data_vars, coords, extra_attrs)
    return xr.Dataset(
        data_vars=data_vars,
        coords=coords,
        attrs={
            # NB: SciPy's netcdf writer maps global attributes onto its own instance attributes, so
            # names such as "mode", "filename" or "version" must not be used here.
            **extra_attrs,
            "title": "EMI Tool inductive LEF pipeline potential profile",
            "pipe": result.pipe_name,
            "energization_mode": result.mode,
            "frequency_hz": float(result.frequency_hz),
            "rho_ohm_m": float(result.rho_ohm_m),
            "earth_model": result.earth_model,
            "shield_model": result.shield_model,
            "v_max_v": result.v_max,
            "v_max_chainage_m": result.v_max_chainage_m,
            "units_v": "V to remote earth",
            "units_length": "m",
            "pul_json": json.dumps(result.pul.summary(), default=str),
            "criteria_json": json.dumps(crit, default=str),
            "provenance_json": json.dumps(provenance, default=str),
        },
    )
