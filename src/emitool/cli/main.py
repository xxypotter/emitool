"""EMI Tool command-line interface (design Section 2, Layer 2).

Commands: ``validate``, ``schema``, ``run``, ``sweep``, ``report``, ``f05-import``,
``f05-export``, ``f05-skeleton``, ``kmz-list``, ``kmz-to-case``, ``kmz-to-grounding``, ``version``.
Exit codes: 0 success, 1 invalid input or boundary violation, 2 not implemented / missing inputs.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import typer

from emitool import __version__

app = typer.Typer(
    help="EMI Tool: AC interference and grounding suite implemented from published methods (soil inversion, LEF coupling, grounding, F05 interop).",
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode=None,
)

IMPLEMENTED_MODES = ("soil_inversion", "inductive_lef", "lf_grounding", "freq_grounding", "fault_combined", "fault_distribution", "em_fields", "transient")


def _echo_json(obj) -> None:
    typer.echo(json.dumps(obj, indent=2, default=str))


@app.command()
def version() -> None:
    """Print the tool version."""
    typer.echo(__version__)


# --------------------------------------------------------------------------------------
# validate / schema
# --------------------------------------------------------------------------------------
@app.command()
def validate(
    case: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True, help="TOML case file"),
    json_out: bool = typer.Option(False, "--json", help="Machine-readable output"),
) -> None:
    """Dry-run a case file: schema validation plus engine conversion (geometry sidecars etc.)."""
    from emitool.io import loader, schema

    try:
        data = loader.read_toml(case)
    except Exception as exc:  # tomllib errors
        _report_validation(case, [{"loc": "<file>", "msg": str(exc), "type": "toml"}], json_out)
        raise typer.Exit(1) from None
    errors = schema.validation_errors(data)
    if not errors:
        loaded = loader.load_case(case)
        try:
            loader.to_engine(loaded)
        except Exception as exc:
            errors = [{"loc": "<engine>", "msg": str(exc), "type": "conversion"}]
    if errors:
        _report_validation(case, errors, json_out)
        raise typer.Exit(1)
    info = {"ok": True, "case": str(case), "name": loaded.case.meta.name, "mode": loaded.case.analysis.mode, "sha256": loaded.sha256, "tool_version": __version__}
    if json_out:
        _echo_json(info)
    else:
        typer.echo(f"OK  {case}  name={info['name']}  mode={info['mode']}  sha256={info['sha256'][:16]}...")


def _report_validation(case: Path, errors: list[dict], json_out: bool) -> None:
    if json_out:
        _echo_json({"ok": False, "case": str(case), "errors": errors})
        return
    typer.echo(f"INVALID  {case}: {len(errors)} error(s)", err=True)
    for e in errors:
        typer.echo(f"  - {e['loc']}: {e['msg']} [{e['type']}]", err=True)


@app.command()
def schema(out: Path | None = typer.Option(None, "--out", help="Write the JSON Schema to this file")) -> None:
    """Emit the JSON Schema of the case file (for editors and agent tool-calling)."""
    from emitool.io.schema import case_json_schema

    text = json.dumps(case_json_schema(), indent=2)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        typer.echo(f"wrote {out}")
    else:
        typer.echo(text)


# --------------------------------------------------------------------------------------
# Execution shared by run and sweep
# --------------------------------------------------------------------------------------
def _execute(loaded, eng, run_id: str):
    """Run the analysis of ``eng``; return (summary, dataset, provenance). A source model is solved
    first and its currents reach the engine exactly like given currents."""
    from emitool.results import store

    eng, src = _apply_source_model(eng)
    if eng.mode == "soil_inversion":
        out = _execute_soil(loaded, eng, run_id, store)
    elif eng.mode == "inductive_lef":
        out = _execute_lef(loaded, eng, run_id, store)
    elif eng.mode in ("lf_grounding", "freq_grounding"):
        out = _execute_grounding(loaded, eng, run_id, store)
    elif eng.mode == "fault_combined":
        out = _execute_combined(loaded, eng, run_id, store)
    elif eng.mode == "fault_distribution":
        out = _execute_fault_ladder(loaded, eng, run_id, store)
    elif eng.mode == "em_fields":
        out = _execute_fullwave(loaded, eng, run_id, store)
    elif eng.mode == "transient":
        out = _execute_transient(loaded, eng, run_id, store)
    else:
        raise NotImplementedError(f"analysis.mode={eng.mode!r} is not implemented")
    if src is not None:
        summary, ds, prov = out
        summary["source"] = src.summary()
        summary.setdefault("notes", []).append(src.headline())
        prov["settings"]["source_model"] = {k: summary["source"][k] for k in ("model", "fault_solve", "charging", "line_length_m", "line_length_source", "terminal_1", "terminal_2", "fault")}
    return out


def _apply_source_model(eng):
    """Solve ``extras["source"]`` on the case cross-section and return the engine case with the
    equivalent given-current energization (and the terminal currents of the ``[fault_ladder]``
    block) plus the ``SourceSolution``."""
    from dataclasses import replace

    from emitool.engine.lines import source

    model = eng.extras.get("source")
    if model is None:
        return eng, None
    energized = [c for c in eng.conductors if c.kind in ("phase", "shield", "neutral")]
    rho = eng.extras.get("line_rho_ohm_m") or float(eng.soil.rho[0])
    e = eng.energization
    sol = source.solve_for_conductors(model, energized, e.frequency_hz, rho, eng.extras["earth_return"])
    split = e.fault.split_factor if e.fault is not None else None
    new_e = sol.energization(e.mode, e.frequency_hz, e.harmonics_hz, split_factor=split)
    extras = dict(eng.extras)
    spec = extras.get("fault_ladder")
    if spec is not None and model.is_fault:
        extras["fault_ladder"] = replace(spec, i_from_terminal_1_a=sol.i_from_terminal_1_a, i_from_terminal_2_a=sol.i_from_terminal_2_a)
    extras["source_solution"] = sol
    return replace(eng, energization=new_e, extras=extras), sol


def _execute_fault_ladder(loaded, eng, run_id, store):
    """Standalone ladder solve: tower GPRs, shield currents, split factor (no pipe needed)."""
    import numpy as np

    from emitool.engine.lines import fault_ladder as fc
    from emitool.engine.lines import pul

    spec = eng.extras["fault_ladder"]
    by_name = {c.name: c for c in eng.conductors}
    phase = by_name[spec.faulted_phase]
    rho = eng.extras.get("line_rho_ohm_m") or float(eng.soil.rho[0])
    f = eng.energization.frequency_hz

    def lc(c, x):
        return pul.LineConductor(c.name, x, float(c.geometry.points_m[0, 2]), c.radius_m, c.gmr_m, sigma_s_per_m=c.material.sigma_c_s_per_m, mu_r=c.material.mu_r, kind="phase" if c.kind == "phase" else "shield")

    # cross-section: lateral positions from the first vertex of each polyline relative to the phase
    p0 = phase.geometry.points_m[0, :2]
    tan = phase.geometry.points_m[1, :2] - p0
    nrm = np.array([-tan[1], tan[0]]) / max(np.linalg.norm(tan), 1e-300)
    shields = [lc(by_name[nm], float(np.dot(by_name[nm].geometry.points_m[0, :2] - p0, nrm))) for nm in spec.shields]
    line = fc.ladder_from_geometry(lc(phase, 0.0), shields, f, rho, spec.span_lengths_m, spec.tower_resistances_ohm, spec.terminal_resistances_ohm, eng.extras["earth_return"])
    sol = fc.solve_fault(line, spec.fault_tower, spec.i_from_terminal_1_a, spec.i_from_terminal_2_a)
    settings = {"earth_return": eng.extras["earth_return"], "line_rho_ohm_m": rho, "frequency_hz": f, "n_spans": spec.n_spans, "fault_tower": spec.fault_tower}
    prov = store.provenance_record(loaded, run_id=run_id, settings=settings)
    ds = store.fault_ladder_dataset(sol, prov)
    summary = store.fault_ladder_summary(sol)
    summary["kind"] = "fault_distribution"
    return summary, ds, prov


def _execute_soil(loaded, eng, run_id, store):
    from emitool.engine.soil.filters import FilterPair
    from emitool.engine.soil.invert import invert_sounding, occam_invert, select_layer_count

    inv = eng.inversion
    filters = FilterPair.load(inv.filter_j0, inv.filter_j1)
    common = dict(method=inv.method if inv.method != "occam" else "trf", multistart=inv.multistart, seed=inv.seed, data_error=inv.data_error_pct / 100.0, rho_bounds=inv.rho_bounds_ohm_m, thickness_bounds=inv.thickness_bounds_m, filters=filters)
    settings = {**inv.model_dump(), "filters": [filters.j0.name, filters.j1.name]}
    candidates = []
    if inv.method == "occam":
        result = occam_invert(eng.sounding, n_layers=inv.occam_layers, data_error=inv.data_error_pct / 100.0, filters=filters)
    elif inv.n_layers == "auto":
        result, candidates = select_layer_count(eng.sounding, max_layers=inv.max_layers, **common)
    else:
        result = invert_sounding(eng.sounding, n_layers=int(inv.n_layers), **common)
    prov = store.provenance_record(loaded, run_id=run_id, settings=settings)
    ds = store.soil_inversion_dataset(eng.sounding, result, prov)
    summary = store.soil_inversion_summary(result)
    summary["candidates"] = [store.soil_inversion_summary(c) for c in candidates]
    summary["kind"] = "soil_inversion"
    return summary, ds, prov


def _lef_settings(eng, rho, spacing):
    fc = eng.extras.get("fault_ladder")
    return {
        "earth_return": eng.extras["earth_return"],
        "internal_impedance": eng.extras["internal_impedance"],
        "line_rho_ohm_m": rho,
        "shield_model": eng.extras.get("shield_model") or "given",
        "row_sectioning": eng.extras["row_sectioning"],
        "max_gamma_length": eng.extras["max_gamma_length"],
        "observation_spacing_m": spacing,
        "fault_ladder": None if fc is None else {"n_spans": fc.n_spans, "fault_tower": fc.fault_tower, "shields": list(fc.shields), "terminal_resistances_ohm": list(fc.terminal_resistances_ohm)},
    }


def _execute_lef(loaded, eng, run_id, store):
    from emitool.engine.criteria import lef_assessment
    from emitool.engine.lines import lef

    pipe = next(c for c in eng.conductors if c.kind == "pipe")
    energized = [c for c in eng.conductors if c.kind != "pipe"]
    rho = eng.extras.get("line_rho_ohm_m") or float(eng.soil.rho[0])
    spacing = next((o.spacing_m for o in eng.observations if o.along == pipe.name), None)
    settings = _lef_settings(eng, rho, spacing)
    result = lef.run_inductive_lef(
        pipe, energized, rho, eng.energization, list(eng.terminations),
        shield_model=settings["shield_model"], earth_model=settings["earth_return"], internal_model=settings["internal_impedance"],
        max_separation_change_m=settings["row_sectioning"]["max_separation_change_m"], min_segment_m=settings["row_sectioning"]["min_segment_m"],
        observation_spacing_m=spacing, max_gamma_length=settings["max_gamma_length"], fault_ladder_spec=eng.extras.get("fault_ladder"),
        mitigation=eng.extras.get("mitigation", ()),
    )
    settings["mitigation"] = [{"name": m.name, "kind": m.kind, "model": m.model} for m in eng.extras.get("mitigation", ())]
    crit = []
    if eng.criteria is not None:
        c = eng.criteria
        crit = lef_assessment(result.mode, result.v_max, {"steady_state_touch_v": c.steady_state_touch_v, "fault_coating_stress_v": c.fault_coating_stress_v, "fault_structural_v": c.fault_structural_v}, t_s=c.fault_clearing_s, body_mass_kg=c.body_mass_kg, rho=rho, rho_s=c.surface_layer_rho_ohm_m, h_s=c.surface_layer_thickness_m)
    j_ac = None
    if eng.criteria is not None and eng.criteria.ac_corrosion is not None and result.mode == "steady_state":
        import numpy as np

        from emitool.engine.criteria import ac_corrosion_assessment

        ac = eng.criteria.ac_corrosion
        rho_ac = float(ac.rho_ohm_m) if ac.rho_ohm_m is not None else (float(eng.soil.rho[0]) if eng.soil is not None else rho)
        source = "criteria.ac_corrosion.rho_ohm_m" if ac.rho_ohm_m is not None else ("soil model top layer" if eng.soil is not None else "analysis.line_rho_ohm_m")
        j_ac, crit_ac = ac_corrosion_assessment(result.profile_x_m, np.abs(result.profile_v), rho_ac, ac.holiday_area_m2, ac.current_density_limit_a_per_m2, ac.voltage_limit_v, rho_source=source)
        crit = list(crit) + list(crit_ac)
        settings["ac_corrosion"] = {"holiday_area_m2": ac.holiday_area_m2, "rho_ohm_m": rho_ac, "rho_source": source}
    prov = store.provenance_record(loaded, run_id=run_id, settings=settings)
    ds = store.lef_dataset(result, prov, crit)
    summary = store.lef_summary(result, crit)
    summary["kind"] = "inductive_lef"
    if j_ac is not None:
        import numpy as np

        ds["j_ac_a_per_m2"] = ("chainage", j_ac)
        ds["j_ac_a_per_m2"].attrs.update({"long_name": "AC current density at a coating holiday", "units": "A/m2", "formula": "8 V / (pi rho d)"})
        k = int(np.argmax(j_ac))
        summary["ac_corrosion"] = {**settings["ac_corrosion"], "holiday_diameter_mm": 1e3 * float(np.sqrt(4.0 * settings["ac_corrosion"]["holiday_area_m2"] / np.pi)), "current_density_max_a_per_m2": float(j_ac[k]), "chainage_m": float(result.profile_x_m[k]), "profile_a_per_m2": [float(v) for v in j_ac]}
    return summary, ds, prov


def _injection_point(eng, inj):
    """Coordinates of an injection: the start, end or chainage of its conductor (a geometry_grid
    conductor: its first expanded line)."""
    cond = next((c for c in eng.conductors if c.name == inj["conductor"]), None)
    if cond is None:
        cond = next(c for c in eng.conductors if c.name.startswith(inj["conductor"] + ":"))
    if inj["at"] == "start":
        return cond.geometry.points_m[0]
    if inj["at"] == "end":
        return cond.geometry.points_m[-1]
    return cond.geometry.point_at(float(inj["at"]))


def _surface_axes(g: dict):
    import numpy as np

    x = np.arange(g["x_min_m"], g["x_max_m"] + 1e-9, g["spacing_m"])
    y = np.arange(g["y_min_m"], g["y_max_m"] + 1e-9, g["spacing_m"])
    return x, y


def _execute_fullwave(loaded, eng, run_id, store):
    """Full-wave (em_fields) sweep: homogeneous earth with eps_r, one injection, Z(f) at its node,
    surface grids at every sweep frequency (docs/fullwave.md)."""
    from emitool.engine.fullwave import fields as fw_fields
    from emitool.engine.fullwave import kernels as fwk
    from emitool.engine.fullwave import solve as fws
    from emitool.engine.grounding import mom

    electrodes = [mom.Electrode(c.name, c.geometry, c.radius_m, c.material.sigma_c_s_per_m, c.material.mu_r) for c in eng.conductors]
    inj = eng.extras["injections"][0]
    medium = fwk.Medium.earth(float(eng.soil.rho[0]), float(eng.extras["eps_r"]))
    settings = _fullwave_settings(eng, inj, medium)
    sweep = fws.sweep_fullwave(
        electrodes, medium, settings["sweep_hz"], injection_a=float(abs(inj["current"])), injection_point=_injection_point(eng, inj),
        max_segment_m=settings["max_segment_m"], n_gauss=settings["gauss_points"], segments_per_wavelength=settings["segments_per_wavelength"],
        junction_tol_m=settings["junction_tol_m"], connect_crossings=settings["connect_crossings"],
    )
    grids = []
    for g in eng.extras["surface_grids"]:
        x, y = _surface_axes(g)
        grids.append((g["name"], [fw_fields.surface_grid(sol, x, y, stride_m=g["stride_m"]) for sol in sweep.solutions]))
    prov = store.provenance_record(loaded, run_id=run_id, settings=settings)
    ds = store.fullwave_dataset(sweep, prov, grids)
    summary = store.fullwave_summary(sweep, grids)
    summary["kind"] = "em_fields"
    return summary, ds, prov


def _fullwave_settings(eng, inj, medium) -> dict:
    return {
        "rho_ohm_m": medium.rho_ohm_m,
        "eps_r": medium.eps_r,
        "sweep_hz": list(eng.extras["sweep_hz"]),
        "max_segment_m": eng.extras["max_segment_m"],
        "gauss_points": eng.extras["gauss_points"],
        "segments_per_wavelength": eng.extras["segments_per_wavelength"],
        "junction_tol_m": eng.extras["junction_tol_m"],
        "connect_crossings": eng.extras["connect_crossings"],
        "injections": [{"conductor": inj["conductor"], "at": inj["at"], "magnitude_a": abs(inj["current"])}],
        "excitation": "current injected at the node nearest the injection point, return at remote earth; Z = V_node / I",
    }


def _execute_transient(loaded, eng, run_id, store):
    """Transient GPR by the frequency-domain method: the full-wave sweep per ampere, the DC solve,
    the waveform of [transient.source] on the time grid, the probes (docs/transients.md)."""
    from emitool.engine.fullwave import kernels as fwk
    from emitool.engine.grounding import mom
    from emitool.engine.transient import response as tr
    from emitool.engine.transient import waveforms as wf

    electrodes = [mom.Electrode(c.name, c.geometry, c.radius_m, c.material.sigma_c_s_per_m, c.material.mu_r) for c in eng.conductors]
    inj = eng.extras["injections"][0]
    medium = fwk.Medium.earth(float(eng.soil.rho[0]), float(eng.extras["eps_r"]))
    tx = eng.extras["transient"]
    waveform = wf.waveform_from_spec(tx["source"])
    probes = [tr.Probe(p["name"], p["point_m"], p["step_to_m"]) for p in tx["probes"]]
    settings = _fullwave_settings(eng, inj, medium)
    settings["transient"] = {k: tx[k] for k in ("time_step_s", "window_s", "tail_cutoff", "spectrum_cutoff", "store_node_potentials")}
    settings["transient"]["source"] = waveform.summary()
    settings["transient"]["probes"] = tx["probes"]
    sol = tr.solve_transient(
        electrodes, medium, settings["sweep_hz"], waveform, tx["time_step_s"], tx["window_s"], injection_point=_injection_point(eng, inj), probes=probes,
        tail_cutoff=tx["tail_cutoff"], spectrum_cutoff=tx["spectrum_cutoff"], store_node_potentials=tx["store_node_potentials"],
        max_segment_m=settings["max_segment_m"], n_gauss=settings["gauss_points"], segments_per_wavelength=settings["segments_per_wavelength"],
        junction_tol_m=settings["junction_tol_m"], connect_crossings=settings["connect_crossings"],
    )
    settings["transient"]["checks"] = dict(sol.checks)
    prov = store.provenance_record(loaded, run_id=run_id, settings=settings)
    ds = store.transient_dataset(sol, prov)
    summary = store.transient_summary(sol)
    summary["kind"] = "transient"
    return summary, ds, prov


def _execute_grounding(loaded, eng, run_id, store):
    import numpy as np

    from emitool.engine.criteria import grounding_assessment
    from emitool.engine.grounding import fields, mom

    electrodes = [mom.Electrode(c.name, c.geometry, c.radius_m, c.material.sigma_c_s_per_m, c.material.mu_r) for c in eng.conductors]
    injections = eng.extras["injections"]
    settings = {"max_segment_m": eng.extras["max_segment_m"], "gauss_points": eng.extras["gauss_points"], "junction_tol_m": eng.extras["junction_tol_m"], "connect_crossings": eng.extras["connect_crossings"], "injections": [{"conductor": i["conductor"], "at": i["at"], "magnitude_a": abs(i["current"])} for i in injections]}
    junction = {"junction_tol_m": settings["junction_tol_m"], "connect_crossings": settings["connect_crossings"]}

    def _point(inj) -> np.ndarray:
        return _injection_point(eng, inj)

    if eng.mode == "lf_grounding":
        total = float(abs(sum(i["current"] for i in injections)))
        solution = mom.solve_grounding(electrodes, eng.soil, injection_a=total, max_segment_m=settings["max_segment_m"], n_gauss=settings["gauss_points"], **junction)
        settings["note"] = "equipotential (LF) solve: injections summed, their location is immaterial"
    else:
        inj = injections[0]
        f = eng.energization.frequency_hz
        settings["frequency_hz"] = f
        solution = mom.solve_grounding_frequency(electrodes, eng.soil, f, injection_a=float(abs(inj["current"])), injection_point=_point(inj), max_segment_m=settings["max_segment_m"], n_gauss=settings["gauss_points"], **junction)
    grids = []
    for g in eng.extras["surface_grids"]:
        x, y = _surface_axes(g)
        grids.append((g["name"], fields.surface_grid(solution, x, y, stride_m=g["stride_m"])))
    crit = []
    if eng.criteria is not None and eng.criteria.fault_clearing_s is not None and grids:
        crit = grounding_assessment(touch_max_v=max(g.touch_max_v for _, g in grids), step_max_v=max(g.step_max_v for _, g in grids), t_s=eng.criteria.fault_clearing_s, body_mass_kg=eng.criteria.body_mass_kg, rho=float(eng.soil.rho[0]), rho_s=eng.criteria.surface_layer_rho_ohm_m, h_s=eng.criteria.surface_layer_thickness_m)
    prov = store.provenance_record(loaded, run_id=run_id, settings=settings)
    ds = store.grounding_dataset(solution, prov, grids, crit)
    summary = store.grounding_summary(solution, grids, crit)
    summary["kind"] = eng.mode
    return summary, ds, prov


def _execute_combined(loaded, eng, run_id, store):
    """``fault_combined``: the coupled conductive solve (``analysis.coupling = "coupled"``, the
    documented default) or the superposition; criteria on the chosen model's values."""
    from emitool.engine.combined import combined_fault
    from emitool.engine.coupled import coupled_fault
    from emitool.engine.criteria import evaluate, ieee80_touch_limit_v

    coupling = eng.extras.get("coupling", "coupled")
    res = coupled_fault(eng) if coupling == "coupled" else combined_fault(eng)
    rho = eng.extras.get("line_rho_ohm_m") or float(eng.soil.rho[0])
    crit = []
    if eng.criteria is not None:
        c = eng.criteria
        values: dict[str, float] = {}
        lim: dict[str, float] = {}
        notes: dict[str, str] = {}
        tag = f"{coupling} model"
        for key in ("fault_coating_stress_v", "fault_structural_v"):
            if getattr(c, key) is not None:
                values[key] = res.coating_stress_max_v
                lim[key] = float(getattr(c, key))
                notes[key] = f"coating stress = |V_pipe - phi_earth(pipe depth)|, {tag}"
        if c.fault_clearing_s is not None:
            limit = ieee80_touch_limit_v(c.fault_clearing_s, c.body_mass_kg, float(eng.soil.rho[0]), c.surface_layer_rho_ohm_m, c.surface_layer_thickness_m)
            values["fault_touch_v_ieee80"] = res.touch_max_v
            lim["fault_touch_v_ieee80"] = limit
            notes["fault_touch_v_ieee80"] = f"touch = |V_pipe - phi_earth(grade)| along the pipe, {tag}, IEEE 80 limit at t_s={c.fault_clearing_s:g} s, {c.body_mass_kg} kg"
            if res.appurtenances:
                worst = max(res.appurtenances, key=lambda a: a.touch_v)
                values["fault_touch_appurtenance_v_ieee80"] = worst.touch_v
                lim["fault_touch_appurtenance_v_ieee80"] = limit
                notes["fault_touch_appurtenance_v_ieee80"] = f"touch = |V_app - phi_earth(grade at x)| at appurtenance {worst.name!r} ({worst.chainage_m:g} m, ground {worst.ground}), {tag}, same IEEE 80 limit"
        crit = evaluate(values, lim, notes)
    settings = {**_lef_settings(eng, rho, next((o.spacing_m for o in eng.observations if o.along != "surface_grid"), None)), "max_segment_m": eng.extras["max_segment_m"], "gauss_points": eng.extras["gauss_points"], "earth_current_a": float(abs(res.earth_current_a)), "coupling": coupling}
    if coupling == "coupled":
        settings.update({"pipe_segment_m": res.pipe_segment_m, "n_unknowns": res.n_unknowns, "kernel_backend": res.kernel_backend, "solve_time_s": res.timing["solve_time_s"], "total_time_s": res.timing["total_s"]})
    prov = store.provenance_record(loaded, run_id=run_id, settings=settings)
    ds = store.combined_dataset(res, prov, crit)
    summary = store.combined_summary(res, crit)
    summary["kind"] = "fault_combined"
    return summary, ds, prov


def _write_run(summary, ds, prov, run_dir: Path, store) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    store.save_dataset(ds, run_dir / "result.nc")
    store.dump_json(summary, run_dir / "result.json")
    store.dump_json(prov, run_dir / "provenance.json")


# --------------------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------------------
@app.command()
def run(
    case: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True, help="TOML case file"),
    out: Path = typer.Option(Path("runs"), "--out", help="Directory that receives runs/<run_id>/"),
    json_out: bool = typer.Option(False, "--json", help="Print the result summary as JSON"),
    report_flag: bool = typer.Option(False, "--report", help="Also write report.html into the run directory"),
) -> None:
    """Run the analysis selected by [analysis].mode and write results with provenance."""
    from emitool.io import loader
    from emitool.results import store

    loaded = loader.load_case(case)
    try:
        eng = loader.to_engine(loaded)
    except (ValueError, FileNotFoundError) as exc:  # sidecar refusals (geometry files, the transient current samples: missing file, wrong header, non-increasing times)
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(1) from None
    if eng.mode not in IMPLEMENTED_MODES:
        typer.echo(f"analysis.mode={eng.mode!r} is not implemented yet", err=True)
        raise typer.Exit(2)
    run_id = store.new_run_id()
    try:
        summary, ds, prov = _execute(loaded, eng, run_id)
    except ValueError as exc:  # engine refusals (segment-length rule, burial, layered-soil limits)
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(1) from None
    run_dir = out / run_id
    summary["run_id"] = run_id
    _write_run(summary, ds, prov, run_dir, store)
    if report_flag:
        from emitool.results.report import build_report

        build_report(run_dir)
    if json_out:
        _echo_json(summary)
    elif summary["kind"] == "soil_inversion":
        typer.echo(_format_soil_summary(summary, run_dir))
    elif summary["kind"] == "inductive_lef":
        typer.echo(_format_lef_summary(summary, run_dir))
    elif summary["kind"] == "fault_combined":
        typer.echo(_format_combined_summary(summary, run_dir))
    elif summary["kind"] == "fault_distribution":
        typer.echo(_format_fault_ladder_summary(summary, run_dir))
    elif summary["kind"] == "em_fields":
        typer.echo(_format_fullwave_summary(summary, run_dir))
    elif summary["kind"] == "transient":
        typer.echo(_format_transient_summary(summary, run_dir))
    else:
        typer.echo(_format_grounding_summary(summary, run_dir))


def _source_lines(s: dict) -> list[str]:
    """The 'source model: ...' line for summaries that do not print notes (the LEF and combined
    summaries carry it in their notes)."""
    return [s["source"]["headline"]] if s.get("source") else []


def _format_fault_ladder_summary(s: dict, run_dir: Path) -> str:
    return "\n".join(
        [
            f"run {s['run_id']}  ->  {run_dir}",
            f"fault current distribution: {s['n_spans']} spans, fault at tower {s['fault_tower']} (chainage {s['fault_chainage_m']:.0f} m), I_f = {s['fault_current_a']:.4g} A ({s['i_from_terminal_1_a']:.4g} + {s['i_from_terminal_2_a']:.4g})",
            f"footing current {s['footing_current_a']:.4g} A  split factor {s['split_factor']:.3f}  fault-tower GPR {s['gpr_fault_v']:.4g} V  earth share within 10 spans {s['earth_share_within_10_spans']:.3f}",
            f"shield current next to the fault {s['shield_current_at_fault_a'][0]:.4g} / {s['shield_current_at_fault_a'][1]:.4g} A  max {s['shield_current_max_a']:.4g} A  terminal ground currents {s['terminal_currents_a'][0]:.4g} / {s['terminal_currents_a'][1]:.4g} A",
            *_source_lines(s),
        ]
    )


# printed under the criteria table (the HTML report and the PDF cover carry the full statement)
CRITERIA_NOTE = "PASS/FAIL rows compare results with the limits in the case file; results require review by a qualified engineer."


def _criteria_lines(s: dict) -> list[str]:
    lines = []
    if s.get("criteria"):
        lines.append("criterion                   value [V]     limit [V]    margin    result")
        for c in s["criteria"]:
            lines.append(f"{c['name']:<26s} {c['value']:>10.4g}   {c['limit']:>10.4g}   {c['margin_pct']:>+7.1f}%   {'PASS' if c['passed'] else 'FAIL'}")
        lines.append(CRITERIA_NOTE)
    return lines


def _format_soil_summary(s: dict, run_dir: Path) -> str:
    lines = [f"run {s['run_id']}  ->  {run_dir}", f"method={s['method']}  layers={s['n_layers']}  curve_type={s.get('curve_type', '')}"]
    lines.append(f"fit: rms_log={s['rms_log']:.4g}  rel_rms={s['rms_rel_pct']:.3g}%  chi2={s['chi2']:.4g}  bic={s.get('bic') or float('nan'):.4g}")
    lines.append("layer   rho [ohm-m]    95% CI factor   thickness [m]   95% CI factor")
    for i, lay in enumerate(s["layers"], start=1):
        th = "half-space" if lay["thickness_m"] is None else f"{lay['thickness_m']:.4g}"
        thci = "" if lay.get("thickness_ci95_factor") is None else f"x/{lay['thickness_ci95_factor']:.3g}"
        rci = "" if lay.get("rho_ci95_factor") is None else f"x/{lay['rho_ci95_factor']:.3g}"
        lines.append(f"{i:5d}   {lay['rho_ohm_m']:<14.5g} {rci:<15s} {th:<15s} {thci}")
    if s.get("message"):
        lines.append(f"note: {s['message']}")
    return "\n".join(lines)


def _format_lef_summary(s: dict, run_dir: Path) -> str:
    pul = s["pul"]
    lines = [
        f"run {s['run_id']}  ->  {run_dir}",
        f"pipe={s['pipe']}  mode={s['mode']}  f={s['frequency_hz']:g} Hz  rho={s['rho_ohm_m']:g} ohm-m  earth={s['earth_model']}  shields={s['shield_model']}",
        f"length={s['length_m']:.1f} m  sections={s['n_sections']}  pul: Z={pul['z_ohm_per_km']} ohm/km  Y={pul['y_s_per_km']} S/km  leakage length={pul['leakage_length_km']:.3g} km",
        f"|V|max={s['v_max_v']:.4g} V at {s['v_max_chainage_m']:.1f} m   |V|start={s['v_start_v']:.4g} V  |V|end={s['v_end_v']:.4g} V   |I|max={s['i_max_a']:.4g} A   |E|max={s['e_max_v_per_km']:.4g} V/km",
    ]
    cur = "  ".join(f"{nm}={c['magnitude']:.4g}A/_{c['angle_deg']:.1f}" for nm, c in s["currents_a"].items())
    lines.append(f"currents: {cur}   shielding factor (min) = {s['shielding_factor_min']:.3g}")
    if s.get("ac_corrosion"):
        ac = s["ac_corrosion"]
        lines.append(f"AC corrosion: i_ac max {ac['current_density_max_a_per_m2']:.4g} A/m2 at {ac['chainage_m']:.1f} m (holiday {1e4 * ac['holiday_area_m2']:g} cm2, rho {ac['rho_ohm_m']:g} ohm-m from {ac['rho_source']})")
    lines.extend(_mitigation_lines(s))
    lines.extend(_criteria_lines(s))
    for n in s.get("notes", []):
        lines.append(f"note: {n}")
    return "\n".join(lines)


def _mitigation_lines(s: dict) -> list[str]:
    lines = []
    for m in s.get("mitigation", []):
        i = m["current_to_earth_a"]
        if m["kind"] == "decoupler":
            where = f"at {m['chainage_m']:.1f} m  R={m['resistance_ohm']:g} ohm"
        else:
            where = f"{m['model']} {m['start_m']:.1f}-{m['end_m']:.1f} m  g={m['conductance_s_per_m']:.4g} S/m ({m['conductance_source']}, R={m['resistance_ohm']:.4g} ohm)"
        extra = ""
        if m.get("bonds"):
            extra = f"  ribbon |V|max={m['ribbon_v_max_v']:.4g} V  bonds={len(m['bonds']['chainage_m'])} |I|max={m['bond_current_max_a']:.4g} A"
        gross = "" if m["kind"] == "decoupler" else f" (gross {m['current_to_earth_gross_a']:.4g} A)"
        lines.append(f"mitigation {m['name']} ({m['kind']}): {where}  I_earth={i['magnitude']:.4g} A /_{i['angle_deg']:.1f}{gross}{extra}")
    return lines


def _format_grounding_summary(s: dict, run_dir: Path) -> str:
    lines = [f"run {s['run_id']}  ->  {run_dir}"]
    if "resistance_ohm" in s:
        lines.append(f"LF grounding: R = {s['resistance_ohm']:.4g} ohm   GPR = {s['gpr_v']:.4g} V   I = {s['injection_a']:g} A   segments={s['n_segments']}  nodes={s['n_nodes']}  length={s['total_length_m']:.1f} m")
    else:
        z = s["impedance_ohm"]
        lines.append(f"frequency-domain grounding at {s['frequency_hz']:g} Hz: Z = {z['real']:.4g} + j{z['imag']:.4g} ohm (|Z| = {z['magnitude']:.4g}, {z['angle_deg']:.2f} deg)   GPR = {s['gpr_v']:.4g} V   far-node ratio = {s['far_node_potential_ratio']:.3f}")
    soil = s["soil"]
    if soil["kind"] == "layered":
        layers = ", ".join(f"{r:g}" for r in soil["rho_ohm_m"])
        lines.append(f"soil: {soil['n_layers']}-layer digital-filter kernel ({soil['image_orders']}-point filter)  rho=[{layers}] ohm-m  thickness={soil['thickness_m']} m")
    else:
        lines.append(f"soil: {soil['kind']}  rho_top={soil['rho_top']:g}" + (f"  rho_bottom={soil['rho_bottom']:g}  h={soil['interface_depth_m']:g} m  image orders={soil['image_orders']}" if soil["rho_bottom"] else ""))
    for g in s.get("grids", []):
        lines.append(f"grid {g['name']}: touch max {g['touch_max_v']:.4g} V at {tuple(round(v, 1) for v in g['touch_argmax_m'])}   step max {g['step_max_v']:.4g} V at {tuple(round(v, 1) for v in g['step_argmax_m'])}   surface potential max {g['potential_max_v']:.4g} V")
    lines.extend(_criteria_lines(s))
    return "\n".join(lines)


def _fullwave_lines(s: dict) -> list[str]:
    """The sweep headline, earth line, static-reference line and sweep table of a full-wave summary
    (the em_fields run or the ``harmonic`` part of a transient run)."""
    lf, mx, med, rule = s["low_frequency"], s["max_magnitude"], s["medium"], s["segment_rule"]
    z = lf["impedance_ohm"]
    sr_mag = lf["impedance_static_reference_ohm"]["magnitude"]
    sr_text = f"{sr_mag:.4g}" if sr_mag is not None else "n/a, |k| D above the bound"
    lines = [f"full-wave harmonic impedance, {s['n_frequencies']} frequencies {s['frequencies_hz'][0]:g} to {s['frequencies_hz'][-1]:g} Hz: at {lf['frequency_hz']:g} Hz Z = {z['real']:.4g} + j{z['imag']:.4g} ohm (|Z| = {z['magnitude']:.4g}, {z['angle_deg']:.2f} deg, static reference |Z| = {sr_text})   GPR = {lf['gpr_v']:.4g} V   I = {lf['injection_a']:g} A"]
    lines.append(f"|Z| max = {mx['magnitude']:.4g} ohm at {mx['frequency_hz']:g} Hz ({mx['angle_deg']:.1f} deg)   segments={s['n_segments']}  nodes={s['n_nodes']}  length={s['total_length_m']:.1f} m   sweep {s['timing']['sweep_s']:.2f} s")
    lines.append(f"earth: rho={med['rho_ohm_m']:g} ohm-m  eps_r={med['eps_r']:g}  (homogeneous, modified image theory interface)   segment rule: {rule['max_segment_m']:.3g} m <= {rule['allowed_max_segment_m']:.3g} m = wavelength {rule['wavelength_m_at_f_max']:.3g} m / {rule['segments_per_wavelength']} at {rule['f_max_hz']:g} Hz")
    sr = s.get("static_reference", {})
    lines.append(f"static reference |Z| (gauge term removed) reported while |k| D <= {sr.get('kd_max', 0.3):g}, D = {sr.get('largest_dimension_m', float('nan')):.3g} m: up to {sr.get('valid_up_to_hz')} Hz")
    lines.append("f [Hz]".rjust(12) + "|Z| [ohm]".rjust(14) + "angle [deg]".rjust(13) + "R [ohm]".rjust(12) + "X [ohm]".rjust(12) + "static ref".rjust(12) + "GPR [V]".rjust(12))
    for row in s["sweep"]:
        zz = row["impedance_ohm"]
        sm = row["impedance_static_reference_ohm"]["magnitude"]
        lines.append(f"{row['frequency_hz']:12.4g}{zz['magnitude']:14.5g}{zz['angle_deg']:13.2f}{zz['real']:12.5g}{zz['imag']:12.5g}{(f'{sm:.5g}' if sm is not None else 'n/a'):>12}{row['gpr_v']:12.5g}")
    return lines


def _format_transient_summary(s: dict, run_dir: Path) -> str:
    cur, gpr, g, ck, wf = s["current"], s["gpr"], s["grid"], s["checks"], s["waveform"]
    us = 1.0e6
    params = ", ".join(f"{k} = {v:.4g}" if isinstance(v, float) else f"{k} = {v}" for k, v in wf.items() if k != "kind")
    lines = [f"run {s['run_id']}  ->  {run_dir}"]
    lines.append(f"transient GPR by the frequency-domain method on the full-wave sweep; waveform {wf['kind']}: {params}")
    lines.append(f"grid: dt = {g['time_step_s']:.3g} s, window {g['window_s']:.3g} s -> N_fft = {g['n_fft']}, L = {g['length_s']:.4g} s, df = {g['df_hz']:.4g} Hz, f_nyq = {g['f_nyquist_hz']:.4g} Hz;  checks: tail {ck['tail_ratio']:.2e} (<= {ck['tail_cutoff']:g}), Nyquist {ck['nyquist_ratio']:.2e} (<= {ck['spectrum_cutoff']:g}), f_1 / df = {ck['sweep_min_over_df']:.3g}, f_need = {ck['f_need_hz']:.4g} Hz / f_M = {ck['f_need_over_sweep_max']:.3g} (|Z I| product {ck.get('f_need_product_over_sweep_max', float('nan')):.3g}), phase step max {ck['phase_step_max_deg']:.1f} deg (probes {ck.get('phase_step_max_deg_probes', 0.0):.1f}, nodes {ck.get('phase_step_max_deg_nodes', 0.0):.1f}; propagation turn Re k R per interval {ck.get('propagation_turn_max_deg_probes', 0.0):.0f} deg at the farthest probe, {ck.get('propagation_turn_max_deg_nodes', 0.0):.0f} deg at the farthest node), DC mismatch {ck['dc_mismatch']:.2e}")
    lines.append(f"R_LF = {s['r_lf_ohm']:.4g} ohm   impulse impedance Z_imp = v_max / i_max = {s['impulse_impedance_ohm']:.4g} ohm   impulse coefficient A = Z_imp / R_LF = {s['impulse_coefficient']:.4g}   |Z| max of the sweep = {s['harmonic_max_magnitude_ohm']:.4g} ohm at {s['harmonic_max_frequency_hz']:g} Hz")
    lines.append(f"GPR crest {gpr['crest_v']:.5g} V at {gpr['crest_time_s'] * us:.4g} us   current crest {cur['crest_a']:.5g} A at {cur['crest_time_s'] * us:.4g} us (10 to 90 % front {cur['front_10_90_s'] * us:.3g} us, half value {cur['half_value_time_s'] * us:.4g} us)   lag {gpr['lag_s'] * us:.3g} us   node crests {s['node_crest_min_v']:.5g} to {s['node_crest_max_v']:.5g} V   timing: sweep {s['timing']['sweep_s']:.2f} s, DC {s['timing']['dc_s']:.2f} s, response {s['timing']['response_s']:.2f} s")
    if s.get("probes"):
        lines.append("probes: touch = v_feed - phi_p and step = phi_p - phi_q are the engineering quantities (the uniform Lorenz-gauge term cancels in them); phi_p is the Lorenz-gauge potential relative to remote earth, carries that term like the GPR, and its crest and time are convention-bound (for completeness only)")
        lines.append("probe".ljust(16) + "distance [m]".rjust(13) + "touch crest [V]".rjust(17) + "at [us]".rjust(10) + "step crest [V]".rjust(16) + "at [us]".rjust(10) + "phi crest [V]".rjust(15) + "at [us]".rjust(10))
        for p in s["probes"]:
            step = f"{p['step_crest_v']:16.5g}{p['step_crest_time_s'] * us:10.4g}" if p["step_crest_v"] is not None else "no partner".rjust(26)
            lines.append(f"{p['name']:<16s}{p['distance_to_feed_m']:13.3g}{p['touch_crest_v']:17.5g}{p['touch_crest_time_s'] * us:10.4g}{step}{p['potential_crest_v']:15.5g}{p['potential_crest_time_s'] * us:10.4g}")
    for w in s.get("warnings", []):
        lines.append(f"warning: {w}")
    lines.extend(_fullwave_lines(s["harmonic"]))
    return "\n".join(lines)


def _format_fullwave_summary(s: dict, run_dir: Path) -> str:
    lines = [f"run {s['run_id']}  ->  {run_dir}", *_fullwave_lines(s)]
    for g in s.get("grids", []):
        if g["frequency_hz"] in (s["frequencies_hz"][0], s["frequencies_hz"][-1]):
            lines.append(f"grid {g['name']} at {g['frequency_hz']:g} Hz: touch max {g['touch_max_v']:.4g} V at {tuple(round(v, 1) for v in g['touch_argmax_m'])}   step max {g['step_max_v']:.4g} V   surface potential max {g['potential_max_v']:.4g} V")
    return "\n".join(lines)


def _format_combined_summary(s: dict, run_dir: Path) -> str:
    ind, g = s["inductive"], s["grounding"]
    coupling = s.get("coupling", "superposition")
    lines = [
        f"run {s['run_id']}  ->  {run_dir}",
        f"combined fault ({coupling}): inductive |V|max={ind['v_max_v']:.4g} V  |E|max={ind['e_max_v_per_km']:.4g} V/km  ({ind['n_sections']} sections)",
        f"conductive: earth current {s['earth_current_a']:.4g} A into {g['n_segments']} electrode segments, R={g['resistance_ohm']:.4g} ohm, GPR={g['gpr_v']:.4g} V (footing alone), earth potential at pipe max {s['earth_potential_max_v']:.4g} V near chainage {s['nearest_chainage_m']:.1f} m",
    ]
    if coupling == "coupled":
        sup = s["superposition"]
        lines.append(f"coupled: coating stress max {s['coating_stress_max_v']:.4g} V at {s['coating_stress_max_chainage_m']:.1f} m   touch max {s['touch_max_v']:.4g} V   footing GPR {s['gpr_v']:.4g} V ({s['footing_resistance_ohm']:.4g} ohm with the pipe system)")
        lines.append(f"superposed: coating stress max {sup['coating_stress_max_v']:.4g} V at {sup['coating_stress_max_chainage_m']:.1f} m   touch max {sup['touch_max_v']:.4g} V")
        pl = s["pipe_leakage"]
        lines.append(f"pipe leakage: {len(pl['leakage_a'])} pieces of at most {s['pipe_segment_m']:g} m, net {pl['total_a']['magnitude']:.4g} A, gross {pl['gross_a']:.4g} A, density max {pl['density_max_a_per_m']:.4g} A/m; {s['n_unknowns']} unknowns, solve {s['timing']['solve_time_s']:.3f} s (total {s['timing']['total_s']:.2f} s, kernels {s['kernel_backend']})")
        for r in s.get("ribbons", []):
            cur = r["current_to_earth_a"]
            lines.append(f"ribbon {r['name']} conductive: net {cur['magnitude']:.4g} A at {cur['angle_deg']:.1f} deg, gross {r['current_gross_a']:.4g} A over {r['n_segments']} segments [{r['start_m']:.0f}, {r['end_m']:.0f}] m")
    else:
        lines.append(f"coating stress max {s['coating_stress_max_v']:.4g} V at {s['coating_stress_max_chainage_m']:.1f} m   touch max {s['touch_max_v']:.4g} V")
    for a in s.get("appurtenances", []):
        lines.append(f"appurtenance {a['name']} at {a['chainage_m']:.0f} m ({a['ground']}): touch {a['touch_v']:.4g} V (superposed {a['touch_superposed_v']:.4g} V), V_app {a['v_app_v']:.4g} V, I_app {a['i_app_a']:.4g} A, phi(grade) {a['phi_grade_v']:.4g} V")
    lines.extend(_criteria_lines(s))
    for n in s.get("notes", []):
        lines.append(f"note: {n}")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# sweep
# --------------------------------------------------------------------------------------
def _set_dotted(data: dict[str, Any], path: str, value: Any) -> None:
    """Set ``value`` at a dotted path; list items are addressed by index or by their ``name``."""
    parts = path.split(".")
    node: Any = data
    for key in parts[:-1]:
        node = _step(node, key)
    last = parts[-1]
    if isinstance(node, list):
        node[int(last)] = value
    else:
        if last not in node:
            raise KeyError(f"{path}: {last!r} is not an existing key (sweeps only change existing values)")
        node[last] = value


def _step(node: Any, key: str) -> Any:
    if isinstance(node, list):
        if key.isdigit():
            return node[int(key)]
        for item in node:
            if isinstance(item, dict) and item.get("name") == key:
                return item
        raise KeyError(f"no list item named {key!r}")
    return node[key]


def _metric(summary: dict) -> dict[str, float]:
    kind = summary["kind"]
    if kind == "inductive_lef":
        out = {"v_max_v": summary["v_max_v"], "v_max_chainage_m": summary["v_max_chainage_m"], "e_max_v_per_km": summary["e_max_v_per_km"]}
        if summary.get("ac_corrosion"):
            out["j_ac_max_a_per_m2"] = summary["ac_corrosion"]["current_density_max_a_per_m2"]
        return out
    if kind in ("lf_grounding", "freq_grounding"):
        out = {"gpr_v": summary["gpr_v"]}
        if "resistance_ohm" in summary:
            out["resistance_ohm"] = summary["resistance_ohm"]
        else:
            out["impedance_magnitude_ohm"] = summary["impedance_ohm"]["magnitude"]
        if summary.get("grids"):
            out["touch_max_v"] = max(g["touch_max_v"] for g in summary["grids"])
            out["step_max_v"] = max(g["step_max_v"] for g in summary["grids"])
        return out
    if kind == "fault_combined":
        out = {"coating_stress_max_v": summary["coating_stress_max_v"], "touch_max_v": summary["touch_max_v"], "electrode_gpr_v": summary["grounding"]["gpr_v"], "inductive_v_max_v": summary["inductive"]["v_max_v"]}
        if summary.get("coupling") == "coupled":
            out["coating_stress_superposed_max_v"] = summary["superposition"]["coating_stress_max_v"]
        if summary.get("touch_appurtenance_max_v") is not None:
            out["touch_appurtenance_max_v"] = summary["touch_appurtenance_max_v"]
        return out
    if kind == "fault_distribution":
        return {"split_factor": summary["split_factor"], "gpr_fault_v": summary["gpr_fault_v"], "footing_current_a": summary["footing_current_a"], "shield_current_max_a": summary["shield_current_max_a"]}
    if kind == "em_fields":
        lf, mx = summary["low_frequency"], summary["max_magnitude"]
        out = {"z_lf_magnitude_ohm": lf["impedance_ohm"]["magnitude"], "z_lf_angle_deg": lf["impedance_ohm"]["angle_deg"], "z_max_magnitude_ohm": mx["magnitude"], "z_max_frequency_hz": mx["frequency_hz"], "gpr_lf_v": lf["gpr_v"]}
        if summary.get("grids"):
            out["touch_max_v"] = max(g["touch_max_v"] for g in summary["grids"])
        return out
    if kind == "transient":
        out = {"impulse_impedance_ohm": summary["impulse_impedance_ohm"], "impulse_coefficient": summary["impulse_coefficient"], "gpr_crest_v": summary["gpr"]["crest_v"], "r_lf_ohm": summary["r_lf_ohm"]}
        if summary.get("touch_crest_max_v") is not None:
            out["touch_crest_max_v"] = summary["touch_crest_max_v"]
        return out
    layers = summary["layers"]
    out = {f"rho{i + 1}_ohm_m": lay["rho_ohm_m"] for i, lay in enumerate(layers)}
    out.update({f"h{i + 1}_m": lay["thickness_m"] for i, lay in enumerate(layers) if lay["thickness_m"] is not None})
    out["rms_rel_pct"] = summary["rms_rel_pct"]
    return out


@app.command()
def sweep(
    case: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    parameter: str = typer.Argument(..., help="Dotted case path, e.g. conductors.pipe.coating.resistance_ohm_m2 or energization.fault.split_factor"),
    values: str = typer.Argument(..., help="Comma-separated numeric values"),
    out: Path | None = typer.Option(None, "--out", help="Write a run per value under this directory"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Re-run the case for each value of one parameter and tabulate the headline results."""
    from emitool.io import loader, schema
    from emitool.results import store

    base = loader.read_toml(case)
    vals = [float(v) for v in values.split(",") if v.strip()]
    rows = []
    for v in vals:
        data = copy.deepcopy(base)
        try:
            _set_dotted(data, parameter, v)
        except KeyError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(1) from None
        errors = schema.validation_errors(data)
        if errors:
            _report_validation(case, errors, json_out)
            raise typer.Exit(1)
        cf = schema.validate_case_dict(data)
        loaded = loader.LoadedCase(case=cf, path=case.resolve(), sha256=schema.case_sha256(cf))
        eng = loader.to_engine(loaded)
        if eng.mode not in IMPLEMENTED_MODES:
            typer.echo(f"analysis.mode={eng.mode!r} is not implemented yet", err=True)
            raise typer.Exit(2)
        run_id = store.new_run_id()
        try:
            summary, ds, prov = _execute(loaded, eng, run_id)
        except ValueError as exc:
            typer.echo(f"refused at {parameter} = {v:g}: {exc}", err=True)
            raise typer.Exit(1) from None
        summary["run_id"] = run_id
        prov["sweep"] = {"parameter": parameter, "value": v}
        if out is not None:
            _write_run(summary, ds, prov, out / run_id, store)
        rows.append({"value": v, "run_id": run_id, **_metric(summary)})
    if json_out:
        _echo_json({"parameter": parameter, "rows": rows})
        return
    keys = [k for k in rows[0] if k not in ("value", "run_id")]
    typer.echo(f"sweep {parameter}")
    typer.echo("value".ljust(14) + "".join(k.ljust(22) for k in keys))
    for r in rows:
        typer.echo(f"{r['value']:<14.6g}" + "".join(f"{r[k]:<22.6g}" if isinstance(r[k], (int, float)) else str(r[k]).ljust(22) for k in keys))


# --------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------
@app.command()
def report(
    run_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="A runs/<run_id> directory"),
    pdf: bool = typer.Option(False, "--pdf", help="Also write report.pdf"),
    vtk: bool = typer.Option(False, "--vtk", help="Also export VTK files for ParaView / PyVista"),
) -> None:
    """Build a self-contained HTML report (optionally PDF and VTK) from a run directory."""
    from emitool.results.report import build_report

    html = build_report(run_dir)
    typer.echo(f"wrote {html}")
    if pdf:
        typer.echo(f"wrote {build_report(run_dir, pdf=True)}")
    if vtk:
        from emitool.results.view3d import export_vtk

        for p in export_vtk(run_dir):
            typer.echo(f"wrote {p}")


# --------------------------------------------------------------------------------------
# F05 interoperability
# --------------------------------------------------------------------------------------
def _dump_toml(data: dict[str, Any]) -> str:
    from emitool.io.tomlw import dump_toml

    return dump_toml(data)


@app.command("f05-import")
def f05_import(
    deck: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True, help="ASCII .F05 input deck"),
    specs: Path = typer.Option(Path("specs"), "--specs", help="Directory with the user-transcribed F05 grammar"),
    out: Path | None = typer.Option(None, "--out", help="Write a soil-inversion case file (needs a grammar)"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Parse an F05 deck: structure summary always; with a grammar, map it to a case file."""
    from emitool.io.f05 import grammar as gr
    from emitool.io.f05 import mapping, reader

    try:
        d = reader.parse_f05(deck)
    except reader.InteropBoundaryError as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(1) from None
    info: dict[str, Any] = {"structure": reader.structure_summary(d)}
    grammars = {}
    try:
        grammars = gr.load_grammar(specs)
    except FileNotFoundError as exc:
        info["grammar"] = str(exc)
    case_dict = None
    if grammars:
        try:
            g = gr.grammar_for_deck(d, grammars)
            case_dict = mapping.deck_to_case_dict(d, g, name=deck.stem)
            info["grammar"] = str(g.source)
            info["case"] = case_dict
        except gr.GrammarError as exc:
            info["grammar_error"] = str(exc)
    if out is not None:
        if case_dict is None:
            typer.echo(
                "no grammar matched the deck; cannot write a case file (see specs/README.md, "
                "also at https://github.com/xxypotter/emitool/blob/main/specs/README.md)",
                err=True,
            )
            raise typer.Exit(2)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(_dump_toml(case_dict), encoding="utf-8")
        info["written"] = str(out)
    if json_out:
        _echo_json(info)
        return
    st = info["structure"]
    typer.echo(f"{deck}: {st['lines']} lines, modules {st['modules']}, {st['commands']} commands, {st['comments']} comments")
    for p in st["paths"]:
        typer.echo(f"  {' / '.join(p['path'])}  x{p['count']}")
    if case_dict is not None:
        snd = case_dict["sounding"]
        typer.echo(f"grammar {info['grammar']}: {snd['array']} sounding with {len(snd['spacing_m'])} readings" + (f"; {len(case_dict['soil']['rho_ohm_m'])}-layer soil" if "soil" in case_dict else ""))
    elif "grammar_error" in info:
        typer.echo(f"grammar: {info['grammar_error']}", err=True)
    else:
        typer.echo(f"grammar: {info.get('grammar', 'none')}")
    if "written" in info:
        typer.echo(f"wrote {info['written']}")


@app.command("f05-export")
def f05_export(
    case: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True, help="TOML case with a [sounding] block (and optional [soil])"),
    template: Path = typer.Option(..., "--template", exists=True, dir_okay=False, help="One of your F05 decks to edit in place"),
    out: Path = typer.Option(..., "--out", help="Output .F05 path"),
    specs: Path = typer.Option(Path("specs"), "--specs"),
) -> None:
    """Write the case's sounding (and layers) into a template deck through the grammar."""
    from emitool.io import loader
    from emitool.io.f05 import grammar as gr
    from emitool.io.f05 import reader, writer

    loaded = loader.load_case(case)
    eng = loader.to_engine(loaded)
    if eng.sounding is None:
        typer.echo("the case has no [sounding] block to export", err=True)
        raise typer.Exit(1)
    try:
        d = reader.parse_f05(template)
        g = gr.grammar_for_deck(d, gr.load_grammar(specs))
        new = writer.emit_sounding(d, g, eng.sounding)
        if eng.soil is not None:
            new = writer.emit_soil(new, g, eng.soil)
        out.parent.mkdir(parents=True, exist_ok=True)
        p = writer.write_f05(new, out)
    except (reader.InteropBoundaryError, gr.GrammarError, FileNotFoundError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1 if isinstance(exc, reader.InteropBoundaryError) else 2) from None
    typer.echo(f"wrote {p} ({new.n_lines} lines)")


@app.command("f05-skeleton")
def f05_skeleton(
    deck: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    out: Path | None = typer.Option(None, "--out", help="Default: specs/<module>.skeleton.toml"),
) -> None:
    """Write a grammar skeleton (keyword paths, field counts) from one of your decks."""
    from emitool.io.f05 import grammar as gr
    from emitool.io.f05 import reader

    try:
        d = reader.parse_f05(deck)
    except reader.InteropBoundaryError as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(1) from None
    skel = gr.skeleton_from_deck(d)
    target = out or Path("specs") / f"{skel['module']['keyword'].lower()}.skeleton.toml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(gr.skeleton_toml(skel), encoding="utf-8")
    typer.echo(f"wrote {target} ({len(skel['records'])} keyword paths)")


# --------------------------------------------------------------------------------------
# KMZ / KML route import and ROW case generation (Phase 7)
# --------------------------------------------------------------------------------------
def _read_kmz_or_exit(path: Path):
    import xml.etree.ElementTree as ET
    import zipfile

    from emitool.io import kmz

    try:
        return kmz.read_kmz(path)
    except (ValueError, OSError, zipfile.BadZipFile, ET.ParseError) as exc:
        typer.echo(f"cannot read {path}: {exc}", err=True)
        raise typer.Exit(1) from None


@app.command("kmz-list")
def kmz_list(
    path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True, help=".kmz or .kml file"),
    projection: str = typer.Option("auto", "--projection", help="auto | utm | equirectangular (for the lengths)"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """List the placemarks of a KMZ/KML file: kind, vertex count, projected length, folder path."""
    from emitool.io import kmz

    pms = _read_kmz_or_exit(path)
    proj, rows = kmz.inventory(pms, projection)
    if json_out:
        _echo_json({"file": str(path), "crs": None if proj is None else proj.crs, "placemarks": rows})
        return
    typer.echo(f"{path}: {len(rows)} placemarks" + ("" if proj is None else f"  (lengths in {proj.crs})"))
    typer.echo(f"{'kind':<8s} {'points':>6s} {'length [m]':>11s}  path")
    for r in rows:
        typer.echo(f"{r['kind']:<8s} {r['n_points']:>6d} {r['length_m']:>11.1f}  {r['path']}")


@app.command("kmz-to-case")
def kmz_to_case(
    path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True, help=".kmz or .kml with the pipeline route, the powerline centrelines and (optionally) structure points and an Origin pin"),
    template: Path = typer.Option(..., "--template", exists=True, dir_okay=False, help="Project case file: its soil, energization, terminations, criteria, [fault_ladder] and pipe conductor data are kept"),
    pipe: str = typer.Option(..., "--pipe", help="Placemark name (or unique substring) of the pipeline route"),
    line: list[str] = typer.Option(..., "--line", help="Placemark name (or unique substring) of a powerline centreline; repeat for several circuits"),
    cross_section: list[Path] = typer.Option(..., "--cross-section", exists=True, dir_okay=False, help="TOML with [[conductors]] entries carrying lateral_m (left of travel positive) and height_m; one per --line, in the same order"),
    out: Path = typer.Option(..., "--out", help="Output case file; x,y,z CSV sidecars are written next to it"),
    towers: str | None = typer.Option(None, "--towers", help="'vertices' (every centreline vertex is a structure) or a regex for structure point placemarks; sets the [fault_ladder] spans and ladder origin"),
    fault_tower: int | None = typer.Option(None, "--fault-tower", help="Intermediate tower index (1-based) of the fault; overrides the template"),
    depth_m: float | None = typer.Option(None, "--depth-m", help="Pipe depth [m] (default: taken from the template pipe geometry)"),
    projection: str = typer.Option("auto", "--projection", help="auto | utm | equirectangular"),
    origin: str = typer.Option("auto", "--origin", help="Point placemark used as local (0, 0); 'auto' takes a placemark named Origin when present, 'none' keeps raw projected coordinates"),
    name: str | None = typer.Option(None, "--name", help="meta.name of the generated case"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Build a right-of-way case from KMZ routes, conductor cross-sections and a project template."""
    from emitool.io import kmz, loader, schema

    if len(cross_section) != len(line):
        typer.echo(f"give one --cross-section per --line ({len(line)} lines, {len(cross_section)} cross-sections)", err=True)
        raise typer.Exit(1)
    pms = _read_kmz_or_exit(path)
    tpl = loader.read_toml(template)
    circuits = [(ln, loader.read_toml(xs)) for ln, xs in zip(line, cross_section, strict=True)]
    try:
        built = kmz.build_row_case(tpl, pms, pipe, circuits, out, towers=towers, pipe_depth_m=depth_m, projection=projection, case_name=name, origin=origin, fault_tower=fault_tower)
    except (KeyError, ValueError) as exc:
        typer.echo(str(exc).strip("'"), err=True)
        raise typer.Exit(1) from None
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(kmz.dump_toml(built["case"]), encoding="utf-8")
    errors = schema.validation_errors(built["case"])
    if not errors:
        try:
            loader.to_engine(loader.load_case(out))
        except Exception as exc:
            errors = [{"loc": "<engine>", "msg": str(exc), "type": "conversion"}]
    info = {**built["info"], "written": str(out), "validated": not errors, "errors": errors}
    if json_out:
        _echo_json(info)
    else:
        typer.echo(f"wrote {out}  ({info['projection']}; frame {info['frame']})")
        typer.echo(f"pipe {info['pipe_length_m']:.1f} m at {info['pipe']['depth_m']:g} m depth; conductors {', '.join(info['conductors'])}")
        for c in info["circuits"]:
            typer.echo(f"circuit {c['placemark']}: {c['n_vertices']} vertices, {c['length_m']:.1f} m, conductors {', '.join(c['conductors'])}")
        if "towers" in info:
            t = info["towers"]
            typer.echo(f"structures: {t['count']} from {t['source']}; spans {min(t['span_lengths_m']):.1f} to {max(t['span_lengths_m']):.1f} m along {t['along']}, first at chainage {t['chainage_m'][0]:.1f} m")
        typer.echo("sidecars: " + ", ".join(info["sidecars"]))
        if errors:
            for e in errors:
                typer.echo(f"  - {e['loc']}: {e['msg']} [{e['type']}]", err=True)
        else:
            typer.echo("validated: OK")
    if errors:
        raise typer.Exit(1)


@app.command("kmz-to-grounding")
def kmz_to_grounding(
    path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True, help=".kmz or .kml with the site polygon(s), grid bar lines, rod points and (optionally) an Origin pin"),
    template: Path = typer.Option(..., "--template", exists=True, dir_okay=False, help="Grounding case file: its soil, energization injection, analysis settings, criteria, surface grid and ground_electrode data (depth, radius, rod length, material) are kept"),
    out: Path = typer.Option(..., "--out", help="Output case file; x,y,z CSV sidecars are written next to it (one per element)"),
    ring: list[str] = typer.Option([], "--ring", help="Polygon placemark that becomes a closed buried ring; repeat for several"),
    bars: str | None = typer.Option(None, "--bars", help="Selector for line placemarks that become buried bars (every match)"),
    rods: str | None = typer.Option(None, "--rods", help="Selector for point placemarks that become vertical rods (every match)"),
    mesh: str | None = typer.Option(None, "--mesh", help="Polygon placemark filled with an axis-aligned mesh (bars clipped to the polygon plus its perimeter)"),
    spacing_x: float | None = typer.Option(None, "--spacing-x", help="Mesh spacing between the lines of constant x [m]"),
    spacing_y: float | None = typer.Option(None, "--spacing-y", help="Mesh spacing between the lines of constant y [m]"),
    match: bool = typer.Option(False, "--match", help="Treat the selectors as regular expressions (default: exact name, else case-insensitive substring of the name or folder path)"),
    depth_m: float | None = typer.Option(None, "--depth-m", help="Burial depth of bars, rings, mesh and rod tops [m] (default: the template's ground_electrode)"),
    radius_m: float | None = typer.Option(None, "--radius-m", help="Radius of bars, rings and mesh conductors [m] (default: the template's horizontal ground_electrode)"),
    gmr_m: float | None = typer.Option(None, "--gmr-m", help="gmr of the horizontal conductors [m] (schema field only; default: the template's, or the radius when --radius-m is given)"),
    rod_length_m: float | None = typer.Option(None, "--rod-length-m", help="Rod length below the burial depth [m] (default: the template's vertical ground_electrode)"),
    rod_radius_m: float | None = typer.Option(None, "--rod-radius-m", help="Rod radius [m] (default: the template's vertical ground_electrode)"),
    inject: str | None = typer.Option(None, "--inject", help="Element (or placemark) name that receives the template's injection current"),
    margin_m: float | None = typer.Option(None, "--margin-m", help="Generate the surface grid from the mesh polygon's (else the first ring's) bounds plus this margin [m], with the template's spacing and stride"),
    junction_tol_m: float | None = typer.Option(None, "--junction-tol-m", help="Node detection tolerance [m]; overrides analysis.junction_tolerance_m of the template"),
    inline: bool = typer.Option(False, "--inline", help="Write two-vertex elements (rods, mesh bars) as inline geometry instead of sidecars"),
    projection: str = typer.Option("auto", "--projection", help="auto | utm | equirectangular"),
    origin: str = typer.Option("auto", "--origin", help="Point placemark used as local (0, 0); 'auto' takes a placemark named Origin when present, 'none' keeps raw projected coordinates"),
    name: str | None = typer.Option(None, "--name", help="meta.name of the generated case"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Build a grounding case (rings, bars, rods, a generated mesh) from KMZ placemarks and a template."""
    from emitool.io import kmz, loader, schema

    pms = _read_kmz_or_exit(path)
    tpl = loader.read_toml(template)
    try:
        built = kmz.build_grounding_case(
            tpl, pms, out, rings=ring, bars=bars, rods=rods, mesh=mesh, spacing_x_m=spacing_x, spacing_y_m=spacing_y, regex=match,
            depth_m=depth_m, radius_m=radius_m, gmr_m=gmr_m, rod_length_m=rod_length_m, rod_radius_m=rod_radius_m, inject=inject,
            margin_m=margin_m, junction_tol_m=junction_tol_m, inline=inline, projection=projection, origin=origin, case_name=name,
        )
    except (KeyError, ValueError, re.error) as exc:
        typer.echo(str(exc).strip("'"), err=True)
        raise typer.Exit(1) from None
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(kmz.dump_toml(built["case"]), encoding="utf-8")
    errors = schema.validation_errors(built["case"])
    if not errors:
        try:
            loader.to_engine(loader.load_case(out))
        except Exception as exc:
            errors = [{"loc": "<engine>", "msg": str(exc), "type": "conversion"}]
    info = {**built["info"], "written": str(out), "validated": not errors, "errors": errors}
    if json_out:
        _echo_json(info)
    else:
        _echo_grounding_info(info, out)
    if errors:
        raise typer.Exit(1)


def _echo_grounding_info(info: dict[str, Any], out: Path) -> None:
    e = info["electrode"]
    typer.echo(f"wrote {out}  ({info['projection']}; frame {info['frame']})")
    line = f"electrode: depth {e['depth_m']:g} m"
    if e["radius_m"] is not None:
        line += f", bar radius {e['radius_m']:g} m"
    if e["rod_length_m"] is not None:
        line += f", rods {e['rod_length_m']:g} m long, radius {e['rod_radius_m']:g} m"
    typer.echo(line)
    inv = info["inventory"]
    typer.echo("elements: " + "; ".join(f"{inv[k]['count']} {k} {inv[k]['length_m']:.1f} m" for k in ("rings", "bars", "rods", "mesh") if inv[k]["count"]) + f"; total {inv['total_length_m']:.1f} m")
    if info["mesh"] is not None:
        m = info["mesh"]
        typer.echo(f"mesh: {m['polygon']} ({m['area_m2']:.0f} m2), {m['n_lines_x']} x {m['n_lines_y']} lines at {m['spacing_x_m']:g} x {m['spacing_y_m']:g} m, {m['n_bars']} bars {m['bars_length_m']:.1f} m plus perimeter {m['perimeter_length_m']:.1f} m")
    inj = info["injection"]
    typer.echo(f"injection: {inj['magnitude_a']} A at {inj['at']} of {inj['conductor']} ({inj['source']})")
    obs = info["observation"]
    if obs["source"] == "template":
        typer.echo("surface grid: template observation kept")
    else:
        typer.echo(f"surface grid: {obs['polygon']} bounds plus {obs['margin_m']:g} m: x {obs['x_min_m']:.1f} to {obs['x_max_m']:.1f}, y {obs['y_min_m']:.1f} to {obs['y_max_m']:.1f} m")
    typer.echo(f"junction tolerance: {info['junction_tolerance_m']:g} m; sidecars: {len(info['sidecars'])}")
    for n in info["notes"]:
        typer.echo(f"note: {n}")
    if info["errors"]:
        for err in info["errors"]:
            typer.echo(f"  - {err['loc']}: {err['msg']} [{err['type']}]", err=True)
    else:
        typer.echo("validated: OK")


if __name__ == "__main__":  # pragma: no cover
    app()
