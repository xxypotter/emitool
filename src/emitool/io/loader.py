"""TOML case loader and conversion into engine domain objects (design Section 3)."""

from __future__ import annotations

import csv
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from emitool.engine import models as em
from emitool.engine.geometry import Polyline
from emitool.io import schema as sc


@dataclass(frozen=True)
class LoadedCase:
    case: sc.CaseFile
    path: Path
    sha256: str

    @property
    def base_dir(self) -> Path:
        return self.path.parent


def read_toml(path: str | Path) -> dict[str, Any]:
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def load_case(path: str | Path) -> LoadedCase:
    p = Path(path)
    case = sc.validate_case_dict(read_toml(p))
    return LoadedCase(case=case, path=p.resolve(), sha256=sc.case_sha256(case))


# --------------------------------------------------------------------------------------
# Schema -> engine conversions
# --------------------------------------------------------------------------------------
def to_soil_model(soil: sc.Soil) -> em.SoilModel:
    return em.SoilModel(tuple(soil.rho_ohm_m), tuple(soil.thickness_m))


def to_sounding(s: sc.Sounding) -> em.Sounding:
    n = len(s.rho_a_ohm_m if s.rho_a_ohm_m is not None else s.v_over_i_ohm)
    mn = None
    if s.mn_m is not None:
        mn = np.full(n, float(s.mn_m)) if not isinstance(s.mn_m, list) else np.asarray(s.mn_m, float)
    rel = None
    if s.rel_error_pct is not None:
        rel = np.asarray(s.rel_error_pct, float) / 100.0
        if rel.ndim == 0:
            rel = np.full(n, float(rel))
    kwargs: dict[str, Any] = {"rel_error": rel, "label": s.label}

    if s.array == "general":
        dists = tuple(np.asarray(getattr(s, k), float) for k in ("r_am_m", "r_bm_m", "r_an_m", "r_bn_m"))
    elif s.array == "wenner":
        a = np.asarray(s.spacing_m, float)
        dists = (a, 2.0 * a, 2.0 * a, a)
    else:
        sp = np.asarray(s.spacing_m, float)
        b = mn / 2.0 if mn is not None else np.zeros(n)
        dists = (sp - b, sp + b, sp + b, sp - b)

    if s.rho_a_ohm_m is not None:
        rho_a = np.asarray(s.rho_a_ohm_m, float)
    else:
        k = em.geometric_factor(*dists)
        rho_a = em.apparent_resistivity_from_readings(k, np.asarray(s.v_over_i_ohm, float))

    if s.array == "wenner":
        return em.Sounding.wenner(np.asarray(s.spacing_m, float), rho_a, **kwargs)
    if s.array == "schlumberger":
        return em.Sounding.schlumberger(np.asarray(s.spacing_m, float), rho_a, mn_m=mn, **kwargs)
    return em.Sounding.general(*dists, rho_a, **kwargs)


def _grid_polylines(g: sc.GridGeometry) -> list[tuple[str, Polyline]]:
    z = -g.depth_m
    n_x = int(round((g.x_max_m - g.x_min_m) / g.spacing_x_m)) + 1
    n_y = int(round((g.y_max_m - g.y_min_m) / g.spacing_y_m)) + 1
    out: list[tuple[str, Polyline]] = []
    for i, x in enumerate(np.linspace(g.x_min_m, g.x_max_m, n_x)):
        out.append((f"x{i}", Polyline(np.array([[x, g.y_min_m, z], [x, g.y_max_m, z]]))))
    for j, y in enumerate(np.linspace(g.y_min_m, g.y_max_m, n_y)):
        out.append((f"y{j}", Polyline(np.array([[g.x_min_m, y, z], [g.x_max_m, y, z]]))))
    return out


def to_conductors(c: sc.Conductor, base_dir: Path) -> list[em.Conductor]:
    """Engine conductors for one schema conductor (a geometry_grid expands into several)."""
    coating = None
    if c.coating is not None:
        coating = em.Coating(c.coating.resistance_ohm_m2, c.coating.thickness_m, c.coating.eps_r)
    material = em.Material(c.material.sigma_c, c.material.mu_r)

    def build(name: str, geom: Polyline) -> em.Conductor:
        return em.Conductor(
            name=name,
            kind=c.kind,
            geometry=geom,
            radius_m=c.radius_m,
            gmr_m=c.gmr_m,
            material=material,
            coating=coating,
            wall_thickness_m=c.wall_thickness_m,
        )

    if c.geometry is not None:
        return [build(c.name, Polyline(np.asarray(c.geometry.points_m, float)))]
    if c.geometry_file is not None:
        return [build(c.name, Polyline.from_csv(base_dir / c.geometry_file))]
    return [build(f"{c.name}:{suffix}", geom) for suffix, geom in _grid_polylines(c.geometry_grid)]


def to_conductor(c: sc.Conductor, base_dir: Path) -> em.Conductor:
    items = to_conductors(c, base_dir)
    if len(items) != 1:
        raise ValueError(f"conductor {c.name!r} expands to {len(items)} conductors; use to_conductors")
    return items[0]


def to_energization(e: sc.Energization | None, f: sc.Frequency) -> em.EnergizationCase | None:
    if e is None:
        return None
    fault = None
    if e.fault is not None:
        fault = em.FaultSpec(e.fault.faulted_phase, e.fault.total_fault_a, e.fault.split_factor)
    return em.EnergizationCase(
        mode=e.mode,
        frequency_hz=f.fundamental_hz,
        currents=tuple(em.PhasorCurrent(c.conductor, c.magnitude_a, c.angle_deg) for c in e.currents),
        harmonics_hz=tuple(f.harmonics_hz),
        fault=fault,
    )


def _fault_ladder_spec(c: sc.CaseFile):
    from emitool.engine.lines.fault_ladder import FaultLadderSpec

    f = c.fault_ladder
    spans = np.asarray(f.span_lengths_m, float) if f.span_lengths_m is not None else np.full(int(f.n_spans), float(f.span_m))
    towers = np.asarray(f.tower_resistances_ohm, float) if f.tower_resistances_ohm is not None else np.full(spans.size - 1, float(f.tower_resistance_ohm))
    return FaultLadderSpec(
        faulted_phase=f.faulted_phase or c.energization.fault.faulted_phase,
        shields=tuple(f.shields),
        span_lengths_m=spans,
        tower_resistances_ohm=towers,
        terminal_resistances_ohm=(float(f.terminal_resistances_ohm[0]), float(f.terminal_resistances_ohm[1])),
        fault_tower=int(f.fault_tower),
        i_from_terminal_1_a=None if f.i_from_terminal_1_a is None else f.i_from_terminal_1_a * np.exp(1j * np.radians(f.angle_1_deg)),
        i_from_terminal_2_a=None if f.i_from_terminal_2_a is None else f.i_from_terminal_2_a * np.exp(1j * np.radians(f.angle_2_deg)),
        origin_chainage_m=float(f.origin_chainage_m),
    )


def _terminal(t: sc.SourceTerminal, label: str, notes: list[str]):
    """Engine ``Terminal``; a lone source without ``angle_deg`` is the phase reference at 0 deg and
    the note says so (the schema requires both angles when both terminals are sources)."""
    from emitool.engine.lines.source import Terminal

    z = {k: (None if getattr(t, k) is None else getattr(t, k).value) for k in ("z_source_ohm", "z1_ohm", "z0_ohm", "load_impedance_ohm")}
    angle = t.angle_deg
    if t.kind == "source" and angle is None:
        angle = 0.0
        notes.append(f"{label} angle_deg not given: taken as the phase reference 0 deg (the only source of the circuit)")
    return Terminal(t.kind, voltage_kv_ll=t.voltage_kv_ll, angle_deg=angle, **z)


def _source_model(c: sc.CaseFile, conductors: tuple[em.Conductor, ...]):
    """``SourceModel`` of ``[energization.source]``; the line length and the fault chainage fall
    back to the first phase polyline and the ``[fault_ladder]`` fault tower, and a lone source's
    missing angle to the 0 deg reference, only with a recorded note."""
    from emitool.engine.lines.source import SourceModel

    s = c.energization.source
    notes: list[str] = []
    if s.line_length_m is not None:
        length, length_src = float(s.line_length_m), "case file"
    else:
        first = next(cond for cond in conductors if cond.kind == "phase")
        length, length_src = float(first.geometry.length_m), f"first phase polyline ({first.name})"
        notes.append(f"line length from the polyline of {first.name}: {length:g} m (energization.source.line_length_m not given)")
    fault: dict = {}
    if c.energization.mode == "fault":
        phase = s.faulted_phase or c.energization.fault.faulted_phase
        if s.fault_chainage_m is not None:
            x_f, x_src = float(s.fault_chainage_m), "case file"
        elif s.fault_at is not None:
            x_f, x_src = (0.0 if s.fault_at == "terminal_1" else length), s.fault_at
        else:
            x_f = c.fault_ladder.fault_chainage_m
            x_src = f"[fault_ladder] fault tower {c.fault_ladder.fault_tower}"
            notes.append(
                f"fault chainage {x_f:g} m from the [fault_ladder] fault tower"
                f" {c.fault_ladder.fault_tower} (energization.source.fault_chainage_m not given)"
            )
        fault = {"faulted_phase": phase, "fault_chainage_m": x_f, "fault_impedance_ohm": s.fault_impedance_ohm.value, "fault_chainage_source": x_src}
    t1 = _terminal(s.terminal_1, "terminal 1", notes)
    t2 = _terminal(s.terminal_2, "terminal 2", notes)
    return SourceModel(t1, t2, length, length_src, notes=tuple(notes), fault_solve=s.fault_solve, charging=bool(s.charging), **fault)
def to_mitigation(c: sc.CaseFile, conductors, soil: em.SoilModel | None):
    """Engine mitigation elements with their conductance resolved and checked against the pipe.

    The Sunde source takes the soil resistivity at the ribbon depth from the case soil model
    unless the element gives ``rho_ohm_m``; the summary records the source that was used. A coupled
    ribbon is checked against the pipe geometry (radius and depth profile from the loaded
    polyline, so sidecar geometries are covered here while the schema covers inline ones).
    """
    from emitool.engine.lines import mitigation as mit

    if not c.mitigation:
        return ()
    pipes = [x for x in conductors if x.kind == "pipe"]
    if len(pipes) != 1:
        raise ValueError("[[mitigation]] needs exactly one conductor of kind 'pipe'")
    pipe = pipes[0]
    length = pipe.geometry.length_m
    pipe_profile = (pipe.geometry.chainage_m, -pipe.geometry.points_m[:, 2])
    out = []
    for m in c.mitigation:
        if m.kind == "decoupler":
            if m.rod is None:
                out.append(mit.Decoupler(m.name, float(m.chainage_m), float(m.resistance_ohm)))
                continue
            rod, poly, r_e = _rod_electrode(m.name, m.rod, pipe, m.chainage_m, soil, c)
            device = float(m.resistance_ohm or 0.0)
            out.append(mit.Decoupler(m.name, float(m.chainage_m), device + r_e, rod=rod, electrode=poly, electrode_radius_m=rod.radius_m, device_resistance_ohm=device, electrode_resistance_ohm=r_e))
            continue
        rho = m.rho_ohm_m
        by_geom = m.conductance_s_per_m is None and m.resistance_to_earth_ohm is None
        if by_geom and rho is None:
            if soil is None:
                raise ValueError(f"mitigation {m.name!r}: the Sunde source needs rho_ohm_m or a [soil] block")
            rho = mit.rho_at_depth(soil, m.depth_m)
        g, source = mit.ribbon_conductance(
            m.end_m - m.start_m,
            conductance_s_per_m=m.conductance_s_per_m,
            resistance_to_earth_ohm=m.resistance_to_earth_ohm,
            radius_m=m.radius_m if by_geom else None,
            depth_m=m.depth_m if by_geom else None,
            rho_ohm_m=rho,
        )
        if m.model == "distributed":
            pos = {"radius_m": m.radius_m, "depth_m": m.depth_m, "offset_m": m.offset_m} if m.offset_m is not None else {}
            if pos and (m.radius_m is None or m.depth_m is None):  # the schema refuses a half-stated position
                raise ValueError(f"mitigation {m.name!r}: the ribbon position needs offset_m, radius_m and depth_m together")
            out.append(mit.DistributedRibbon(m.name, float(m.start_m), float(m.end_m), g, source, **pos))
        else:
            out.append(
                mit.CoupledRibbon(
                    m.name, float(m.start_m), float(m.end_m), g, float(m.radius_m), float(m.depth_m), float(m.offset_m),
                    m.material.sigma_c, m.material.mu_r, float(m.bond_resistance_ohm),
                    bond_chainages_m=tuple(float(x) for x in (m.bond_chainages_m or ())),
                    bond_spacing_m=m.bond_spacing_m, conductance_source=source, mutual_coupling=m.mutual_coupling,
                )
            )
    mit.check_mitigation(out, length, pipe_radius_m=pipe.radius_m, pipe_depth_m=pipe_profile)
    return tuple(out)


def _rod_electrode(name: str, rod: sc.RodGeometry, pipe: em.Conductor, chainage_m: float, soil: em.SoilModel | None, c: sc.CaseFile):
    """(RodSpec, rod polyline on the pipe at ``chainage_m``, LF MoM resistance of the lone rod in
    the case soil)."""
    from emitool.engine.lines import mitigation as mit

    spec = mit.RodSpec(float(rod.length_m), float(rod.radius_m), float(rod.depth_m), float(rod.offset_m))
    poly = mit.rod_polyline(pipe.geometry, float(chainage_m), spec)
    return spec, poly, _electrode_resistance(name, poly, spec.radius_m, soil, c)


def to_appurtenances(c: sc.CaseFile, conductors, soil: em.SoilModel | None):
    """Engine appurtenances with their rod electrodes built on the pipe and resolved (LF MoM)
    electrode resistances; chainages are checked against the pipe length."""
    from emitool.engine.lines import mitigation as mit

    if not c.appurtenances:
        return ()
    pipes = [x for x in conductors if x.kind == "pipe"]
    if len(pipes) != 1:
        raise ValueError("[[appurtenances]] needs exactly one conductor of kind 'pipe'")
    pipe = pipes[0]
    out = []
    for a in c.appurtenances:
        if a.rod is None:
            out.append(mit.Appurtenance(a.name, float(a.chainage_m), resistance_ohm=None if a.resistance_ohm is None else float(a.resistance_ohm)))
            continue
        if a.resistance_ohm is None:  # the schema refuses this; no lead resistance is assumed here either
            raise ValueError(f"appurtenance {a.name!r}: with a rod, resistance_ohm (lead and device resistance, 0 = direct bond) must be stated")
        spec, poly, r_e = _rod_electrode(a.name, a.rod, pipe, a.chainage_m, soil, c)
        out.append(mit.Appurtenance(a.name, float(a.chainage_m), resistance_ohm=float(a.resistance_ohm), electrode=poly, electrode_radius_m=spec.radius_m, rod=spec, electrode_resistance_ohm=r_e))
    mit.check_appurtenances(out, pipe.geometry.length_m)
    return tuple(out)


def _electrode_resistance(name: str, poly: Polyline, radius_m: float, soil: em.SoilModel | None, c: sc.CaseFile) -> float:
    from emitool.engine.lines import mitigation as mit

    if soil is None:
        raise ValueError(f"{name!r}: a rod electrode needs a [soil] block for its resistance")
    return mit.electrode_resistance_ohm(poly, radius_m, soil, min(float(c.analysis.max_segment_m), 0.5), int(c.analysis.gauss_points))


def read_current_samples(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """CSV sidecar of a sampled transient current: the header ``time_s,current_a`` and one sample
    per row with strictly increasing times (docs/transients.md)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"transient source file {p} not found (the path is relative to the case file)")
    with open(p, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.reader(fh) if r and any(c.strip() for c in r)]
    header = [c.strip() for c in rows[0]] if rows else []
    if header != ["time_s", "current_a"]:
        raise ValueError(f"{p}: the first line must be the header time_s,current_a (got {','.join(header) if header else 'an empty file'})")
    try:
        data = np.array([[float(r[0]), float(r[1])] for r in rows[1:]], dtype=float)
    except (ValueError, IndexError):
        raise ValueError(f"{p}: every row after the header must hold the two numbers time_s,current_a") from None
    if data.ndim != 2 or data.shape[0] < 2:
        raise ValueError(f"{p}: at least two samples time_s,current_a are needed")
    t, i = data[:, 0], data[:, 1]
    if np.any(np.diff(t) <= 0.0):
        raise ValueError(f"{p}: time_s must be strictly increasing")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(i))):
        raise ValueError(f"{p}: time_s and current_a must be finite")
    return t, i


def _transient_extras(c: sc.CaseFile, base_dir: Path) -> dict[str, Any]:
    """``extras["transient"]``: the grid controls, the source spec (a sampled current loaded from
    its sidecar) and the probes, as ``engine.transient.waveforms.waveform_from_spec`` and
    ``engine.transient.response.Probe`` take them."""
    t = c.transient
    src = t.source
    spec: dict[str, Any] = {"kind": src.kind, "delay_s": float(src.delay_s)}
    for key in sc._TRANSIENT_SOURCE_FIELDS[src.kind]:
        spec[key] = getattr(src, key)
    if src.kind == "sampled":
        spec["time_s"], spec["current_a"] = read_current_samples(base_dir / src.file)
    return {
        "time_step_s": float(t.time_step_s),
        "window_s": float(t.window_s),
        "tail_cutoff": float(t.tail_cutoff),
        "spectrum_cutoff": float(t.spectrum_cutoff),
        "store_node_potentials": bool(t.store_node_potentials),
        "source": spec,
        "probes": [{"name": p.name, "point_m": [float(v) for v in p.point_m], "step_to_m": None if p.step_to_m is None else [float(v) for v in p.step_to_m]} for p in t.probes],
    }


@dataclass(frozen=True)
class EngineCase:
    """Engine-side view of a validated case."""

    mode: str
    soil: em.SoilModel | None = None
    sounding: em.Sounding | None = None
    inversion: sc.SoundingInversion | None = None
    conductors: tuple[em.Conductor, ...] = ()
    terminations: tuple[em.Termination, ...] = ()
    energization: em.EnergizationCase | None = None
    observations: tuple[em.ObservationRequest, ...] = ()
    criteria: sc.Criteria | None = None
    extras: dict[str, Any] = field(default_factory=dict)


def to_engine(loaded: LoadedCase) -> EngineCase:
    c = loaded.case
    soil = to_soil_model(c.soil) if c.soil is not None else None
    conductors = tuple(cond for x in c.conductors for cond in to_conductors(x, loaded.base_dir))
    has_source = c.energization is not None and c.energization.source is not None
    return EngineCase(
        mode=c.analysis.mode,
        soil=soil,
        sounding=to_sounding(c.sounding) if c.sounding is not None else None,
        inversion=c.sounding.inversion if c.sounding is not None else None,
        conductors=conductors,
        terminations=tuple(
            em.Termination(t.conductor, t.at, t.type, t.shunt_resistance_ohm) for t in c.terminations
        ),
        energization=to_energization(c.energization, c.frequency),
        observations=tuple(
            em.ObservationRequest(o.name, o.along, o.spacing_m, o.reach_m, o.stride_m)
            for o in c.observation
        ),
        criteria=c.criteria,
        extras={
            "row_sectioning": c.analysis.row_sectioning.model_dump(),
            "earth_return": c.analysis.earth_return,
            "internal_impedance": c.analysis.internal_impedance,
            "line_rho_ohm_m": c.analysis.line_rho_ohm_m,
            "max_gamma_length": c.analysis.max_gamma_length,
            "max_segment_m": c.analysis.max_segment_m,
            "gauss_points": c.analysis.gauss_points,
            "junction_tol_m": c.analysis.junction_tolerance_m,
            "connect_crossings": c.analysis.connect_crossings,
            "segments_per_wavelength": c.analysis.segments_per_wavelength,
            "eps_r": c.soil.eps_r if c.soil is not None else None,
            "sweep_hz": [float(f) for f in c.frequency.sweep_hz],
            "shield_model": c.energization.shield_model if c.energization is not None else None,
            "fault_ladder": _fault_ladder_spec(c) if c.fault_ladder is not None else None,
            "source": _source_model(c, conductors) if has_source else None,
            "mitigation": to_mitigation(c, conductors, soil),
            "appurtenances": to_appurtenances(c, conductors, soil),
            "coupling": c.analysis.coupling,
            "pipe_segment_m": c.analysis.pipe_segment_m,
            "transient": _transient_extras(c, loaded.base_dir) if c.transient is not None else None,
            "injections": [
                {"conductor": i.conductor, "at": i.at, "current": i.magnitude_a * np.exp(1j * np.radians(i.angle_deg))}
                for i in (c.energization.injections if c.energization is not None else [])
            ],
            "surface_grids": [
                {"name": o.name, "spacing_m": o.spacing_m, "stride_m": o.stride_m, "x_min_m": o.x_min_m, "x_max_m": o.x_max_m, "y_min_m": o.y_min_m, "y_max_m": o.y_max_m}
                for o in c.observation
                if o.along == "surface_grid"
            ],
        },
    )
