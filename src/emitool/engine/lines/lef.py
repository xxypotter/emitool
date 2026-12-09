"""Driving longitudinal electric field, shield current split, ROW sectioning and the LEF engine
(design 4.3.2, 4.3.3 and the Phase 2 orchestration).

Source::

    E_x = - sum_k Z_m,k I_k       over phases AND shield / neutral conductors
    eta = |E_with_shields| / |E_phases_only|                (shielding factor)

Continuously grounded shield wires carry the induced current that solves
``Z_ss I_s = - Z_sp I_p`` (tower footing resistance neglected). A fault case either models the
shields explicitly (``shield_model="computed"``) or applies the IEEE 367 split factor to the
faulted-phase current (``shield_model="split_factor"``, shields carry no current); the case file
must say which, nothing is defaulted.

Sectioning: the pipe is sampled along its chainage; for every energized conductor the nearest
point of its polyline in the horizontal plane gives the horizontal offset and the conductor height;
sections close where any offset has drifted by more than ``max_separation_change_m`` (respecting
``min_segment_m``) and at forced breakpoints (pipe vertices, projections of conductor vertices,
grounds, joints). Each section gets constant Z_m and E.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from emitool.engine import models as em
from emitool.engine.geometry import Polyline
from emitool.engine.impedance import EarthModel, mutual_impedance, self_impedance
from emitool.engine.impedance import internal as internal_z
from emitool.engine.lines import mitigation as mit
from emitool.engine.lines import network, pul, tl

SHIELD_KINDS = ("shield", "neutral")


# --------------------------------------------------------------------------------------
# Source
# --------------------------------------------------------------------------------------
def driving_field(z_mutual_ohm_per_m, currents_a) -> complex:
    """E = - sum_k Z_m,k I_k  (V/m)."""
    return complex(-np.sum(np.asarray(z_mutual_ohm_per_m, dtype=complex) * np.asarray(currents_a, dtype=complex)))


def shielding_factor(e_with_shields: complex, e_phases_only: complex) -> float:
    base = abs(e_phases_only)
    return float(abs(e_with_shields) / base) if base > 0.0 else float("nan")


def shield_currents(z_full, phase_idx, shield_idx, phase_currents) -> np.ndarray:
    """Induced currents in continuously grounded shields: Z_ss I_s = - Z_sp I_p."""
    z = np.asarray(z_full, dtype=complex)
    p, s = list(phase_idx), list(shield_idx)
    z_ss = z[np.ix_(s, s)]
    z_sp = z[np.ix_(s, p)]
    return -np.linalg.solve(z_ss, z_sp @ np.asarray(phase_currents, dtype=complex))


# --------------------------------------------------------------------------------------
# Geometry: separation profiles and sectioning
# --------------------------------------------------------------------------------------
def _interp_xyz(poly: Polyline, chainage: np.ndarray) -> np.ndarray:
    c = poly.chainage_m
    return np.column_stack([np.interp(chainage, c, poly.points_m[:, k]) for k in range(3)])


def nearest_points(xy: np.ndarray, poly: Polyline) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Nearest point of ``poly`` (horizontal plane) to each (x, y).

    Returns (xyz of the nearest points (N,3), horizontal distance (N,), segment index (N,), t (N,)).
    """
    pts = poly.points_m
    a = pts[:-1, :2]
    ab = pts[1:, :2] - a
    l2 = np.sum(ab * ab, axis=1)
    d = xy[:, None, :] - a[None, :, :]
    t = np.clip(np.sum(d * ab[None, :, :], axis=2) / np.where(l2 > 0.0, l2, 1.0), 0.0, 1.0)
    q = a[None, :, :] + t[..., None] * ab[None, :, :]
    dist = np.linalg.norm(xy[:, None, :] - q, axis=2)
    k = np.argmin(dist, axis=1)
    rows = np.arange(xy.shape[0])
    tk = t[rows, k]
    z = pts[:-1, 2][k] + tk * (pts[1:, 2][k] - pts[:-1, 2][k])
    return np.column_stack([q[rows, k], z]), dist[rows, k], k, tk


def projected_chainage(vertices_xy: np.ndarray, pipe: Polyline) -> np.ndarray:
    """Chainage along ``pipe`` of the pipe point nearest to each vertex."""
    _, _, k, t = nearest_points(vertices_xy, pipe)
    seg_len = pipe.segment_lengths_m
    return pipe.chainage_m[k] + t * seg_len[k]


def separation_profile(pipe: Polyline, other: Polyline, chainage) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(horizontal offset, conductor z, nearest xyz) of ``other`` at the given pipe chainages."""
    chainage = np.atleast_1d(np.asarray(chainage, dtype=float))
    pipe_xyz = _interp_xyz(pipe, chainage)
    xyz, dist, _, _ = nearest_points(pipe_xyz[:, :2], other)
    return dist, xyz[:, 2], xyz


@dataclass(frozen=True)
class RowSection:
    start_m: float
    end_m: float
    pipe_z_m: float
    pipe_point_m: tuple[float, float, float]
    horizontal_offset_m: dict[str, float]
    conductor_z_m: dict[str, float]
    conductor_point_m: dict[str, tuple[float, float, float]]
    lateral_offset_m: dict[str, float] = field(default_factory=dict)  # signed: + left of the pipe direction
    conductor_chainage_m: dict[str, float] = field(default_factory=dict)  # along the conductor polyline
    conductor_direction: dict[str, float] = field(default_factory=dict)  # +1 along the pipe, -1 against

    @property
    def length_m(self) -> float:
        return self.end_m - self.start_m

    @property
    def mid_m(self) -> float:
        return 0.5 * (self.start_m + self.end_m)


def section_row(
    pipe: Polyline,
    others: dict[str, Polyline],
    max_separation_change_m: float,
    min_segment_m: float,
    breakpoints=(),
    samples_per_min_segment: int = 4,
) -> list[RowSection]:
    """Cut the pipe into quasi-parallel sections of piecewise-constant separation."""
    length = pipe.length_m
    step = max(min_segment_m / samples_per_min_segment, 1e-6)
    grid = set(np.arange(0.0, length, step).tolist())
    forced = {0.0, length}
    forced.update(float(c) for c in pipe.chainage_m)
    for poly in others.values():
        forced.update(float(c) for c in projected_chainage(poly.points_m[:, :2], pipe))
    forced.update(float(b) for b in breakpoints if 0.0 < float(b) < length)
    forced = {c for c in forced if 0.0 <= c <= length}
    grid.update(forced)
    grid_arr = np.array(sorted(grid))
    # drop near-duplicates
    keep = np.concatenate([[True], np.diff(grid_arr) > 1e-9])
    grid_arr = grid_arr[keep]
    is_forced = np.array([any(abs(g - f) <= 1e-9 for f in forced) for g in grid_arr])

    pipe_xyz = _interp_xyz(pipe, grid_arr)
    pipe_tan = _tangent(pipe, grid_arr)
    offsets: dict[str, np.ndarray] = {}
    zs: dict[str, np.ndarray] = {}
    near: dict[str, np.ndarray] = {}
    lateral: dict[str, np.ndarray] = {}
    chain: dict[str, np.ndarray] = {}
    direction: dict[str, np.ndarray] = {}
    for name, poly in others.items():
        xyz, dist, kseg, tseg = nearest_points(pipe_xyz[:, :2], poly)
        offsets[name], zs[name], near[name] = dist, xyz[:, 2], xyz
        rel = xyz[:, :2] - pipe_xyz[:, :2]
        side = np.sign(pipe_tan[:, 0] * rel[:, 1] - pipe_tan[:, 1] * rel[:, 0])
        lateral[name] = np.where(side == 0, 1.0, side) * dist
        seg_len = poly.segment_lengths_m
        chain[name] = poly.chainage_m[kseg] + tseg * seg_len[kseg]
        seg_dir = (poly.points_m[1:, :2] - poly.points_m[:-1, :2])[kseg]
        seg_dir = seg_dir / np.maximum(np.linalg.norm(seg_dir, axis=1), 1e-300)[:, None]
        dots = np.sum(seg_dir * pipe_tan[:, :2], axis=1)
        direction[name] = np.where(dots < 0.0, -1.0, 1.0)

    sections: list[RowSection] = []
    n = grid_arr.size
    i0 = 0
    k = 1
    while k < n:
        change = max((abs(offsets[nm][k] - offsets[nm][i0]) for nm in others), default=0.0)
        if change > max_separation_change_m and k - 1 > i0 and grid_arr[k - 1] - grid_arr[i0] >= min_segment_m - 1e-9:
            sections.append(_make_section(grid_arr, pipe_xyz, offsets, zs, near, lateral, chain, direction, i0, k - 1))
            i0 = k - 1
            continue
        if is_forced[k] or k == n - 1:
            sections.append(_make_section(grid_arr, pipe_xyz, offsets, zs, near, lateral, chain, direction, i0, k))
            i0 = k
        k += 1
    return sections


def _tangent(poly: Polyline, chainage: np.ndarray) -> np.ndarray:
    """Unit tangent of the polyline at each chainage (segment direction)."""
    edges = poly.chainage_m
    k = np.clip(np.searchsorted(edges, chainage, side="right") - 1, 0, poly.n_points - 2)
    d = poly.points_m[1:] - poly.points_m[:-1]
    t = d[k]
    return t / np.maximum(np.linalg.norm(t, axis=1), 1e-300)[:, None]


def _make_section(grid, pipe_xyz, offsets, zs, near, lateral, chain, direction, i0, i1) -> RowSection:
    sl = slice(i0, i1 + 1)
    mid = 0.5 * (grid[i0] + grid[i1])
    im = i0 + int(np.argmin(np.abs(grid[sl] - mid)))
    return RowSection(
        start_m=float(grid[i0]),
        end_m=float(grid[i1]),
        pipe_z_m=float(np.mean(pipe_xyz[sl, 2])),
        pipe_point_m=tuple(float(v) for v in pipe_xyz[im]),
        horizontal_offset_m={nm: float(np.mean(offsets[nm][sl])) for nm in offsets},
        conductor_z_m={nm: float(np.mean(zs[nm][sl])) for nm in zs},
        conductor_point_m={nm: tuple(float(v) for v in near[nm][im]) for nm in near},
        lateral_offset_m={nm: float(np.mean(lateral[nm][sl])) for nm in lateral},
        conductor_chainage_m={nm: float(chain[nm][im]) for nm in chain},
        conductor_direction={nm: float(direction[nm][im]) for nm in direction},
    )


# --------------------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LefSectionResult:
    section: RowSection
    z_mutual_ohm_per_m: dict[str, complex]
    currents_a: dict[str, complex]
    e_v_per_m: complex
    e_phases_only_v_per_m: complex
    shielding_factor: float


@dataclass(frozen=True)
class LefResult:
    pipe_name: str
    mode: str
    frequency_hz: float
    rho_ohm_m: float
    earth_model: str
    shield_model: str
    pul: pul.PipeParameters
    sections: list[LefSectionResult]
    solution: network.NetworkSolution
    profile_x_m: np.ndarray
    profile_v: np.ndarray
    profile_i: np.ndarray
    profile_e: np.ndarray
    profile_offsets_m: dict[str, np.ndarray]
    profile_xyz_m: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    notes: list[str] = field(default_factory=list)
    fault_ladder: object | None = None  # FaultDistribution when shield_model == "fault_ladder"
    mitigation: list[mit.MitigationElementResult] = field(default_factory=list)

    @property
    def length_m(self) -> float:
        return self.solution.length_m

    @property
    def v_max(self) -> float:
        return float(np.max(np.abs(self.profile_v)))

    @property
    def v_max_chainage_m(self) -> float:
        return float(self.profile_x_m[int(np.argmax(np.abs(self.profile_v)))])

    @property
    def i_max(self) -> float:
        return float(np.max(np.abs(self.profile_i)))

    @property
    def e_max(self) -> float:
        return float(max(abs(s.e_v_per_m) for s in self.sections))

    def summary(self) -> dict:
        currents = {}
        for s in self.sections:
            for nm, cur in s.currents_a.items():
                currents.setdefault(nm, []).append(cur)
        return {
            "pipe": self.pipe_name,
            "mode": self.mode,
            "frequency_hz": self.frequency_hz,
            "rho_ohm_m": self.rho_ohm_m,
            "earth_model": self.earth_model,
            "shield_model": self.shield_model,
            "length_m": self.length_m,
            "n_sections": len(self.sections),
            "v_max_v": self.v_max,
            "v_max_chainage_m": self.v_max_chainage_m,
            "v_start_v": float(abs(self.profile_v[0])),
            "v_end_v": float(abs(self.profile_v[-1])),
            "i_max_a": self.i_max,
            "e_max_v_per_km": self.e_max * 1e3,
            "currents_a": {nm: {"magnitude": float(np.max(np.abs(v))), "angle_deg": float(np.degrees(np.angle(v[0])))} for nm, v in currents.items()},
            "shielding_factor_min": float(np.nanmin([s.shielding_factor for s in self.sections])) if self.sections else float("nan"),
            "pul": {k: (str(v) if isinstance(v, complex) else v) for k, v in self.pul.summary().items()},
            "notes": list(self.notes),
            "fault_ladder": self.fault_ladder.summary() if self.fault_ladder is not None else None,
            "mitigation": [m.summary() for m in self.mitigation],
        }


def energized_currents(energization: em.EnergizationCase, conductors: list[em.Conductor], shield_model: str) -> tuple[dict[str, complex], list[str], list[str]]:
    """Base currents per energized conductor and the list of shields whose current must be computed."""
    notes: list[str] = []
    base: dict[str, complex] = {c.name: 0j for c in conductors}
    for cur in energization.currents:
        base[cur.conductor] = cur.magnitude_a * np.exp(1j * np.radians(cur.angle_deg))
    shields = [c.name for c in conductors if c.kind in SHIELD_KINDS]
    if energization.mode == "fault" and shield_model != "fault_ladder":
        f = energization.fault
        if f.total_fault_a is None:
            raise ValueError("the fault current is not resolved: solve the source model first (lines.source) or give energization.fault.total_fault_a")
        # the fault phasor keeps its angle: a given total_fault_a is the reference at 0 deg, a source
        # model hands over the solved angle so that the pre-fault currents of the other phases keep
        # their relation to it (the engine integrates the phasor set the source solve produced)
        i_f = f.total_fault_a * np.exp(1j * np.radians(f.angle_deg))
        angle = f" /_{f.angle_deg:.2f} deg" if f.angle_deg != 0.0 else ""
        if shield_model == "split_factor" or not shields:
            i_f *= f.split_factor
            notes.append(f"faulted phase {f.faulted_phase}: {f.total_fault_a:g} A{angle} x split factor {f.split_factor:g} (IEEE 367 earth-return portion)")
        else:
            notes.append(f"faulted phase {f.faulted_phase}: {f.total_fault_a:g} A{angle}; shield return currents computed, split factor not applied")
        base[f.faulted_phase] = i_f
    to_compute: list[str] = []
    if shields:
        if shield_model == "computed":
            to_compute = shields
        elif shield_model == "split_factor":
            for nm in shields:
                base[nm] = 0j
        elif shield_model == "given":
            for nm in shields:
                if nm not in {c.conductor for c in energization.currents}:
                    notes.append(f"shield {nm}: no current given, taken as 0 A")
        elif shield_model == "fault_ladder":
            notes.append("fault current distribution: faulted-phase and shield currents set per section from the ladder solve")
        else:
            raise ValueError(f"unknown shield_model {shield_model!r}")
    return base, to_compute, notes


def _line_conductor(c: em.Conductor, x_m: float, z_m: float) -> pul.LineConductor:
    return pul.LineConductor(c.name, x_m, z_m, c.radius_m, c.gmr_m, sigma_s_per_m=c.material.sigma_c_s_per_m, mu_r=c.material.mu_r, kind="phase" if c.kind == "phase" else "shield")


def solve_fault_ladder(spec, sections: list[RowSection], energized: list[em.Conductor], f: float, rho: float, method: EarthModel):
    """Ladder solve of the faulted line using the cross-section at the first ROW section."""
    from emitool.engine.lines import fault_ladder as fc

    by_name = {c.name: c for c in energized}
    ref = sections[0]
    phase = by_name[spec.faulted_phase]
    phase_lc = _line_conductor(phase, ref.lateral_offset_m[phase.name], ref.conductor_z_m[phase.name])
    shield_lcs = [_line_conductor(by_name[nm], ref.lateral_offset_m[nm], ref.conductor_z_m[nm]) for nm in spec.shields]
    line = fc.ladder_from_geometry(phase_lc, shield_lcs, f, rho, spec.span_lengths_m, spec.tower_resistances_ohm, spec.terminal_resistances_ohm, method)
    sol = fc.solve_fault(line, spec.fault_tower, spec.i_from_terminal_1_a, spec.i_from_terminal_2_a)
    # per-shield split of the equivalent shield current (parallel shields bonded at the towers)
    n_s = len(shield_lcs)
    z_ss = np.empty((n_s, n_s), dtype=complex)
    z_sp = np.empty(n_s, dtype=complex)
    for i, si in enumerate(shield_lcs):
        r_i, gmr_i, r_ac_i = pul._effective(si, f)
        z_ss[i, i] = self_impedance(f, rho, si.z_m, r_i, method=method, z_int=complex(r_ac_i), gmr_m=gmr_i)
        for j in range(i + 1, n_s):
            z_ss[i, j] = z_ss[j, i] = mutual_impedance(f, rho, si.z_m, shield_lcs[j].z_m, si.x_m - shield_lcs[j].x_m, method)
        z_sp[i] = mutual_impedance(f, rho, si.z_m, phase_lc.z_m, si.x_m - phase_lc.x_m, method)
    return sol, z_ss, z_sp


def _fault_ladder_section_currents(sec: RowSection, spec, sol, z_ss, z_sp, base: dict[str, complex]) -> dict[str, complex]:
    from emitool.engine.lines import fault_ladder as fc

    currents = dict(base)
    chain = sec.conductor_chainage_m[spec.faulted_phase] - spec.origin_chainage_m
    edges = sol.line.node_chainage_m
    j = int(np.clip(np.searchsorted(edges, chain, side="right") - 1, 0, sol.line.n_spans - 1))
    sign = sec.conductor_direction.get(spec.faulted_phase, 1.0)
    i_phase = sol.phase_span_currents()[j]
    i_shield_total = sol.shield_currents[j]
    currents[spec.faulted_phase] = sign * i_phase
    per_shield = fc.split_shield_currents(z_ss, z_sp, i_shield_total, i_phase)
    for nm, val in zip(spec.shields, per_shield, strict=True):
        currents[nm] = sign * complex(val)
    return currents


def _conductor_self(f: float, rho: float, c: em.Conductor, z_m: float, method: EarthModel) -> complex:
    r_ac = internal_z.solid_round(c.radius_m, c.material.sigma_c_s_per_m, c.material.mu_r, f).real
    return self_impedance(f, rho, z_m, c.gmr_m, method=method, z_int=complex(r_ac), gmr_m=c.gmr_m)


def _section_currents(sec: RowSection, energized: list[em.Conductor], base: dict[str, complex], to_compute: list[str], f: float, rho: float, method: EarthModel) -> dict[str, complex]:
    currents = dict(base)
    if not to_compute:
        return currents
    names = [c.name for c in energized]
    by_name = {c.name: c for c in energized}
    n = len(names)
    z = np.empty((n, n), dtype=complex)
    for i, ni in enumerate(names):
        pi = np.asarray(sec.conductor_point_m[ni])
        z[i, i] = _conductor_self(f, rho, by_name[ni], sec.conductor_z_m[ni], method)
        for j in range(i + 1, n):
            nj = names[j]
            pj = np.asarray(sec.conductor_point_m[nj])
            x = float(np.hypot(pi[0] - pj[0], pi[1] - pj[1]))
            z[i, j] = z[j, i] = mutual_impedance(f, rho, sec.conductor_z_m[ni], sec.conductor_z_m[nj], x, method)
    s_idx = [names.index(nm) for nm in to_compute]
    p_idx = [k for k in range(n) if k not in s_idx]
    i_s = shield_currents(z, p_idx, s_idx, [currents[names[k]] for k in p_idx])
    for k, nm in zip(s_idx, to_compute, strict=True):
        currents[nm] = complex(i_s[s_idx.index(k)])
    return currents


def pipe_parameters(pipe: em.Conductor, frequency_hz: float, rho_ohm_m: float, earth_model: EarthModel, internal_model: str) -> pul.PipeParameters:
    """Per-unit-length parameters of the (buried, coated) pipe at its mean depth."""
    depth = -float(np.mean(pipe.geometry.points_m[:, 2]))
    if depth <= 0.0:
        raise ValueError("inductive_lef models a buried pipe: pipe z must be negative (below grade)")
    return pul.pipe_pul(
        od_m=2.0 * pipe.radius_m,
        depth_m=depth,
        sigma=pipe.material.sigma_c_s_per_m,
        mu_r=pipe.material.mu_r,
        coating_resistance_ohm_m2=pipe.coating.resistance_ohm_m2,
        coating_thickness_m=pipe.coating.thickness_m,
        coating_eps_r=pipe.coating.eps_r,
        frequency_hz=frequency_hz,
        rho=rho_ohm_m,
        earth_model=earth_model,
        internal_model=internal_model,
        wall_m=pipe.wall_thickness_m,
        gmr_m=pipe.gmr_m,
    )


def pipe_terminations(pipe: em.Conductor, terminations) -> tuple[network.Termination, network.Termination, list[tuple[float, float]], list[float]]:
    """(start, end, grounds, joints) of the pipe from the case terminations: end terminations as
    ``network.Termination`` pairs, interior grounds as (chainage, R_ohm), insulating joints as
    chainages (strictly inside the pipe)."""
    start: network.Termination = ("open", None)
    end: network.Termination = ("open", None)
    grounds: list[tuple[float, float]] = []
    joints: list[float] = []
    length = pipe.geometry.length_m
    for t in terminations:
        if t.conductor != pipe.name:
            continue
        kind = "ground" if t.type == "ground" else "open"
        if t.at == "start":
            start = (kind, t.shunt_resistance_ohm)
        elif t.at == "end":
            end = (kind, t.shunt_resistance_ohm)
        else:
            at = float(t.at)
            if at <= 0.0 or at >= length:
                raise ValueError(f"termination chainage {at} m is outside the pipe (0, {length:g})")
            if t.type == "ground":
                grounds.append((at, float(t.shunt_resistance_ohm)))
            elif t.type == "insulating_joint":
                joints.append(at)
    return start, end, grounds, joints


def run_inductive_lef(
    pipe: em.Conductor,
    energized: list[em.Conductor],
    rho_ohm_m: float,
    energization: em.EnergizationCase,
    terminations: list[em.Termination],
    shield_model: str,
    earth_model: EarthModel = "carson_clem",
    internal_model: str = "thin_skin",
    max_separation_change_m: float = 2.0,
    min_segment_m: float = 5.0,
    observation_spacing_m: float | None = None,
    max_gamma_length: float = 4.0,
    fault_ladder_spec=None,
    mitigation=(),
    extra_grounds=(),
) -> LefResult:
    """Full inductive LEF solve for one pipe against a set of energized conductors.

    ``mitigation``: elements of ``emitool.engine.lines.mitigation`` (distributed ribbons change the
    shunt admittance of the pieces they cover, decouplers become grounds, coupled ribbons go
    through the two-line solve); chainages are checked against the pipe length here.
    ``extra_grounds``: further (chainage, R_ohm) shunts to remote earth, the appurtenance grounds
    of the combined case (a chainage of 0 or the pipe length is allowed, as for decouplers).
    """
    if shield_model == "fault_ladder" and fault_ladder_spec is None:
        raise ValueError("shield_model='fault_ladder' needs a ladder specification ([fault_ladder] in the case)")
    if pipe.coating is None:
        raise ValueError("the pipe needs a coating definition (resistance, thickness, eps_r)")
    f = energization.frequency_hz
    others = {c.name: c.geometry for c in energized}
    params = pipe_parameters(pipe, f, rho_ohm_m, earth_model, internal_model)
    start, end, grounds, joints = pipe_terminations(pipe, terminations)
    length = pipe.geometry.length_m
    for x_g, r_g in extra_grounds:
        if x_g < -1e-9 or x_g > length + 1e-9:
            raise ValueError(f"ground at chainage {x_g:g} m lies outside the pipe (0 to {length:g} m)")
        grounds.append((float(x_g), float(r_g)))

    mitigation = list(mitigation)
    pipe_profile = (pipe.geometry.chainage_m, -pipe.geometry.points_m[:, 2])
    mit.check_mitigation(mitigation, length, pipe_radius_m=pipe.radius_m, pipe_depth_m=pipe_profile)
    decouplers = [e for e in mitigation if isinstance(e, mit.Decoupler)]
    dist_ribbons = [e for e in mitigation if isinstance(e, mit.DistributedRibbon)]
    coupled_ribbons = [e for e in mitigation if isinstance(e, mit.CoupledRibbon)]
    grounds += [(float(d.chainage_m), float(d.resistance_ohm)) for d in decouplers]
    breakpoints = [g for g, _ in grounds] + joints
    for r in dist_ribbons + coupled_ribbons:
        breakpoints += [r.start_m, r.end_m]
    for r in coupled_ribbons:
        breakpoints += list(r.bond_chainages_m)
    fc_sol = None
    if shield_model == "fault_ladder":
        # tower positions along the faulted phase become section breakpoints on the pipe
        probe = section_row(pipe.geometry, others, max_separation_change_m, min_segment_m, breakpoints=breakpoints)
        ph = fault_ladder_spec.faulted_phase
        for node_chain in fault_ladder_spec.node_chainage_m:
            # map a line chainage onto the pipe chainage through the sections' nearest points
            for sec in probe:
                if sec.conductor_chainage_m[ph] >= node_chain:
                    breakpoints.append(sec.mid_m)
                    break
    sections = section_row(pipe.geometry, others, max_separation_change_m, min_segment_m, breakpoints=breakpoints)
    base, to_compute, notes = energized_currents(energization, energized, shield_model)
    phase_names = [c.name for c in energized if c.kind not in SHIELD_KINDS]
    if shield_model == "fault_ladder":
        fc_sol, z_ss, z_sp = solve_fault_ladder(fault_ladder_spec, sections, energized, f, rho_ohm_m, earth_model)
        notes.append(f"fault current distribution: {fault_ladder_spec.n_spans} spans, fault at tower {fault_ladder_spec.fault_tower}, split factor {fc_sol.split_factor:.3f}, fault-tower GPR {fc_sol.gpr_fault_v:.4g} V")

    sec_results: list[LefSectionResult] = []
    segments: list[tl.Segment] = []
    for sec in sections:
        if shield_model == "fault_ladder":
            currents = _fault_ladder_section_currents(
                sec, fault_ladder_spec, fc_sol, z_ss, z_sp, base
            )
        else:
            currents = _section_currents(sec, energized, base, to_compute, f, rho_ohm_m, earth_model)
        z_m = {nm: mutual_impedance(f, rho_ohm_m, sec.conductor_z_m[nm], sec.pipe_z_m, sec.horizontal_offset_m[nm], earth_model) for nm in others}
        names = list(others)
        e = driving_field([z_m[nm] for nm in names], [currents[nm] for nm in names])
        e_phase = driving_field([z_m[nm] for nm in phase_names], [currents[nm] for nm in phase_names])
        sec_results.append(LefSectionResult(sec, z_m, currents, e, e_phase, shielding_factor(e, e_phase)))
        segments.append(tl.Segment(sec.length_m, params.z_ohm_per_m, params.y_s_per_m, e, sec.start_m, f"{sec.start_m:.1f}-{sec.end_m:.1f}"))

    if dist_ribbons:
        segments = mit.apply_distributed_ribbons(segments, dist_ribbons)
    lines = [_coupled_line(r, sec_results, f, rho_ohm_m, earth_model) for r in coupled_ribbons]
    if lines:
        sol = network.solve_coupled_lines(segments, lines, start=start, end=end, grounds=grounds, joints=joints, max_gamma_length=max_gamma_length)
    else:
        sol = network.solve_pipeline(segments, start=start, end=end, grounds=grounds, joints=joints, max_gamma_length=max_gamma_length)
    if observation_spacing_m is None:
        x = np.unique(np.concatenate([sol.node_chainage_m, [0.5 * (s.start_m + s.end_m) for s in sol.segments]]))
    else:
        x = np.unique(np.concatenate([np.arange(0.0, length, observation_spacing_m), [length], sol.node_chainage_m]))
    xs, v, i = sol.profile(x)
    e_prof = np.empty(xs.size, dtype=complex)
    starts = np.array([s.section.start_m for s in sec_results])
    for k, xk in enumerate(xs):
        idx = min(int(np.searchsorted(starts, xk, side="right")) - 1, len(sec_results) - 1)
        e_prof[k] = sec_results[max(idx, 0)].e_v_per_m
    offsets = {nm: separation_profile(pipe.geometry, poly, xs)[0] for nm, poly in others.items()}
    depth = -float(np.mean(pipe.geometry.points_m[:, 2]))
    notes.append(f"{len(sections)} sections; pipe depth {depth:.2f} m to centre line; earth-return model {earth_model}; internal model {internal_model}")
    element_results = _mitigation_results(mitigation, sol, xs)
    if element_results:
        notes.append(f"mitigation: {len(decouplers)} decoupler(s), {len(dist_ribbons)} distributed ribbon(s), {len(coupled_ribbons)} coupled ribbon(s)")
    return LefResult(
        pipe_name=pipe.name,
        mode=energization.mode,
        frequency_hz=f,
        rho_ohm_m=rho_ohm_m,
        earth_model=earth_model,
        shield_model=shield_model,
        pul=params,
        sections=sec_results,
        solution=sol,
        profile_x_m=xs,
        profile_v=v,
        profile_i=i,
        profile_e=e_prof,
        profile_offsets_m=offsets,
        profile_xyz_m=_interp_xyz(pipe.geometry, xs),
        notes=notes,
        fault_ladder=fc_sol,
        mitigation=element_results,
    )


# --------------------------------------------------------------------------------------
# Mitigation elements (Phase 8 part 2; see emitool.engine.lines.mitigation)
# --------------------------------------------------------------------------------------
def _ribbon_self_impedance(f: float, rho: float, ribbon: mit.CoupledRibbon, method: EarthModel) -> complex:
    """Series impedance of the bare ribbon: solid-round internal impedance plus the earth return
    of a buried conductor of its radius (same construction as ``pul.pipe_pul``)."""
    z_int = internal_z.solid_round(ribbon.radius_m, ribbon.sigma_c_s_per_m, ribbon.mu_r, f)
    z_earth = self_impedance(f, rho, -abs(ribbon.depth_m), ribbon.radius_m, method=method, z_int=0j, gmr_m=ribbon.radius_m)
    return complex(z_int + z_earth)


def _coupled_line(ribbon: mit.CoupledRibbon, sec_results: list[LefSectionResult], f: float, rho: float, method: EarthModel) -> network.CoupledLine:
    """The ribbon as a second line: its own EMF per ROW section from its position, the
    pipe-ribbon mutual impedance (unless switched off) and the bonds."""
    z_r = -abs(ribbon.depth_m)
    pieces: list[tuple[float, float, complex]] = []
    for r in sec_results:
        sec = r.section
        if sec.end_m <= ribbon.start_m + 1e-9 or sec.start_m >= ribbon.end_m - 1e-9:
            continue
        zs = []
        cur = []
        for nm, i_k in r.currents_a.items():
            lateral = sec.lateral_offset_m.get(nm, sec.horizontal_offset_m[nm])
            x = abs(lateral - ribbon.offset_m)
            zs.append(mutual_impedance(f, rho, sec.conductor_z_m[nm], z_r, x, method))
            cur.append(i_k)
        pieces.append((sec.start_m, sec.end_m, driving_field(zs, cur)))
    pipe_z = float(np.mean([r.section.pipe_z_m for r in sec_results]))
    z_pr = mutual_impedance(f, rho, pipe_z, z_r, abs(ribbon.offset_m), method) if ribbon.mutual_coupling else 0j
    return network.CoupledLine(
        ribbon.start_m,
        ribbon.end_m,
        _ribbon_self_impedance(f, rho, ribbon, method),
        complex(z_pr),
        complex(ribbon.conductance_s_per_m),
        tuple(pieces),
        ribbon.bonds,
        label=ribbon.name,
    )


def _mitigation_results(elements, sol, xs: np.ndarray) -> list[mit.MitigationElementResult]:
    out: list[mit.MitigationElementResult] = []
    for e in elements:
        if isinstance(e, mit.Decoupler):
            v = sol.node_potentials[sol.node_index_at(e.chainage_m)]
            out.append(mit.MitigationElementResult(e.name, "decoupler", "", complex(v / e.resistance_ohm), chainage_m=e.chainage_m, resistance_ohm=e.resistance_ohm))
        elif isinstance(e, mit.DistributedRibbon):
            i_e, gross = mit.distributed_ribbon_current(sol, e)
            out.append(
                mit.MitigationElementResult(
                    e.name, "ribbon", "distributed", i_e, start_m=e.start_m, end_m=e.end_m,
                    resistance_ohm=1.0 / (e.conductance_s_per_m * e.length_m) if e.conductance_s_per_m > 0.0 else None,
                    conductance_s_per_m=e.conductance_s_per_m, conductance_source=e.conductance_source,
                    current_to_earth_gross_a=gross, notes=["continuously bonded; ribbon series impedance neglected"],
                )
            )
        else:
            k_line = next(k for k, ln in enumerate(sol.lines) if ln.line.label == e.name)
            ln = sol.lines[k_line]
            x_r = np.unique(np.concatenate([xs[(xs >= e.start_m) & (xs <= e.end_m)], ln.node_chainage_m]))
            _, v_r, _ = sol.line_profile(k_line, x_r)
            notes = [f"{len(ln.bond_chainage_m)} bond(s) of {e.bond_resistance_ohm:g} ohm", f"ribbon series impedance {ln.line.z_ohm_per_m * 1e3:.4g} ohm/km, pipe-ribbon mutual {ln.line.z_mutual_ohm_per_m * 1e3:.4g} ohm/km"]
            if not e.mutual_coupling:
                notes.append("pipe-ribbon mutual impedance switched off (diagnostic)")
            out.append(
                mit.MitigationElementResult(
                    e.name, "ribbon", "coupled", ln.current_to_earth_a, start_m=e.start_m, end_m=e.end_m,
                    resistance_ohm=1.0 / (e.conductance_s_per_m * e.length_m), conductance_s_per_m=e.conductance_s_per_m,
                    conductance_source=e.conductance_source, ribbon_x_m=x_r, ribbon_v=v_r,
                    bond_chainage_m=ln.bond_chainage_m, bond_currents_a=ln.bond_currents_a,
                    current_to_earth_gross_a=float(np.sum(np.abs(ln.segment_start_currents - ln.segment_end_currents))), notes=notes,
                )
            )
    return out
