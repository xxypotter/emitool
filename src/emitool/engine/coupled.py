"""Coupled conductive fault case (Phase 9b item C, ``analysis.coupling = "coupled"``).

One linear system holds the pipe as a transmission line, the faulted footing, the mitigation
electrodes and the appurtenance grounds as leaking elements of a method-of-moments model, and the
earth potential that couples them. The superposition of ``engine.combined`` is solved alongside
and reported beside the coupled values.

Unknowns: the metal node potentials V (pipe nodes of the nodal network, the footing, every rod
electrode behind a resistance) and the leakage current I_j of every element segment (pipe pieces,
footing segments, ribbon segments, rod segments). The earth potential averaged over segment i is
``phi_i = sum_j P_ij I_j`` with P the Galerkin potential-coefficient matrix of all segments
through the soil Green's function of the case (``galerkin_potential_matrix``: the fill of
``mom.potential_matrix``, uniform or two-layer image series or the N-layer kernel with its compiled
path, with two changes that make the raw matrix symmetric to 1e-6 entrywise, so it is used as it
comes, not symmetrised). First the kernel: within one body (the footing group, the pipe, one
ribbon, one rod) the thin-wire regularisation with the segment radius stands, as in the grounding
module; between two bodies the potential is taken axis to axis, since the circumferential mean of
the potential of an outside source over a conductor's surface equals its value on the axis and
the outside potential of a uniformly leaking cylinder equals that of its axis line (mean value
property of harmonic functions), which is a symmetric kernel, whereas regularising with the source
radius is 3 % asymmetric between the 0.43 m pipe and a ribbon 1 m away. Second the testing rule:
the observation segment is cut into sub-intervals of at most ``GALERKIN_REFINE`` times the
distance to the nearest singularity of the integrand (the closest approach of the source axis,
with the regularising radius within a body) and Gauss-Legendre is applied per sub-interval, so a
5 m pipe piece facing a 0.5 m rod segment 1.5 m away is tested with 7 sub-intervals instead of
one (the plain rule is 3e-4 asymmetric there). Pairs of equal parallel segments are symmetric by
construction of the plain rule (the same one-dimensional convolution in both directions) and keep
it, and the footing's own block keeps the plain fill exactly, so the footing-alone solve of the
superposition and the coupled solve share it. The pipe segments carry the coating's outer radius
as their thin-wire radius.

Pipe pieces (uniform transmission line, ``tl``): the coating's conductance ``G`` (the real part of
``pul.coating_admittance`` at the case frequency) leaks to the local earth potential while its
capacitance stays referenced to remote earth, as in the inductive solve, so with
``Y = G + j omega C`` and ``c = G / Y`` the shunt current density is ``Y V - G phi_k =
Y (V - c phi_k)``. A piece carrying a continuously bonded ribbon also sheds the ribbon's leakage
``sum_j I_j`` uniformly along its length. With ``V' = V - c phi_k + r_k``, ``r_k = sum_j I_j /
(Y L)``, the telegrapher's equations keep their standard form, so the exact pi equivalent of the
piece applies to ``V'`` at both ends. It is stamped in hybrid form (``_hybrid_pi``): node
potentials plus the series branch current ``I_t`` of every piece, with ``S = tanh(gamma l / 2) /
Z0`` the end shunt admittance, ``Z_ser = Z0 sinh(gamma l)`` the series branch impedance and
``E_th = E sinh(gamma l) / gamma`` its Thevenin EMF::

    S V1' + I_t = 0,   S V2' - I_t = 0,   V1 - V2 - Z_ser I_t = -E_th      (plus the other branches)
    int Y V' dx = S (V1' + V2')                          (total transformed shunt current)
    I_leak,k   = int G (V - phi_k) dx = (G/Y) S (V1' + V2') - G L (1 - c) phi_k - G L r_k
    V_mean,k   = int V dx / L = S (V1' + V2') / (Y L) + c phi_k - r_k
    I1         = S V1' + I_t                             (terminal current at the piece start)

The hybrid form keeps the series current out of the nodal cancellation ``y11 V1 + y12 V2`` (terms
of size ``V / (Z l)``), which for a nearly short-circuited pipe would cost 1e-7 A per node in the
current balance; what remains is the roundoff of the shunt current ``G L (V - phi)`` when ``G L``
is huge (the bare-pipe test). In the short-piece limit the relations reduce to ``I_leak,k = G L
(V_mean - phi_k)`` and the half-and-half split of the ribbon current onto the two nodes.

Bare elements are equipotential with their metal: footing segments ``phi_j = V_footing`` with
``sum_j I_j = I_inj``; a distributed ribbon's segments ``phi_j = V_mean,k`` of the pipe piece they
run beside (continuous bonding, series impedance neglected as in the inductive model, which is why
the Sunde conductance is not used here); a rod electrode ``phi_j = V_e`` with its node tied to the
pipe node through the device or lead resistance (merged when that resistance is 0). Decouplers and
appurtenances without electrode geometry stay shunts to remote earth. Rows are equilibrated and
the dense system solved directly.

Checks (tests/unit/test_coupled.py): an insulated pipe returns the superposition to 1e-9; a bare
pipe at a frequency where its series impedance vanishes equals an independent two-electrode MoM
solve to 1e-6; the injected current equals the sum of all leakage currents plus the pipe system's
currents to remote earth to 1e-12; a bonded ribbon beside the footing collects current and lowers
the coating stress; appurtenance limits. The raw matrix is symmetric entrywise to 1e-6
(reciprocity; every pair outside the footing block to 1e-7), the footing block equal to the
grounding module's.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from emitool.engine import combined
from emitool.engine.combined import AppurtenanceResult, CombinedResult
from emitool.engine.geometry import Polyline
from emitool.engine.grounding import greens, mom
from emitool.engine.lines import lef, network, pul, tl
from emitool.engine.lines import mitigation as mit

_TOL = 1e-9
KIND_CODES = {"footing": 0, "pipe": 1, "ribbon": 2, "rod": 3}
GALERKIN_REFINE = 0.5  # testing sub-interval length over the distance to the nearest singularity (module notes)


@dataclass(frozen=True, eq=False)
class RibbonConductiveResult:
    """Conductive duty of a distributed ribbon in the coupled solve: ``current_to_earth_a`` the
    net phasor current from the ribbon metal into the soil (negative real part where the ribbon
    collects current from the footing's field), ``current_gross_a`` the sum of the segment
    magnitudes."""

    name: str
    model: str
    start_m: float
    end_m: float
    current_to_earth_a: complex
    current_gross_a: float
    n_segments: int
    resistance_ohm_inductive: float | None = None

    def summary(self) -> dict:
        return {
            "name": self.name,
            "model": self.model,
            "start_m": self.start_m,
            "end_m": self.end_m,
            "n_segments": self.n_segments,
            "current_to_earth_a": {"magnitude": float(abs(self.current_to_earth_a)), "angle_deg": float(np.degrees(np.angle(self.current_to_earth_a)))},
            "current_gross_a": self.current_gross_a,
            "resistance_ohm_inductive": self.resistance_ohm_inductive,
        }


@dataclass(frozen=True, eq=False)
class CoupledResult:
    superposition: CombinedResult
    profile_x_m: np.ndarray
    profile_v: np.ndarray
    profile_i: np.ndarray
    earth_potential_v: np.ndarray
    surface_potential_v: np.ndarray
    coating_stress_v: np.ndarray
    touch_v: np.ndarray
    earth_current_a: complex
    footing_potential_v: complex
    segmentation: mom.Segmentation
    soil: object
    element_kind: np.ndarray
    element_code: np.ndarray
    leakage_a: np.ndarray
    potential_matrix: np.ndarray
    pipe_piece_start_m: np.ndarray
    pipe_piece_end_m: np.ndarray
    pipe_leakage_a: np.ndarray
    pipe_capacitive_a: np.ndarray
    ribbons: list[RibbonConductiveResult]
    appurtenances: list[AppurtenanceResult]
    decouplers: list[dict]
    current_balance: dict
    n_unknowns: int
    timing: dict
    pipe_segment_m: float
    kernel_backend: str = "numpy"
    notes: list[str] = field(default_factory=list)

    @property
    def coupling(self) -> str:
        return "coupled"

    @property
    def lef(self) -> lef.LefResult:
        return self.superposition.lef

    @property
    def grounding(self) -> mom.GroundingSolution:
        return self.superposition.grounding

    @property
    def nearest_chainage_m(self) -> float:
        return self.superposition.nearest_chainage_m

    @property
    def gpr_v(self) -> float:
        return float(abs(self.footing_potential_v))

    @property
    def footing_resistance_ohm(self) -> float:
        """|V_footing / I_inj| with the pipe system in the field (the footing-alone value is
        ``grounding.resistance_ohm``)."""
        return float(abs(self.footing_potential_v / self.earth_current_a)) if self.earth_current_a != 0 else float("nan")

    @property
    def coating_stress_max_v(self) -> float:
        return float(np.max(self.coating_stress_v))

    @property
    def coating_stress_max_chainage_m(self) -> float:
        return float(self.profile_x_m[int(np.argmax(self.coating_stress_v))])

    @property
    def touch_max_v(self) -> float:
        return float(np.max(self.touch_v))

    @property
    def touch_appurtenance_max_v(self) -> float | None:
        return max((a.touch_v for a in self.appurtenances), default=None)

    def summary(self) -> dict:
        sup = self.superposition
        g = sup.grounding.summary()
        g["gpr_v"] = sup.gpr_v
        g["injection_a"] = float(abs(self.earth_current_a))
        leak = self.pipe_leakage_a
        length = self.pipe_piece_end_m - self.pipe_piece_start_m
        counts = {k: int(np.sum(self.element_code == v)) for k, v in KIND_CODES.items()}
        return {
            "coupling": self.coupling,
            "inductive": sup.lef.summary(),
            "grounding": g,
            "superposition": {
                "coating_stress_max_v": sup.coating_stress_max_v,
                "coating_stress_max_chainage_m": sup.coating_stress_max_chainage_m,
                "touch_max_v": sup.touch_max_v,
                "touch_appurtenance_max_v": sup.touch_appurtenance_max_v,
                "earth_potential_max_v": float(np.max(np.abs(sup.earth_potential_v))),
                "gpr_v": sup.gpr_v,
                "inductive_v_max_v": sup.lef.v_max,
            },
            "earth_current_a": float(abs(self.earth_current_a)),
            "earth_current_angle_deg": float(np.degrees(np.angle(self.earth_current_a))),
            "coating_stress_max_v": self.coating_stress_max_v,
            "coating_stress_max_chainage_m": self.coating_stress_max_chainage_m,
            "touch_max_v": self.touch_max_v,
            "touch_appurtenance_max_v": self.touch_appurtenance_max_v,
            "earth_potential_max_v": float(np.max(np.abs(self.earth_potential_v))),
            "pipe_v_max_v": float(np.max(np.abs(self.profile_v))),
            "gpr_v": self.gpr_v,
            "footing_resistance_ohm": self.footing_resistance_ohm,
            "nearest_chainage_m": self.nearest_chainage_m,
            "pipe_leakage": {
                "start_m": [float(v) for v in self.pipe_piece_start_m],
                "end_m": [float(v) for v in self.pipe_piece_end_m],
                "leakage_a": [float(v) for v in np.abs(leak)],
                "leakage_angle_deg": [float(v) for v in np.degrees(np.angle(leak))],
                "density_a_per_m": [float(v) for v in np.abs(leak) / length],
                "total_a": {"magnitude": float(abs(np.sum(leak))), "angle_deg": float(np.degrees(np.angle(np.sum(leak))))},
                "gross_a": float(np.sum(np.abs(leak))),
                "capacitive_total_a": float(abs(np.sum(self.pipe_capacitive_a))),
                "density_max_a_per_m": float(np.max(np.abs(leak) / length)) if leak.size else 0.0,
            },
            "ribbons": [r.summary() for r in self.ribbons],
            "decouplers": list(self.decouplers),
            "appurtenances": [a.summary() for a in self.appurtenances],
            "current_balance": {k: (float(abs(v)) if isinstance(v, complex) else v) for k, v in self.current_balance.items()},
            "n_unknowns": self.n_unknowns,
            "n_segments": counts,
            "pipe_segment_m": self.pipe_segment_m,
            "timing": dict(self.timing),
            "kernel_backend": self.kernel_backend,
            "notes": list(self.notes),
        }


# --------------------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------------------
def _interface_crossings(pipe: Polyline, interfaces: np.ndarray) -> list[float]:
    """Chainages where the pipe centre line crosses a layer interface (so that every pipe piece
    lies within one layer, the assumption of the N-layer kernel)."""
    pts, ch = pipe.points_m, pipe.chainage_m
    out: list[float] = []
    for d in np.atleast_1d(interfaces):
        z = -float(d)
        for k in range(pts.shape[0] - 1):
            z0, z1 = pts[k, 2], pts[k + 1, 2]
            if (z0 - z) * (z1 - z) < 0.0:
                t = (z - z0) / (z1 - z0)
                out.append(float(ch[k] + t * (ch[k + 1] - ch[k])))
    return out


def _ribbon_segment(pipe: Polyline, start_m: float, end_m: float, ribbon: mit.DistributedRibbon) -> tuple[np.ndarray, np.ndarray]:
    """End points of the ribbon segment running beside the pipe piece [start_m, end_m]."""
    _, left = mit.pipe_point_and_left_normal(pipe, 0.5 * (start_m + end_m))
    a = lef._interp_xyz(pipe, np.array([start_m]))[0] + ribbon.offset_m * left
    b = lef._interp_xyz(pipe, np.array([end_m]))[0] + ribbon.offset_m * left
    a[2] = b[2] = -ribbon.depth_m
    return a, b


def _concat_segmentation(parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]], node_tol: float = 1e-6) -> mom.Segmentation:
    """One ``Segmentation`` from (a, b, radius, group) blocks; node ids by coordinate rounding."""
    a = np.vstack([p[0] for p in parts])
    b = np.vstack([p[1] for p in parts])
    radius = np.concatenate([p[2] for p in parts])
    group = np.concatenate([np.full(p[0].shape[0], p[3], dtype=int) for p in parts])
    nodes: list[np.ndarray] = []
    registry: dict[tuple[int, int, int], int] = {}

    def node_id(p: np.ndarray) -> int:
        key = tuple(int(np.round(v / node_tol)) for v in p)
        if key not in registry:
            registry[key] = len(nodes)
            nodes.append(p.copy())
        return registry[key]

    na = np.array([node_id(p) for p in a], dtype=int)
    nb = np.array([node_id(p) for p in b], dtype=int)
    return mom.Segmentation(a=a, b=b, radius=radius, electrode=group, node_a=na, node_b=nb, nodes=np.array(nodes))


def _node_at(nodes: list[network.Node], x: float) -> int:
    for q, nd in enumerate(nodes):
        if abs(nd.chainage_m - x) <= _TOL:
            return q
    raise KeyError(f"no pipe node at chainage {x:g} m")


def _hybrid_pi(s: tl.Segment) -> tuple[complex, complex, complex]:
    """(S, Z_ser, E_th) of the exact pi equivalent of a uniform piece for the hybrid stamp: end
    shunt admittance ``S = tanh(gamma l / 2) / Z0``, series branch impedance ``Z_ser = Z0 sinh(gamma
    l)`` and the Thevenin EMF of the series branch ``E_th = E sinh(gamma l) / gamma`` (``E l`` for a
    short piece), from the same ``tl.propagation`` as the nodal stamp."""
    gamma, z0 = pul.propagation(s.z_ohm_per_m, s.y_s_per_m)
    gl = gamma * s.length_m
    s_sum = np.tanh(0.5 * gl) / z0
    z_ser = z0 * np.sinh(gl)
    e_th = s.e_v_per_m * np.sinh(gl) / gamma
    return complex(s_sum), complex(z_ser), complex(e_th)


def _line_potential_rows(soil, obs: np.ndarray, seg: mom.Segmentation, chunk: int = 256) -> np.ndarray:
    out = np.empty((obs.shape[0], seg.n))
    for k in range(0, obs.shape[0], chunk):
        out[k : k + chunk] = soil.line_potential(obs[k : k + chunk], seg.a, seg.b, seg.radius)
    return out


def segment_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(n, n) closest distance between the axes of the segments ``a[i] -> b[i]`` and
    ``a[j] -> b[j]`` (Ericson, Real-Time Collision Detection, 5.1.9: the unconstrained minimum
    clamped to both segments; parallel pairs start from s = 0)."""
    d1 = (b - a)[:, None, :]
    d2 = (b - a)[None, :, :]
    r = a[:, None, :] - a[None, :, :]
    aa = np.sum(d1 * d1, axis=2)
    e = np.sum(d2 * d2, axis=2)
    f = np.sum(d2 * r, axis=2)
    c = np.sum(d1 * r, axis=2)
    bb = np.sum(d1 * d2, axis=2)
    denom = aa * e - bb * bb
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(denom > 0.0, np.clip((bb * f - c * e) / np.where(denom > 0.0, denom, 1.0), 0.0, 1.0), 0.0)
        t = (bb * s + f) / e
        s = np.where(t < 0.0, np.clip(-c / aa, 0.0, 1.0), np.where(t > 1.0, np.clip((bb - c) / aa, 0.0, 1.0), s))
    t = np.clip(t, 0.0, 1.0)
    c1 = a[:, None, :] + s[..., None] * d1
    c2 = a[None, :, :] + t[..., None] * d2
    return np.linalg.norm(c1 - c2, axis=2)


def galerkin_potential_matrix(seg: mom.Segmentation, soil, n_gauss: int, body: np.ndarray, plain: np.ndarray | None = None, refine: float = GALERKIN_REFINE) -> np.ndarray:
    """Galerkin potential-coefficient matrix of the coupled system (module notes): the fill of
    ``mom.potential_matrix`` (exact self term), the axis-to-axis kernel between segments of
    different ``body`` ids, and a composite Gauss-Legendre testing rule whose sub-intervals are at
    most ``refine`` times the distance from the observation segment to the nearest singularity of
    the integrand (the closest approach of the source axis, regularised with the source radius
    within a body, floored at the larger radius across bodies). Pairs of equal parallel segments
    keep the plain rule (symmetric by construction), as does the block of the segments flagged in
    ``plain`` (the footing group, shared with the footing-alone solve). The matrix is returned raw;
    its entrywise asymmetry is below 1e-6 (tests/unit/test_coupled.py)."""
    n = seg.n
    body = np.asarray(body, dtype=int)
    same = body[:, None] == body[None, :]
    radius = np.asarray(seg.radius, dtype=float)
    length = seg.length
    xi, wq = mom._gauss01(n_gauss)
    p = mom.potential_matrix(seg, soil, n_gauss)
    if not np.all(same):
        pts = seg.a[:, None, :] + xi[None, :, None] * (seg.b - seg.a)[:, None, :]
        cross = np.zeros((n, n))
        for k in range(n_gauss):
            cross += wq[k] * soil.line_potential(pts[:, k, :], seg.a, seg.b, np.zeros(n))
        p = np.where(same, p, cross)
    dist = segment_distance(seg.a, seg.b)
    a_i, a_j = radius[:, None], radius[None, :]
    scale = np.where(same, np.sqrt(dist * dist + a_j * a_j), np.maximum(dist, np.maximum(a_i, a_j)))
    m = np.ceil(length[:, None] / (refine * scale)).astype(int)
    u = seg.direction
    parallel = np.abs(u @ u.T) > 1.0 - 1e-12
    equal = np.abs(length[:, None] - length[None, :]) <= 1e-9 * np.maximum(length[:, None], length[None, :])
    skip = (parallel & equal) | np.eye(n, dtype=bool)
    if plain is not None:
        plain = np.asarray(plain, dtype=bool)
        skip |= plain[:, None] & plain[None, :]
    need = (m > 1) & ~skip
    for i in np.flatnonzero(need.any(axis=1)):
        js = np.flatnonzero(need[i])
        mi = int(m[i, js].max())
        t = ((np.arange(mi)[:, None] + xi[None, :]) / mi).ravel()
        w = np.tile(wq, mi) / mi
        obs = seg.a[i][None, :] + t[:, None] * (seg.b[i] - seg.a[i])[None, :]
        rad = np.where(same[i, js], radius[js], 0.0)
        p[i, js] = w @ soil.line_potential(obs, seg.a[js], seg.b[js], rad)
    return p


def potential_matrix_asymmetry(p: np.ndarray) -> float:
    """Largest off-diagonal |P_ij - P_ji| / |P_ij| (relative to the entry itself, not to max |P|)."""
    off = ~np.eye(p.shape[0], dtype=bool)
    return float(np.max(np.abs(p - p.T)[off] / np.maximum(np.abs(p)[off], 1e-300))) if p.shape[0] > 1 else 0.0


# --------------------------------------------------------------------------------------
# The coupled solve
# --------------------------------------------------------------------------------------
def coupled_fault(eng, inductive_scale: float = 1.0, earth_current_scale: float = 1.0, pipe_segment_m: float | None = None) -> CoupledResult:
    """Solve the coupled conductive fault case of ``eng`` (module notes). The superposition of
    ``combined.combined_fault`` is solved first and carried in the result; its LEF sections (driving
    EMF per ROW section, per-unit-length parameters) feed the pipe pieces here."""
    t_start = time.perf_counter()
    sup = combined.combined_fault(eng, inductive_scale, earth_current_scale)
    pipe, _energized, electrodes, apps, _rho_line, _spacing = combined.case_parts(eng)
    mitigation = list(eng.extras.get("mitigation", ()) or ())
    for e in mitigation:
        if isinstance(e, mit.CoupledRibbon):
            raise ValueError(f"ribbon {e.name!r}: the coupled conductive solve takes ribbons with model = 'distributed' (a bare wire in the earth potential field, continuously bonded); a coupled-model ribbon is not supported there, use model = 'distributed' or analysis.coupling = 'superposition'")
        if isinstance(e, mit.DistributedRibbon) and not e.has_position:
            raise ValueError(f"ribbon {e.name!r}: the coupled conductive solve needs the ribbon position radius_m, depth_m and offset_m (the ribbon is a bare wire in the earth potential field); give them in [[mitigation]] or set analysis.coupling = 'superposition'")
    ribbons = [e for e in mitigation if isinstance(e, mit.DistributedRibbon)]
    decouplers = [e for e in mitigation if isinstance(e, mit.Decoupler)]
    piece_len = float(pipe_segment_m if pipe_segment_m is not None else eng.extras.get("pipe_segment_m", 5.0))
    if piece_len <= 0.0:
        raise ValueError("pipe_segment_m must be > 0")
    res = sup.lef
    params = res.pul
    i_inj = complex(sup.earth_current_a)
    omega_c = params.y_s_per_m - params.g_s_per_m  # j omega C per metre
    g_c = float(params.g_s_per_m)
    y_c = complex(params.y_s_per_m)
    c_ref = g_c / y_c
    notes = list(sup.notes)
    notes = [n for n in notes if not n.startswith("superposition:")]

    # ---- pipe pieces: sections with their EMF, cut at every element and by the piece length
    segments = [tl.Segment(r.section.length_m, params.z_ohm_per_m, y_c, inductive_scale * r.e_v_per_m, r.section.start_m, f"{r.section.start_m:.1f}-{r.section.end_m:.1f}") for r in res.sections]
    start, end, grounds, joints = lef.pipe_terminations(pipe, eng.terminations)
    length = pipe.geometry.length_m
    for d in decouplers:
        if d.electrode is None:
            grounds.append((float(d.chainage_m), float(d.resistance_ohm)))
    for a in apps:
        if a.electrode is None and a.resistance_ohm is not None:
            grounds.append((float(a.chainage_m), float(a.resistance_ohm)))
    interfaces = mom._interfaces(eng.soil)
    breakpoints = [g for g, _ in grounds] + joints + [d.chainage_m for d in decouplers] + [a.chainage_m for a in apps]
    for r in ribbons:
        breakpoints += [r.start_m, r.end_m]
    breakpoints += _interface_crossings(pipe.geometry, interfaces)
    breakpoints += np.arange(0.0, length, piece_len).tolist()[1:]
    subs = network._subdivide(segments, breakpoints, eng.extras["max_gamma_length"])
    network._check_joints(joints, subs[-1].end_m)
    nodes, seg_start, seg_end = network._build_nodes(subs, joints)
    network._apply_shunts(nodes, start, end, grounds, joints)
    n_pipe_nodes = len(nodes)
    n_pieces = len(subs)
    piece_start = np.array([s.start_m for s in subs])
    piece_end = np.array([s.end_m for s in subs])
    radius_pipe = pipe.radius_m + pipe.coating.thickness_m
    a_pipe = lef._interp_xyz(pipe.geometry, piece_start)
    b_pipe = lef._interp_xyz(pipe.geometry, piece_end)

    # ---- leaking elements: footing group, pipe pieces, ribbon segments, rods
    max_seg = float(eng.extras["max_segment_m"])
    rod_seg = min(max_seg, 0.5)
    n_gauss = int(eng.extras["gauss_points"])
    el = [mom.Electrode(c.name, c.geometry, c.radius_m, c.material.sigma_c_s_per_m, c.material.mu_r) for c in electrodes]
    seg_f = mom.segment_electrodes(el, max_seg, split_depths=interfaces, junction_tol_m=eng.extras.get("junction_tol_m", 0.0), connect_crossings=eng.extras.get("connect_crossings", True))
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = [(seg_f.a, seg_f.b, seg_f.radius, KIND_CODES["footing"])]
    kinds: list[str] = ["footing"] * seg_f.n
    bodies: list[int] = [0] * seg_f.n  # body id per segment for the kernel choice (footing group 0, pipe 1, then each ribbon and rod)
    parts.append((a_pipe, b_pipe, np.full(n_pieces, radius_pipe), KIND_CODES["pipe"]))
    kinds += ["pipe"] * n_pieces
    bodies += [1] * n_pieces
    n_bodies = 2
    row = seg_f.n + n_pieces
    pipe_rows = np.arange(seg_f.n, seg_f.n + n_pieces)
    ribbon_rows: dict[str, list[int]] = {}
    piece_ribbon: dict[int, list[int]] = {}
    for r in ribbons:
        a_r, b_r = [], []
        rows_r = []
        for k, s in enumerate(subs):
            if s.start_m < r.start_m - _TOL or s.end_m > r.end_m + _TOL:
                continue
            a, b = _ribbon_segment(pipe.geometry, s.start_m, s.end_m, r)
            a_r.append(a)
            b_r.append(b)
            rows_r.append(row)
            piece_ribbon.setdefault(k, []).append(row)
            row += 1
        if not rows_r:
            raise ValueError(f"ribbon {r.name!r}: no pipe piece lies inside [{r.start_m:g}, {r.end_m:g}] m")
        parts.append((np.array(a_r), np.array(b_r), np.full(len(rows_r), float(r.radius_m)), KIND_CODES["ribbon"]))
        kinds += [f"ribbon:{r.name}"] * len(rows_r)
        bodies += [n_bodies] * len(rows_r)
        n_bodies += 1
        ribbon_rows[r.name] = rows_r
    rods: list[tuple[str, str, float, float | None, list[int]]] = []  # (label, kind, chainage, R_series or None, rows)
    for d in decouplers:
        if d.electrode is None:
            continue
        s_d = mom.segment_electrodes([mom.Electrode(d.name, d.electrode, d.electrode_radius_m)], rod_seg, split_depths=interfaces)
        rows_d = list(range(row, row + s_d.n))
        row += s_d.n
        parts.append((s_d.a, s_d.b, s_d.radius, KIND_CODES["rod"]))
        kinds += [f"decoupler:{d.name}"] * s_d.n
        bodies += [n_bodies] * s_d.n
        n_bodies += 1
        rods.append((d.name, "decoupler", float(d.chainage_m), float(d.device_resistance_ohm or 0.0), rows_d))
    for a in apps:
        if a.electrode is None:
            continue
        s_a = mom.segment_electrodes([mom.Electrode(a.name, a.electrode, a.electrode_radius_m)], rod_seg, split_depths=interfaces)
        rows_a = list(range(row, row + s_a.n))
        row += s_a.n
        parts.append((s_a.a, s_a.b, s_a.radius, KIND_CODES["rod"]))
        kinds += [f"rod:{a.name}"] * s_a.n
        bodies += [n_bodies] * s_a.n
        n_bodies += 1
        rods.append((a.name, "appurtenance", float(a.chainage_m), float(a.resistance_ohm or 0.0), rows_a))
    seg = _concat_segmentation(parts)
    n_seg = seg.n
    assert n_seg == row == len(kinds) == len(bodies)
    soil = mom._soil_for(seg, eng.soil, 1e-9)
    mom._check_burial(seg, soil)
    t_p = time.perf_counter()
    body = np.array(bodies, dtype=int)
    p_mat = galerkin_potential_matrix(seg, soil, n_gauss, body, plain=(body == 0))  # raw, symmetric to 1e-6 entrywise (module notes)
    p_asymmetry = potential_matrix_asymmetry(p_mat)
    t_p = time.perf_counter() - t_p

    # ---- unknown numbering: pipe nodes, footing node, rod nodes behind a resistance, then the
    # series branch current of every pipe piece, then the leakage currents
    v_foot = n_pipe_nodes
    n_v = n_pipe_nodes + 1
    rod_nodes: list[int] = []  # node index per rod (pipe node when merged)
    rod_pipe_node: list[int] = []
    for _name, _kind, x_r, r_series, _rows in rods:
        p_node = _node_at(nodes, x_r)
        rod_pipe_node.append(p_node)
        if r_series > 0.0:
            rod_nodes.append(n_v)
            n_v += 1
        else:
            rod_nodes.append(p_node)
    i_ser = n_v + np.arange(n_pieces)  # unknown index of the series branch current of piece k
    n_v_ser = n_v + n_pieces
    n = n_v_ser + n_seg
    amat = np.zeros((n, n), dtype=complex)
    rhs = np.zeros(n, dtype=complex)
    i_of = n_v_ser + np.arange(n_seg)  # unknown index of segment leakage j

    t_a = time.perf_counter()
    # pipe pieces: hybrid stamp of the exact pi equivalent (module notes), S the end shunt
    # admittance, Z_ser the series branch impedance, I_t the series branch current (EMF included)
    for k, s in enumerate(subs):
        s_sum, z_ser, e_th = _hybrid_pi(s)
        a_n, b_n = int(seg_start[k]), int(seg_end[k])
        pk = int(pipe_rows[k])
        t_k = int(i_ser[k])
        rib = piece_ribbon.get(k, [])
        yl = y_c * s.length_m
        amat[a_n, a_n] += s_sum
        amat[a_n, t_k] += 1.0
        amat[b_n, b_n] += s_sum
        amat[b_n, t_k] += -1.0
        amat[t_k, a_n] += 1.0
        amat[t_k, b_n] += -1.0
        amat[t_k, t_k] += -z_ser
        rhs[t_k] += -e_th
        phi_row = p_mat[pk]  # phi_k = phi_row @ I
        amat[a_n, i_of] += -c_ref * s_sum * phi_row
        amat[b_n, i_of] += -c_ref * s_sum * phi_row
        for j in rib:
            amat[a_n, i_of[j]] += s_sum / yl
            amat[b_n, i_of[j]] += s_sum / yl
        # leakage row of the piece
        r_k = i_of[pk]
        gy = g_c / y_c
        amat[r_k, r_k] += 1.0
        amat[r_k, a_n] += -gy * s_sum
        amat[r_k, b_n] += -gy * s_sum
        amat[r_k, i_of] += (2.0 * c_ref * gy * s_sum + g_c * s.length_m * (1.0 - c_ref)) * phi_row
        for j in rib:
            amat[r_k, i_of[j]] += -2.0 * gy * s_sum / yl + gy
        # ribbon rows: phi_j = mean pipe potential of the piece
        for j in rib:
            r_j = i_of[j]
            amat[r_j, i_of] += p_mat[j]
            amat[r_j, i_of] += (2.0 * c_ref * s_sum / yl - c_ref) * phi_row
            amat[r_j, a_n] += -s_sum / yl
            amat[r_j, b_n] += -s_sum / yl
            for j2 in rib:
                amat[r_j, i_of[j2]] += (1.0 - 2.0 * s_sum / yl) / yl
    # pipe shunts to remote earth (terminations, resistive decouplers, lumped appurtenance grounds)
    for q, nd in enumerate(nodes):
        if nd.shunt_admittance != 0:
            amat[q, q] += nd.shunt_admittance
    # footing: equipotential, injected
    foot_rows = np.arange(seg_f.n)
    amat[v_foot, i_of[foot_rows]] = 1.0
    rhs[v_foot] = i_inj
    for j in foot_rows:
        amat[i_of[j], i_of] += p_mat[j]
        amat[i_of[j], v_foot] += -1.0
    # rods: equipotential at their node, tied to the pipe node through the series resistance
    for (_name, _kind, _x, r_series, rows_r), v_e, p_node in zip(rods, rod_nodes, rod_pipe_node, strict=True):
        for j in rows_r:
            amat[i_of[j], i_of] += p_mat[j]
            amat[i_of[j], v_e] += -1.0
            amat[v_e, i_of[j]] += 1.0
        if r_series > 0.0:
            g = 1.0 / r_series
            amat[v_e, v_e] += g
            amat[v_e, p_node] += -g
            amat[p_node, p_node] += g
            amat[p_node, v_e] += -g
    # row equilibration and the solve
    scale = np.max(np.abs(amat), axis=1)
    scale[scale == 0.0] = 1.0
    t_a = time.perf_counter() - t_a
    t_s = time.perf_counter()
    x = np.linalg.solve(amat / scale[:, None], rhs / scale)
    t_s = time.perf_counter() - t_s
    v = x[:n_v]
    i_t = x[n_v:n_v_ser]
    i_leak = x[n_v_ser:]

    # ---- pipe post-processing: transformed node potentials, terminal currents, profile
    phi_pipe = p_mat[pipe_rows] @ i_leak
    r_piece = np.zeros(n_pieces, dtype=complex)
    for k, rows_k in piece_ribbon.items():
        r_piece[k] = np.sum(i_leak[rows_k]) / (y_c * subs[k].length_m)
    v1t = np.empty(n_pieces, dtype=complex)
    v2t = np.empty(n_pieces, dtype=complex)
    i1 = np.empty(n_pieces, dtype=complex)
    i_cap = np.empty(n_pieces, dtype=complex)
    for k, s in enumerate(subs):
        shift = c_ref * phi_pipe[k] - r_piece[k]
        v1t[k] = v[seg_start[k]] - shift
        v2t[k] = v[seg_end[k]] - shift
        s_sum, _z_ser, _e_th = _hybrid_pi(s)
        i1[k] = s_sum * v1t[k] + i_t[k]  # terminal current in +x at the piece start: end shunt plus series branch
        i_cap[k] = (omega_c / y_c) * s_sum * (v1t[k] + v2t[k]) + omega_c * s.length_m * shift
    xs = res.profile_x_m
    ends = piece_end
    v_prof = np.empty(xs.size, dtype=complex)
    i_prof = np.empty(xs.size, dtype=complex)
    for q, xq in enumerate(np.clip(xs, 0.0, length)):
        k = int(np.searchsorted(ends, xq, side="left"))
        k = min(max(k, 0), n_pieces - 1)
        if xq < piece_start[k]:
            k = max(k - 1, 0)
        vv, ii = tl.profile(subs[k], v1t[k], i1[k], xq - piece_start[k])
        v_prof[q] = vv[0] + c_ref * phi_pipe[k] - r_piece[k]
        i_prof[q] = ii[0]
    # earth potential at the pipe depth and at grade along the profile, and at the appurtenances
    xyz = res.profile_xyz_m
    at_grade = xyz.copy()
    at_grade[:, 2] = 0.0
    app_grade = lef._interp_xyz(pipe.geometry, np.array([a.chainage_m for a in apps])) if apps else np.zeros((0, 3))
    if apps:
        app_grade[:, 2] = 0.0
    obs = np.vstack([xyz, at_grade, app_grade])
    phi_all = _line_potential_rows(soil, obs, seg) @ i_leak
    phi_depth = phi_all[: xs.size]
    phi_grade = phi_all[xs.size : 2 * xs.size]
    phi_app = phi_all[2 * xs.size :]
    coating = np.abs(v_prof - phi_depth)
    touch = np.abs(v_prof - phi_grade)

    # ---- elements
    ribbon_results = []
    for r in ribbons:
        rows_r = ribbon_rows[r.name]
        cur = i_leak[rows_r]
        ribbon_results.append(RibbonConductiveResult(r.name, r.model, r.start_m, r.end_m, complex(np.sum(cur)), float(np.sum(np.abs(cur))), len(rows_r), 1.0 / (r.conductance_s_per_m * r.length_m) if r.conductance_s_per_m > 0.0 else None))
    rod_by_name = {(kind, name): (v_e, p_node, rows_r, r_series) for (name, kind, _x, r_series, rows_r), v_e, p_node in zip(rods, rod_nodes, rod_pipe_node, strict=True)}
    dec_rows = []
    for d in decouplers:
        p_node = _node_at(nodes, float(d.chainage_m))
        if d.electrode is None:
            cur = v[p_node] / d.resistance_ohm
            dec_rows.append({"name": d.name, "chainage_m": float(d.chainage_m), "ground": "lumped", "resistance_ohm": float(d.resistance_ohm), "current_a": float(abs(cur)), "current_angle_deg": float(np.degrees(np.angle(cur)))})
        else:
            v_e, _p, rows_r, r_series = rod_by_name[("decoupler", d.name)]
            cur = np.sum(i_leak[rows_r])
            dec_rows.append({"name": d.name, "chainage_m": float(d.chainage_m), "ground": "electrode", "resistance_ohm": float(d.resistance_ohm), "device_resistance_ohm": r_series, "electrode_resistance_ohm": d.electrode_resistance_ohm, "current_a": float(abs(cur)), "current_angle_deg": float(np.degrees(np.angle(cur))), "v_electrode_v": float(abs(v[v_e]))})
    app_results = []
    for q, a in enumerate(apps):
        p_node = _node_at(nodes, float(a.chainage_m))
        v_app = complex(v[p_node])
        if a.electrode is not None:
            v_e, _p, rows_r, r_series = rod_by_name[("appurtenance", a.name)]
            i_app = complex(np.sum(i_leak[rows_r]))
            v_el = complex(v[v_e])
            ground = "electrode"
        elif a.resistance_ohm is not None:
            i_app = v_app / float(a.resistance_ohm)
            v_el = None
            ground = "lumped"
        else:
            i_app = 0j
            v_el = None
            ground = "none"
        touch_app = float(abs(v_app - phi_app[q]))
        touch_sup = sup.appurtenances[q].touch_v
        app_results.append(AppurtenanceResult(a.name, float(a.chainage_m), v_app, i_app, touch_app, touch_sup, complex(phi_app[q]), a.resistance_ohm, a.electrode_resistance_ohm, v_el, ground))

    # ---- balance
    leak_total = complex(np.sum(i_leak))
    shunt_total = complex(sum(nd.shunt_admittance * v[q] for q, nd in enumerate(nodes) if nd.shunt_admittance != 0))
    cap_total = complex(np.sum(i_cap))
    remote = shunt_total + cap_total
    balance = {
        "injected_a": i_inj,
        "leakage_total_a": leak_total,
        "pipe_leakage_total_a": complex(np.sum(i_leak[pipe_rows])),
        "footing_total_a": complex(np.sum(i_leak[foot_rows])),
        "remote_earth_total_a": remote,
        "capacitive_total_a": cap_total,
        "shunt_total_a": shunt_total,
        "residual_a": i_inj - leak_total - remote,
    }
    total = time.perf_counter() - t_start
    timing = {"potential_matrix_s": t_p, "assembly_s": t_a, "solve_time_s": t_s, "total_s": total, "superposition_s": None}
    backend = greens.active_backend()
    notes.append(f"coupled conductive solve: {n} unknowns ({n_v} node potentials, {n_pieces} pipe series currents, {n_seg} leakage currents: {seg_f.n} footing, {n_pieces} pipe pieces of at most {piece_len:g} m, {sum(len(r) for r in ribbon_rows.values())} ribbon, {sum(len(r[4]) for r in rods)} rod); potential matrix raw, entrywise asymmetry {p_asymmetry:.1e}; kernel backend {backend}; solve {t_s:.3f} s, total {total:.2f} s")
    notes.append("coating conductance leaks to the local earth potential, coating capacitance and discrete grounds to remote earth; bare elements equipotential with their metal")
    if ribbon_results:
        notes.append(f"{len(ribbon_results)} distributed ribbon(s) as bare wires in the field, continuously bonded (MoM resistance replaces the Sunde conductance here)")
    if app_results:
        notes.append(f"{len(app_results)} appurtenance(s): touch = |V_app - phi(grade at x)| with V_app the pipe node potential, superposed value beside it")
    return CoupledResult(
        superposition=sup,
        profile_x_m=xs,
        profile_v=v_prof,
        profile_i=i_prof,
        earth_potential_v=phi_depth,
        surface_potential_v=phi_grade,
        coating_stress_v=coating,
        touch_v=touch,
        earth_current_a=i_inj,
        footing_potential_v=complex(v[v_foot]),
        segmentation=seg,
        soil=soil,
        element_kind=np.array(kinds, dtype=object),
        element_code=np.asarray(seg.electrode, dtype=int),
        leakage_a=i_leak,
        potential_matrix=p_mat,
        pipe_piece_start_m=piece_start,
        pipe_piece_end_m=piece_end,
        pipe_leakage_a=i_leak[pipe_rows],
        pipe_capacitive_a=i_cap,
        ribbons=ribbon_results,
        appurtenances=app_results,
        decouplers=dec_rows,
        current_balance=balance,
        n_unknowns=n,
        timing=timing,
        pipe_segment_m=piece_len,
        kernel_backend=backend,
        notes=notes,
    )


__all__ = ["CoupledResult", "RibbonConductiveResult", "coupled_fault", "galerkin_potential_matrix", "potential_matrix_asymmetry", "segment_distance", "KIND_CODES", "GALERKIN_REFINE"]
