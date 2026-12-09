"""Method of moments for buried conductor networks (design 4.4(b)).

Low-frequency (equipotential) solve: pulse (piecewise-constant) leakage on every segment, Galerkin
testing (Gauss-Legendre average over each observation segment, closed-form direct self term) with
thin-wire regularisation, equipotential metal, bordered system::

    [ P  -1 ] [ I ]   [ 0   ]
    [ 1ᵀ  0 ] [ V ] = [ I_T ]        R = V / I_T

Frequency-domain solve (Grcev / Dawalibi, Papalexopoulos & Meliopoulos circuit-field
formulation): the conductors are not equipotential. Each segment is a series branch with
internal impedance plus the partial self/mutual inductance with earth return by the complex-image
method (Deri complex depth p, finite-segment Neumann integrals), and leaks through the same
potential-coefficient matrix P::

    V_a - V_b = sum_k Z_jk I_s,k           (series branches, mutual coupling included)
    (V_a + V_b)/2 = sum_k P_jk I_leak,k    (leakage through the earth)
    Aᵀ I_s + Bᵀ I_leak = I_inj             (KCL at the nodes)

    => [ Aᵀ Z⁻¹ A + Bᵀ P⁻¹ B ] V = I_inj,  Z_ground = V_inj / I_inj

Valid at power frequency and low harmonics (displacement currents in the earth neglected).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from emitool.engine.geometry import Polyline
from emitool.engine.grounding import greens, surface
from emitool.engine.impedance import deri
from emitool.engine.impedance import internal as internal_z
from emitool.engine.models import SoilModel
from emitool.engine.units import MU0


@dataclass(frozen=True, eq=False)
class Electrode:
    name: str
    geometry: Polyline
    radius_m: float
    sigma_s_per_m: float | None = None  # needed by the frequency-domain solve only
    mu_r: float = 1.0


@dataclass(frozen=True, eq=False)
class Segmentation:
    a: np.ndarray
    b: np.ndarray
    radius: np.ndarray
    electrode: np.ndarray
    node_a: np.ndarray
    node_b: np.ndarray
    nodes: np.ndarray

    @property
    def n(self) -> int:
        return int(self.a.shape[0])

    @property
    def n_nodes(self) -> int:
        return int(self.nodes.shape[0])

    @property
    def mid(self) -> np.ndarray:
        return 0.5 * (self.a + self.b)

    @property
    def length(self) -> np.ndarray:
        return np.linalg.norm(self.b - self.a, axis=1)

    @property
    def direction(self) -> np.ndarray:
        return (self.b - self.a) / self.length[:, None]

    def incidence(self) -> np.ndarray:
        m = np.zeros((self.n, self.n_nodes))
        m[np.arange(self.n), self.node_a] += 1.0
        m[np.arange(self.n), self.node_b] -= 1.0
        return m

    def averaging(self) -> np.ndarray:
        m = np.zeros((self.n, self.n_nodes))
        m[np.arange(self.n), self.node_a] += 0.5
        m[np.arange(self.n), self.node_b] += 0.5
        return m

    def nearest_node(self, point) -> int:
        p = np.asarray(point, dtype=float)
        return int(np.argmin(np.linalg.norm(self.nodes - p[None, :], axis=1)))


def _seg_param_and_distance(v: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> tuple[float, float]:
    """Parameter t of the projection of ``v`` on the line p0 -> p1 and the distance to that point."""
    d = p1 - p0
    dd = float(d @ d)
    if dd == 0.0:
        return 0.0, float(np.linalg.norm(v - p0))
    t = float((v - p0) @ d / dd)
    return t, float(np.linalg.norm(v - (p0 + t * d)))


def _segments_closest(p0, p1, q0, q1) -> tuple[float, float, float]:
    """Closest points of two straight segments: parameters (s, t) and their distance (Ericson,
    Real-Time Collision Detection, 5.1.9)."""
    d1 = p1 - p0
    d2 = q1 - q0
    r = p0 - q0
    a = float(d1 @ d1)
    e = float(d2 @ d2)
    f = float(d2 @ r)
    c = float(d1 @ r)
    b = float(d1 @ d2)
    denom = a * e - b * b
    s = 0.0 if denom <= 1e-14 * a * e else float(np.clip((b * f - c * e) / denom, 0.0, 1.0))
    t = (b * s + f) / e if e > 0.0 else 0.0
    if t < 0.0:
        t = 0.0
        s = float(np.clip(-c / a, 0.0, 1.0)) if a > 0.0 else 0.0
    elif t > 1.0:
        t = 1.0
        s = float(np.clip((b - c) / a, 0.0, 1.0)) if a > 0.0 else 0.0
    dist = float(np.linalg.norm((p0 + s * d1) - (q0 + t * d2)))
    return s, t, dist


def connect_junctions(polylines: list[np.ndarray], tol: float, crossings: bool = True, max_passes: int = 20) -> list[np.ndarray]:
    """Node detection before segmentation: the geometric contacts of a drawn network become shared
    nodes, since the solver connects conductors only at the nodes of the segmentation. End
    points and vertices within ``tol`` of another vertex are snapped onto it; a vertex within
    ``tol`` of the interior of another conductor's edge (a T junction: a rod through a ring, a lead
    ending on a rod) is moved onto that edge and the edge is split there; with ``crossings`` two
    edges passing within ``tol`` of each other at interior points (an X crossing) are both split
    at their closest point. Repeated until nothing changes. ``tol`` = 0 returns the input."""
    pts = [np.array(pl, dtype=float, copy=True) for pl in polylines]
    if tol <= 0.0:
        return pts
    for _ in range(max_passes):
        changed = False
        # 1. vertex snapping (the earlier vertex in file order keeps its position)
        verts = [(i, k) for i, pl in enumerate(pts) for k in range(pl.shape[0])]
        for n, (i, k) in enumerate(verts):
            v = pts[i][k]
            for j, m in verts[n + 1 :]:
                if i == j and abs(m - k) <= 1:
                    continue
                w = pts[j][m]
                if not np.array_equal(v, w) and np.linalg.norm(v - w) <= tol:
                    pts[j][m] = v
                    changed = True
        # 2. T junctions: a vertex on the interior of another edge
        for i in range(len(pts)):
            k = 0
            while k < pts[i].shape[0]:
                v = pts[i][k]
                for j in range(len(pts)):
                    e = 0
                    while e < pts[j].shape[0] - 1:
                        if i == j and (e == k or e + 1 == k):
                            e += 1
                            continue
                        p0, p1 = pts[j][e], pts[j][e + 1]
                        length = float(np.linalg.norm(p1 - p0))
                        t, dist = _seg_param_and_distance(v, p0, p1)
                        if length > 0.0 and dist <= tol and t * length > tol and (1.0 - t) * length > tol:
                            proj = p0 + t * (p1 - p0)
                            pts[j] = np.insert(pts[j], e + 1, proj, axis=0)
                            if i == j and e < k:
                                k += 1
                            pts[i][k] = proj
                            v = proj
                            changed = True
                        e += 1
                k += 1
        # 3. X crossings: interior points of two edges within tol
        if crossings:
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    e = 0
                    while e < pts[i].shape[0] - 1:
                        f = 0
                        while f < pts[j].shape[0] - 1:
                            p0, p1 = pts[i][e], pts[i][e + 1]
                            q0, q1 = pts[j][f], pts[j][f + 1]
                            lp = float(np.linalg.norm(p1 - p0))
                            lq = float(np.linalg.norm(q1 - q0))
                            s_, t_, dist = _segments_closest(p0, p1, q0, q1)
                            if lp > 0.0 and lq > 0.0 and dist <= tol and s_ * lp > tol and (1.0 - s_) * lp > tol and t_ * lq > tol and (1.0 - t_) * lq > tol:
                                x = 0.5 * ((p0 + s_ * (p1 - p0)) + (q0 + t_ * (q1 - q0)))
                                pts[i] = np.insert(pts[i], e + 1, x, axis=0)
                                pts[j] = np.insert(pts[j], f + 1, x, axis=0)
                                changed = True
                            f += 1
                        e += 1
        if not changed:
            break
    return pts


def segment_electrodes(electrodes: list[Electrode], max_segment_m: float, node_tol: float = 1e-6, split_depths=(), junction_tol_m: float = 0.0, connect_crossings: bool = True) -> Segmentation:
    """Split every polyline edge into pieces no longer than ``max_segment_m``; merge coincident nodes.
    ``split_depths`` (positive, metres) are layer interfaces: edges crossing one by more than
    ``greens.INTERFACE_TOL_M`` (1e-9 m, the tolerance of ``LayeredSoil.check_segments``) are cut
    there so that every segment lies within a single layer. ``junction_tol_m`` > 0 runs ``connect_junctions``
    first (node detection: snapped end points, T junctions and, with ``connect_crossings``, X
    crossings within that distance)."""
    if max_segment_m <= 0.0:
        raise ValueError("max_segment_m must be > 0")
    if junction_tol_m < 0.0:
        raise ValueError("junction_tol_m must be >= 0")
    polylines = connect_junctions([e.geometry.points_m for e in electrodes], junction_tol_m, connect_crossings)
    z_cuts = [-float(d) for d in split_depths]
    a_list, b_list, rad, elec, na, nb = [], [], [], [], [], []
    nodes: list[np.ndarray] = []
    registry: dict[tuple[int, int, int], int] = {}

    def node_id(p: np.ndarray) -> int:
        key = tuple(int(np.round(v / node_tol)) for v in p)
        if key not in registry:
            registry[key] = len(nodes)
            nodes.append(p.copy())
        return registry[key]

    for e_idx, e in enumerate(electrodes):
        if e.radius_m <= 0.0:
            raise ValueError(f"electrode {e.name!r}: radius must be > 0")
        pts = polylines[e_idx]
        for p0, p1 in zip(pts[:-1], pts[1:], strict=False):
            edge = np.linalg.norm(p1 - p0)
            if edge <= 0.0:
                continue
            cuts = [0.0, 1.0]
            dz = p1[2] - p0[2]
            if dz != 0.0:
                z_lo, z_hi = min(p0[2], p1[2]), max(p0[2], p1[2])
                for zc in z_cuts:
                    # the same rule in metres as greens.LayeredSoil.check_segments, so the kernels
                    # never refuse a segmentation built here
                    if z_lo + greens.INTERFACE_TOL_M < zc < z_hi - greens.INTERFACE_TOL_M:
                        cuts.append(float((zc - p0[2]) / dz))
            cuts = sorted(set(cuts))
            ts_all = [0.0]
            for c0, c1 in zip(cuts[:-1], cuts[1:], strict=False):
                n_pieces = max(1, int(np.ceil(edge * (c1 - c0) / max_segment_m)))
                ts_all.extend(np.linspace(c0, c1, n_pieces + 1)[1:].tolist())
            ts = np.array(ts_all)
            pieces = p0[None, :] + ts[:, None] * (p1 - p0)[None, :]
            for q0, q1 in zip(pieces[:-1], pieces[1:], strict=False):
                a_list.append(q0)
                b_list.append(q1)
                rad.append(e.radius_m)
                elec.append(e_idx)
                na.append(node_id(q0))
                nb.append(node_id(q1))
    if not a_list:
        raise ValueError("no conductor segments")
    return Segmentation(
        a=np.array(a_list),
        b=np.array(b_list),
        radius=np.array(rad),
        electrode=np.array(elec, dtype=int),
        node_a=np.array(na, dtype=int),
        node_b=np.array(nb, dtype=int),
        nodes=np.array(nodes),
    )


def _soil_summary(soil, soil_model: SoilModel, kernel_backend: str) -> dict:
    """Soil description for result summaries (image series or N-layer kernel)."""
    return {
        "kind": soil.kind,
        "rho_top": float(soil.rho_top),
        "rho_bottom": None if soil.rho_bottom is None else float(soil.rho_bottom),
        "interface_depth_m": None if soil.interface_depth_m is None else float(soil.interface_depth_m),
        "image_orders": int(soil.n_orders),
        "n_layers": int(soil_model.n_layers),
        "rho_ohm_m": [float(r) for r in soil_model.rho],
        "thickness_m": [float(t) for t in soil_model.thickness],
        "kernel_backend": kernel_backend,
    }


def _check_burial(seg: Segmentation, soil) -> None:
    z_all = np.concatenate([seg.a[:, 2], seg.b[:, 2]])
    if np.any(z_all > 1e-9):
        raise ValueError("grounding conductors must be buried or at grade (z <= 0)")
    if soil.kind == "two_layer" and soil.interface_depth_m is not None and np.any(-z_all > soil.interface_depth_m + 1e-9):
        raise ValueError("electrodes below the top layer are not supported by the top-layer image series")


def _soil_for(seg: Segmentation, soil_model: SoilModel, image_tol: float):
    """Image series when every segment sits in the top layer of a one- or two-layer soil; the
    N-layer digital-filter kernel otherwise (three or more layers, electrodes reaching below the
    two-layer interface, or a contrast whose image series would run beyond order 200 000,
    see ``greens.from_soil_model``)."""
    deepest = float(np.max(-np.concatenate([seg.a[:, 2], seg.b[:, 2]])))
    crosses = soil_model.n_layers == 2 and deepest > float(soil_model.thickness[0]) + 1e-9
    return greens.from_soil_model(soil_model, tol=image_tol, layered=crosses)


def _interfaces(soil_model: SoilModel) -> np.ndarray:
    return np.cumsum(np.asarray(soil_model.thickness, dtype=float)) if soil_model.n_layers > 1 else np.zeros(0)


def potential_matrix(seg: Segmentation, soil: greens.ImageSoil, n_gauss: int = 4) -> np.ndarray:
    """P_ij: potential averaged over segment i (Gauss-Legendre testing) per unit current leaking
    uniformly from segment j; the direct self term uses its closed form. Galerkin testing makes P
    symmetric and removes the sensitivity of midpoint collocation to where conductor crossings
    fall relative to segment boundaries (midpoint collocation moves grid resistances by +/-7 %
    with those positions, measured 2026-11-06)."""
    xi, wq = _gauss01(n_gauss)
    pts = seg.a[:, None, :] + xi[None, :, None] * (seg.b - seg.a)[:, None, :]  # (N, q, 3)
    p = np.zeros((seg.n, seg.n))
    for k in range(n_gauss):
        p += wq[k] * soil.line_potential(pts[:, k, :], seg.a, seg.b, seg.radius)
    # swap the quadrature-averaged direct self term for the exact one (log end-point behaviour)
    length = seg.length
    a = seg.radius
    t = xi[None, :] * length[:, None]
    direct_gauss = (np.arcsinh((length[:, None] - t) / a[:, None]) + np.arcsinh(t / a[:, None])) @ wq / length
    direct_exact = (2.0 / length**2) * (length * np.arcsinh(length / a) - np.sqrt(length**2 + a**2) + a)
    rho_seg = soil.rho_at(0.5 * (seg.a[:, 2] + seg.b[:, 2]))
    p[np.arange(seg.n), np.arange(seg.n)] += rho_seg / (4.0 * np.pi) * (direct_exact - direct_gauss)
    return p


def _gauss01(n: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def solve_equipotential(p: np.ndarray, i_total: float) -> tuple[np.ndarray, float]:
    n = p.shape[0]
    sys = np.zeros((n + 1, n + 1))
    sys[:n, :n] = p
    sys[:n, n] = -1.0
    sys[n, :n] = 1.0
    rhs = np.zeros(n + 1)
    rhs[n] = i_total
    x = np.linalg.solve(sys, rhs)
    return x[:n], float(x[n])


@dataclass(frozen=True, eq=False)
class GroundingSolution:
    segmentation: Segmentation
    soil: greens.ImageSoil
    soil_model: SoilModel
    leakage_a: np.ndarray
    gpr_v: float
    injection_a: float
    kernel_backend: str = "numpy"  # Green's function backend the matrices were built with

    def __post_init__(self) -> None:
        object.__setattr__(self, "_grade_table", None)  # surface.GradeTable cache (layered soils)

    @property
    def resistance_ohm(self) -> float:
        return self.gpr_v / self.injection_a

    @property
    def leakage_density_a_per_m(self) -> np.ndarray:
        return self.leakage_a / self.segmentation.length

    def surface_potential(self, points, chunk: int = 512, method: str | None = None) -> np.ndarray:
        """Earth potential at ``points``; layered soils at grade use the tabulated fast path of
        ``surface.py`` unless ``method="direct"`` (or ``EMITOOL_SURFACE_METHOD``) says otherwise."""
        return surface.surface_potential(self, points, chunk, method)

    def touch_voltage(self, points) -> np.ndarray:
        return self.gpr_v - self.surface_potential(points)

    def step_voltage(self, points_a, points_b) -> np.ndarray:
        return np.abs(self.surface_potential(points_a) - self.surface_potential(points_b))

    def summary(self) -> dict:
        dens = self.leakage_density_a_per_m
        return {
            "resistance_ohm": self.resistance_ohm,
            "gpr_v": self.gpr_v,
            "injection_a": self.injection_a,
            "n_segments": self.segmentation.n,
            "n_nodes": self.segmentation.n_nodes,
            "total_length_m": float(self.segmentation.length.sum()),
            "leakage_density_max_a_per_m": float(np.max(np.abs(dens))),
            "leakage_density_min_a_per_m": float(np.min(np.abs(dens))),
            "soil": _soil_summary(self.soil, self.soil_model, self.kernel_backend),
        }


def solve_grounding(
    electrodes: list[Electrode],
    soil_model: SoilModel,
    injection_a: float = 1.0,
    max_segment_m: float = 1.0,
    image_tol: float = 1e-9,
    n_gauss: int = 4,
    junction_tol_m: float = 0.0,
    connect_crossings: bool = True,
) -> GroundingSolution:
    """Low-frequency equipotential grounding solve (resistance, GPR, leakage distribution)."""
    seg = segment_electrodes(electrodes, max_segment_m, split_depths=_interfaces(soil_model), junction_tol_m=junction_tol_m, connect_crossings=connect_crossings)
    soil = _soil_for(seg, soil_model, image_tol)
    _check_burial(seg, soil)
    p = potential_matrix(seg, soil, n_gauss)
    leak, gpr = solve_equipotential(p, injection_a)
    return GroundingSolution(seg, soil, soil_model, leak, gpr, float(injection_a), greens.active_backend())


# --------------------------------------------------------------------------------------
# Frequency-domain extension
# --------------------------------------------------------------------------------------
def neumann_direct_self(length: np.ndarray, radius: np.ndarray) -> np.ndarray:
    """int int dl dl' / sqrt((l - l')^2 + a^2) over one straight segment (closed form)."""
    return 2.0 * (length * np.arcsinh(length / radius) - np.sqrt(length**2 + radius**2) + radius)


def partial_inductance_matrix(seg: Segmentation, frequency_hz: float, rho_ohm_m: float, n_gauss: int = 4, chunk: int = 64) -> np.ndarray:
    """(N, N) complex partial inductances L_ij = (mu0/4pi) [N(R) - N(R')] with the complex image
    (Deri depth p): image of segment j at z -> -z - 2p, direction z-component flipped."""
    p = deri.complex_depth_m(frequency_hz, rho_ohm_m)
    xi, wq = _gauss01(n_gauss)
    n = seg.n
    length = seg.length
    u = seg.direction
    a, b = seg.a, seg.b
    # Gauss points along every segment: (N, q, 3)
    pts = a[:, None, :] + xi[None, :, None] * (b - a)[:, None, :]
    img_pts = pts.astype(complex).copy()
    img_pts[:, :, 2] = -pts[:, :, 2] - 2.0 * p
    u_img = u.copy()
    u_img[:, 2] = -u[:, 2]
    dot_dir = u @ u.T
    dot_img = u @ u_img.T
    w2 = wq[:, None] * wq[None, :]
    out = np.empty((n, n), dtype=complex)
    rad2 = seg.radius**2
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        d = pts[i0:i1, None, :, None, :] - pts[None, :, None, :, :]  # (c, N, q, q, 3)
        r = np.sqrt(np.sum(d * d, axis=-1) + rad2[None, :, None, None])
        n_direct = np.einsum("kl,cjkl->cj", w2, 1.0 / r)
        di = pts[i0:i1, None, :, None, :].astype(complex) - img_pts[None, :, None, :, :]
        r_img = np.sqrt(np.sum(di * di, axis=-1))
        n_image = np.einsum("kl,cjkl->cj", w2, 1.0 / r_img)
        out[i0:i1] = (dot_dir[i0:i1] * n_direct - dot_img[i0:i1] * n_image) * (length[i0:i1, None] * length[None, :])
    # diagonal: closed-form direct self term, image part by quadrature (no singularity: |2p| >> l)
    diag_img = np.array([
        -dot_img[i, i] * np.einsum("kl,kl->", w2, 1.0 / np.sqrt(np.sum((pts[i, :, None, :].astype(complex) - img_pts[i, None, :, :]) ** 2, axis=-1))) * length[i] ** 2
        for i in range(n)
    ])
    out[np.arange(n), np.arange(n)] = neumann_direct_self(length, seg.radius) + diag_img
    return MU0 / (4.0 * np.pi) * out


def series_impedance_matrix(seg: Segmentation, electrodes: list[Electrode], frequency_hz: float, rho_ohm_m: float, n_gauss: int = 4) -> np.ndarray:
    omega = 2.0 * np.pi * frequency_hz
    z = 1j * omega * partial_inductance_matrix(seg, frequency_hz, rho_ohm_m, n_gauss)
    z_int = np.empty(seg.n, dtype=complex)
    for k, e_idx in enumerate(seg.electrode):
        e = electrodes[e_idx]
        if e.sigma_s_per_m is None:
            raise ValueError(f"electrode {e.name!r}: sigma_s_per_m (and mu_r) are needed for the frequency-domain solve")
        z_int[k] = internal_z.solid_round(seg.radius[k], e.sigma_s_per_m, e.mu_r, frequency_hz) * seg.length[k]
    z[np.arange(seg.n), np.arange(seg.n)] += z_int
    return z


@dataclass(frozen=True, eq=False)
class FrequencyGroundingSolution:
    segmentation: Segmentation
    soil: greens.ImageSoil
    soil_model: SoilModel
    frequency_hz: float
    injection_node: int
    injection_a: float
    node_potentials: np.ndarray
    leakage_a: np.ndarray
    series_currents_a: np.ndarray
    kernel_backend: str = "numpy"

    def __post_init__(self) -> None:
        object.__setattr__(self, "_grade_table", None)  # surface.GradeTable cache (layered soils)

    @property
    def impedance_ohm(self) -> complex:
        return complex(self.node_potentials[self.injection_node] / self.injection_a)

    @property
    def gpr_v(self) -> float:
        return float(abs(self.node_potentials[self.injection_node]))

    @property
    def far_node(self) -> int:
        d = np.linalg.norm(self.segmentation.nodes - self.segmentation.nodes[self.injection_node][None, :], axis=1)
        return int(np.argmax(d))

    def surface_potential(self, points, chunk: int = 512, method: str | None = None) -> np.ndarray:
        """Complex earth potential at ``points`` (see ``GroundingSolution.surface_potential``)."""
        return surface.surface_potential(self, points, chunk, method)

    def touch_voltage(self, points) -> np.ndarray:
        """Magnitude of (injection-node potential - surface potential), the conservative touch value."""
        return np.abs(self.node_potentials[self.injection_node] - self.surface_potential(points))

    def step_voltage(self, points_a, points_b) -> np.ndarray:
        return np.abs(self.surface_potential(points_a) - self.surface_potential(points_b))

    def summary(self) -> dict:
        z = self.impedance_ohm
        v = np.abs(self.node_potentials)
        return {
            "frequency_hz": self.frequency_hz,
            "impedance_ohm": {"real": z.real, "imag": z.imag, "magnitude": abs(z), "angle_deg": float(np.degrees(np.angle(z)))},
            "gpr_v": self.gpr_v,
            "injection_a": self.injection_a,
            "node_potential_min_v": float(v.min()),
            "node_potential_max_v": float(v.max()),
            "far_node_potential_ratio": float(v[self.far_node] / v[self.injection_node]),
            "n_segments": self.segmentation.n,
            "n_nodes": self.segmentation.n_nodes,
            "soil": _soil_summary(self.soil, self.soil_model, self.kernel_backend),
        }


def solve_grounding_frequency(
    electrodes: list[Electrode],
    soil_model: SoilModel,
    frequency_hz: float,
    injection_a: float = 1.0,
    injection_node: int | None = None,
    injection_point=None,
    max_segment_m: float = 1.0,
    n_gauss: int = 4,
    image_tol: float = 1e-9,
    junction_tol_m: float = 0.0,
    connect_crossings: bool = True,
) -> FrequencyGroundingSolution:
    """Frequency-domain grounding solve with longitudinal self/mutual impedance."""
    seg = segment_electrodes(electrodes, max_segment_m, split_depths=_interfaces(soil_model), junction_tol_m=junction_tol_m, connect_crossings=connect_crossings)
    soil = _soil_for(seg, soil_model, image_tol)
    _check_burial(seg, soil)
    if injection_node is None:
        injection_node = 0 if injection_point is None else seg.nearest_node(injection_point)
    p = potential_matrix(seg, soil, n_gauss)
    z = series_impedance_matrix(seg, electrodes, frequency_hz, float(soil_model.rho[0]), n_gauss)
    a_inc = seg.incidence()
    b_avg = seg.averaging()
    x_series = np.linalg.solve(z, a_inc.astype(complex))  # Z^-1 A
    x_leak = np.linalg.solve(p, b_avg)  # P^-1 B
    y_node = a_inc.T @ x_series + b_avg.T @ x_leak
    rhs = np.zeros(seg.n_nodes, dtype=complex)
    rhs[injection_node] = injection_a
    v = np.linalg.solve(y_node, rhs)
    return FrequencyGroundingSolution(seg, soil, soil_model, float(frequency_hz), int(injection_node), float(injection_a), v, x_leak @ v, x_series @ v, greens.active_backend())
