"""Grade-level fast path for surface potentials in N-layer soils (design 4.4).

Observation points of surface grids, touch and step evaluations and profiles all sit at grade
(z = 0, in the first layer). For a source segment in layer s the layered Green's function of
``greens.LayeredSoil`` is the sum of closed-form images (every ray path with at most one
reflection: direct or transmitted term, air mirror, single reflections at the interfaces reached
through transmission; ``LayeredSoil._closed_form_terms``) and a smooth remainder S(r, z_s) of the
paths with two or more reflections, evaluated with the digital filter, which in
``LayeredSoil.line_potential`` costs one filter sum (61 points, 120 for near pairs) per
observation point, segment and source Gauss point (about 1.7 microseconds compiled on a 16-thread
machine; 77 s for the 71 x 71 B.1 grid with its two stride grids over 770 segments in the
five-layer soil of ``examples/pole_ground_multilayer.toml``). At grade S depends on the
regularised horizontal distance r = sqrt(r_h^2 + a^2) and the source depth z_s only, so it is
tabulated once per solution and source layer and interpolated:

* r on a uniform grid in u = ln r, from the smallest thin-wire radius of the segmentation (the
  regularised distance is never smaller) to beyond the largest observation distance,
  ``POINTS_PER_DECADE`` nodes per decade, cubic Lagrange interpolation in u;
* z_s, for a layer whose segments are all horizontal, on their distinct depths (the table is then
  exact in depth, whatever the subdivision of the source segments, since every Gauss point of a
  horizontal segment has its depth), or, when such a layer holds more than ``MAX_DEPTH_NODES``
  of them and the graded grid of ``depth_grid`` is smaller, on that grid; for a layer holding a
  vertical or sloping segment always on the graded grid spanning the end depths of its segments
  (the adaptive source quadrature of ``LayeredSoil.source_pieces`` places Gauss points anywhere
  along a segment, so no finite set of exact depths exists), cubic Lagrange interpolation in
  z_s: geometric in depth with the ratio exp(ln 10 / ``DEPTH_POINTS_PER_DECADE``) for layers
  below the first, uniform with the spacing ln 10 / ``DEPTH_POINTS_PER_DECADE`` times the
  first-layer thickness for the first layer.

What the table guarantees. S is an image-type field whose nearest image, seen from grade, lies
at least ``LayeredSoil.remainder_floors()[0, s]`` below grade (the thinnest layer from the first
to the source layer, or twice the thinnest finite layer below the source layer, whichever is
less) and at least the source depth z_s away (every remaining path has a vertical length of at
least z_s); S is therefore smooth in ln r and in z_s on the scale max(h_floor, z_s), and the
cubic Lagrange error falls with the fourth power of the node spacing divided by that scale: the
depth grid's relative spacing of ln 10 / 200 = 0.0115 bounds the depth error near (0.0115)^4,
about 2e-8, in every soil and for every segmentation, and the exact-depth case has no depth
error at all. In ln r the spacing is the same ratio, bounded by the same argument (the
regularised r keeps the stencil inside the table). Measured deviations of the surface potential
from the direct path: on the IEEE 80 B.1 grid in the invented five-layer soil of
``examples/pole_ground_multilayer.toml`` 1.7e-9 at the default 200 nodes per decade; with the
depth grid in use (sloping and vertical conductors spanning 0.4 to 30 m of depth, thin first
layers) 6e-10 to 1.2e-9. The default of 200 nodes per decade in both directions keeps
potentials, step grids and the touch and step maxima within the 1e-6 acceptance
(``tests/unit/test_surface_fast.py``): potentials and maxima with more than two decades of
margin, step grids with more than one (7.3e-8 at most, on the 110-segment B.1 grid). The
closed-form terms stay exact and the source quadrature is the adaptive rule of the direct path
(same pieces, same Gauss points), so the two paths differ by the interpolation only.
The table is filled by the compiled kernel ``kernels.grade_table_values`` on the numba backend
and by the numpy reference ``LayeredSoil._secondary_pairs`` otherwise (the two agree to
roundoff); its evaluation has a numpy path and a compiled path (``kernels.layered_line_grade``)
that agree to roundoff.

Method selection (``resolve_method``): ``"auto"`` takes the tabulated path for layered soils when
every observation point is at grade and the direct kernel otherwise; ``"direct"`` forces the
layered kernel; ``"tabulated"`` demands the table and raises when it does not apply. The default
is the environment variable ``EMITOOL_SURFACE_METHOD`` (read at call time, ``auto`` when unset).
The method used is reported as ``"image"`` (uniform and two-layer image series, which do not use
the table), ``"layered_direct"`` or ``"layered_tabulated"`` (``surface_method`` in the summaries).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

from emitool.engine.grounding import greens, kernels

POINTS_PER_DECADE = 200  # nodes per decade of r (numerical control, see the module docstring)
DEPTH_POINTS_PER_DECADE = 200  # depth-grid density: nodes per decade of z_s (per ln 10 first-layer thicknesses for layer 0)
MAX_DEPTH_NODES = 128  # distinct depths of horizontal segments kept exactly per layer; beyond that the depth grid when it holds fewer nodes
METHODS = ("auto", "direct", "tabulated")
ENV_VAR = "EMITOOL_SURFACE_METHOD"


@dataclass(frozen=True, eq=False)
class GradeTable:
    """Tabulated smooth remainder of the layered kernel for observation points at grade.

    ``table[s, i, l]`` is S(r_i, z_l) for source layer ``s``, ``r_i = exp(u0 + i du)`` and the
    depth node ``z_nodes[s, l]`` (``l < n_z[s]``; layers without segments have ``n_z = 0``)."""

    soil: greens.LayeredSoil
    u0: float
    du: float
    n_r: int
    n_z: np.ndarray
    z_nodes: np.ndarray
    depth_exact: np.ndarray
    table: np.ndarray
    r_min_m: float
    r_max_m: float
    points_per_decade: int

    @property
    def depth_nodes(self) -> list[np.ndarray]:
        return [self.z_nodes[s, : int(self.n_z[s])] for s in range(self.soil.n_layers)]


def depth_grid(soil: greens.LayeredSoil, layer: int, z_lo: float, z_hi: float, points_per_decade: int = DEPTH_POINTS_PER_DECADE) -> np.ndarray:
    """Depth nodes for the sources of ``layer`` between ``z_lo`` and ``z_hi`` (metres below grade,
    ``0 <= z_lo <= z_hi``), spaced on the smoothness scale of the grade-level remainder: uniform
    with a spacing of ln(10) / ``points_per_decade`` times the first-layer thickness for the first
    layer (its nearest remainder image is at least that thickness below grade) and geometric with
    that ratio between neighbouring nodes for deeper layers (nearest image at least the source
    depth away). At least four nodes (the cubic stencil); never fewer than the span needs."""
    if points_per_decade < 4:
        raise ValueError("points_per_decade must be >= 4")
    step = math.log(10.0) / points_per_decade
    if layer == 0:
        scale = float(soil.thickness[0])
        n = max(4, int(math.ceil((z_hi - z_lo) / (step * scale))) + 1)
        return np.linspace(z_lo, z_hi, n)
    if z_lo <= 0.0:
        raise ValueError("sources below the first layer have positive depths")
    n = max(4, int(math.ceil(math.log(z_hi / z_lo) / step)) + 1)
    return np.geomspace(z_lo, z_hi, n)


def layer_depth_nodes(soil: greens.LayeredSoil, a: np.ndarray, b: np.ndarray, layer: int, max_depth_nodes: int = MAX_DEPTH_NODES, depth_points_per_decade: int = DEPTH_POINTS_PER_DECADE) -> tuple[np.ndarray, bool]:
    """Depth nodes and the exactness flag for the segments ``a -> b`` of ``layer`` (module
    docstring): the distinct depths of horizontal segments (or the graded grid when there are
    more than ``max_depth_nodes`` and the grid is smaller), the graded grid spanning the end
    depths as soon as one segment of the layer is not horizontal."""
    ls = soil.layer_of(0.5 * (a[:, 2] + b[:, 2]))
    sel = ls == layer
    if not np.any(sel):
        return np.zeros(0), True
    za, zb = -a[sel, 2], -b[sel, 2]
    if np.all(za == zb):
        z = np.unique(za)
        if z.size > max_depth_nodes:
            grid = depth_grid(soil, layer, float(z[0]), float(z[-1]), depth_points_per_decade)
            if grid.size < z.size:
                return grid, False
        return z, True
    return depth_grid(soil, layer, float(min(za.min(), zb.min())), float(max(za.max(), zb.max())), depth_points_per_decade), False


def build_grade_table(soil: greens.LayeredSoil, a, b, radius, r_max_m: float, n_src_gauss: int | None = None, points_per_decade: int = POINTS_PER_DECADE, max_depth_nodes: int = MAX_DEPTH_NODES, depth_points_per_decade: int = DEPTH_POINTS_PER_DECADE, backend: str | None = None) -> GradeTable:
    """Tabulate S(r, z_s) at grade for the segments ``a -> b`` (one layer each) out to ``r_max_m``.

    Depth nodes per layer from ``layer_depth_nodes``. The nodes are filled by
    ``kernels.grade_table_values`` on the numba backend (``backend`` as in
    ``greens.active_backend``) and by the numpy reference ``LayeredSoil._secondary_pairs``
    otherwise; the two agree to roundoff. ``n_src_gauss`` is ignored: the table's depth nodes do
    not depend on the source quadrature."""
    a = np.atleast_2d(np.asarray(a, dtype=float))
    b = np.atleast_2d(np.asarray(b, dtype=float))
    radius = np.broadcast_to(np.asarray(radius, dtype=float), (a.shape[0],))
    if points_per_decade < 4 or max_depth_nodes < 1:
        raise ValueError("points_per_decade must be >= 4 and max_depth_nodes >= 1")
    soil.check_segments(a, b)
    r_min = float(np.min(np.maximum(radius, greens.R_FLOOR)))
    u0 = math.log(r_min)
    du = math.log(10.0) / points_per_decade
    n_r = max(4, int(math.ceil((math.log(max(float(r_max_m), r_min)) - u0) / du)) + 4)
    r_nodes = np.exp(u0 + du * np.arange(n_r))
    n = soil.n_layers
    nodes: list[np.ndarray] = []
    exact = np.zeros(n, dtype=bool)
    for s in range(n):
        z, ok = layer_depth_nodes(soil, a, b, s, max_depth_nodes, depth_points_per_decade)
        nodes.append(z)
        exact[s] = ok
    n_z = np.array([z.size for z in nodes], dtype=np.int64)
    n_z_max = max(1, int(n_z.max()))
    z_nodes = np.full((n, n_z_max), np.nan)
    table = np.zeros((n, n_r, n_z_max))
    compiled = greens.active_backend(backend) == "numba"
    rho, rloc, top, bot, thick, cf_n, _cf_w, cf_plane, cf_wk, _floors = soil._compiled_tables()
    for s, z in enumerate(nodes):
        if z.size == 0:
            continue
        z_nodes[s, : z.size] = z
        if compiled:
            table[s, :, : z.size] = kernels.grade_table_values(np.ascontiguousarray(r_nodes), np.ascontiguousarray(z), s, rho, rloc, top, bot, thick, cf_n, cf_wk, cf_plane, *soil._filter_pair_args())
        else:
            rr, zz = np.meshgrid(r_nodes, z, indexing="ij")
            flat_r, flat_z = rr.ravel(), zz.ravel()
            table[s, :, : z.size] = soil._secondary_pairs(flat_r, np.zeros_like(flat_r), flat_z, np.zeros(flat_r.size, dtype=int), np.full(flat_r.size, s)).reshape(n_r, z.size)
    return GradeTable(soil, u0, du, n_r, n_z, z_nodes, exact, table, r_min, float(r_nodes[-1]), int(points_per_decade))


# --------------------------------------------------------------------------------------
# Interpolation (numpy path; kernels.layered_line_grade mirrors it loop by loop)
# --------------------------------------------------------------------------------------
def _u_stencil(u: np.ndarray, u0: float, du: float, n_r: int) -> tuple[np.ndarray, list[np.ndarray]]:
    """First node index and the four cubic Lagrange weights on the uniform ln r grid."""
    fu = (u - u0) / du
    i0 = np.clip(np.floor(fu).astype(np.int64) - 1, 0, n_r - 4)
    t = fu - i0
    w = [-(t - 1.0) * (t - 2.0) * (t - 3.0) / 6.0, t * (t - 2.0) * (t - 3.0) / 2.0, -t * (t - 1.0) * (t - 3.0) / 2.0, t * (t - 1.0) * (t - 2.0) / 6.0]
    return i0, w


def _z_stencil(z: np.ndarray, nodes: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """First node index and the Lagrange weights (degree min(3, n - 1)) on the sorted depth nodes;
    exactly 1 and 0 when ``z`` coincides with a node."""
    m = nodes.size
    p = min(3, m - 1)
    k = np.searchsorted(nodes, z)
    k0 = np.clip(k - 1 - p // 2, 0, m - p - 1)
    w = []
    for lq in range(p + 1):
        wl = np.ones_like(z)
        for mq in range(p + 1):
            if mq != lq:
                wl = wl * (z - nodes[k0 + mq]) / (nodes[k0 + lq] - nodes[k0 + mq])
        w.append(wl)
    return k0, w


def _grade_line_numpy(table: GradeTable, obs: np.ndarray, a: np.ndarray, b: np.ndarray, radius: np.ndarray) -> np.ndarray:
    soil = table.soil
    no, ns = obs.shape[0], a.shape[0]
    rad2 = radius**2
    ls = soil.layer_of(0.5 * (a[:, 2] + b[:, 2]))
    lo = np.zeros(no, dtype=int)
    out = np.zeros((no, ns))
    for s in np.unique(ls):
        cols = np.flatnonzero(ls == s)
        for wgt, plane in soil._closed_form_terms(0, int(s)):
            out[:, cols] += wgt / (4.0 * np.pi) * greens._line_source_factor(obs, soil._reflect(a[cols], plane), soil._reflect(b[cols], plane), rad2[cols])
    xi, wq = greens._gauss01(soil.n_src_gauss)
    pieces = soil._pieces_numpy(obs, a, b, lo, ls, soil.remainder_floors())
    for m in np.unique(pieces):
        sel = pieces == m
        for k in range(int(m)):
            for x, w in zip(xi, wq, strict=True):
                tt = (k + x) / m
                src = a + tt * (b - a)
                ex = obs[:, None, 0] - src[None, :, 0]
                ey = obs[:, None, 1] - src[None, :, 1]
                r = np.maximum(np.sqrt(ex * ex + ey * ey + rad2[None, :]), greens.R_FLOOR)
                i0, wu = _u_stencil(np.log(r), table.u0, table.du, table.n_r)
                val = np.zeros((no, ns))
                for s in np.unique(ls):
                    cols = np.flatnonzero(ls == s)
                    tab = table.table[int(s)]
                    k0, wz = _z_stencil(-src[cols, 2], table.z_nodes[int(s), : int(table.n_z[s])])
                    acc = np.zeros((no, cols.size))
                    iu = i0[:, cols]
                    for ku in range(4):
                        rows = iu + ku
                        for lq, wzl in enumerate(wz):
                            acc += wu[ku][:, cols] * wzl[None, :] * tab[rows, (k0 + lq)[None, :]]
                    val[:, cols] = acc
                wgt = w / m
                out[sel] += wgt * val[sel]
    return out


def grade_line_potential(table: GradeTable, obs, a, b, radius_m, backend: str | None = None) -> np.ndarray:
    """(N, M) potential (V per A) at grade-level points ``obs`` from unit currents leaking uniformly
    from the segments ``a[j] -> b[j]``, through the tabulated remainder plus exact closed-form
    terms (the fast counterpart of ``LayeredSoil.line_potential`` for z = 0)."""
    obs = np.ascontiguousarray(np.atleast_2d(np.asarray(obs, dtype=float)))
    a = np.ascontiguousarray(np.atleast_2d(np.asarray(a, dtype=float)))
    b = np.ascontiguousarray(np.atleast_2d(np.asarray(b, dtype=float)))
    if np.any(obs[:, 2] != 0.0):
        raise ValueError("grade_line_potential needs every observation point at grade (z = 0)")
    radius = np.ascontiguousarray(np.broadcast_to(np.asarray(radius_m, dtype=float), (a.shape[0],)))
    soil = table.soil
    soil.check_segments(a, b)
    if greens.active_backend(backend) == "numba":
        ls = soil.layer_of(0.5 * (a[:, 2] + b[:, 2])).astype(np.int64)
        _rho, _rloc, _top, _bot, _thick, cf_n, cf_w, cf_plane, _cf_wk, floors = soil._compiled_tables()
        xi, wq = greens._gauss01(soil.n_src_gauss)
        return kernels.layered_line_grade(obs, a, b, radius**2, ls, cf_n, cf_w, cf_plane, floors, float(soil.near_factor), int(soil.max_pieces), xi, wq, table.u0, table.du, table.table, table.z_nodes, table.n_z)
    return _grade_line_numpy(table, obs, a, b, radius)


# --------------------------------------------------------------------------------------
# Method selection and the solution-level entry point
# --------------------------------------------------------------------------------------
def requested_method(method: str | None = None) -> str:
    """The requested method: the argument, else ``EMITOOL_SURFACE_METHOD``, else ``auto``."""
    if method is None:
        env = os.environ.get(ENV_VAR, "auto").strip().lower() or "auto"
        if env not in METHODS:
            raise ValueError(f"{ENV_VAR} must be one of {METHODS}, got {env!r}")
        return env
    if method not in METHODS:
        raise ValueError(f"surface method must be one of {METHODS}, got {method!r}")
    return method


def resolve_method(solution, points, method: str | None = None) -> str:
    """The path a surface-potential evaluation takes: ``"image"`` (image-series soils),
    ``"layered_direct"`` or ``"layered_tabulated"``. Raises when ``"tabulated"`` is demanded for an
    image-series soil or for points below grade."""
    how = requested_method(method)
    pts = np.atleast_2d(np.asarray(points, dtype=float))
    if solution.soil.kind != "layered":
        if how == "tabulated":
            raise ValueError("the tabulated surface path applies to layered soils only; this solution uses the image series")
        return "image"
    at_grade = bool(np.all(pts[:, 2] == 0.0))
    if how == "direct":
        return "layered_direct"
    if how == "tabulated" and not at_grade:
        raise ValueError("the tabulated surface path needs every observation point at grade (z = 0)")
    return "layered_tabulated" if at_grade else "layered_direct"


def _table_for(solution, pts: np.ndarray) -> GradeTable:
    """The solution's cached table, rebuilt when the points reach beyond its r range."""
    seg = solution.segmentation
    xy = np.vstack([pts[:, :2], seg.a[:, :2], seg.b[:, :2]])
    r_hi = float(np.linalg.norm(xy.max(axis=0) - xy.min(axis=0)))
    table = getattr(solution, "_grade_table", None)
    if table is None or table.soil is not solution.soil or table.r_max_m < r_hi:
        table = build_grade_table(solution.soil, seg.a, seg.b, seg.radius, max(2.0 * r_hi, 1.0))
        object.__setattr__(solution, "_grade_table", table)
    return table


def surface_potential(solution, points, chunk: int = 512, method: str | None = None) -> np.ndarray:
    """Earth potential at ``points`` from the solution's leakage currents, by the method that
    ``resolve_method`` selects (the fast table for layered soils at grade)."""
    pts = np.atleast_2d(np.asarray(points, dtype=float))
    seg = solution.segmentation
    leak = solution.leakage_a
    how = resolve_method(solution, pts, method)
    out = np.empty(pts.shape[0], dtype=np.result_type(leak, float))
    table = _table_for(solution, pts) if how == "layered_tabulated" else None
    for k in range(0, pts.shape[0], chunk):
        blk = pts[k : k + chunk]
        if table is not None:
            mat = grade_line_potential(table, blk, seg.a, seg.b, seg.radius)
        else:
            mat = solution.soil.line_potential(blk, seg.a, seg.b, seg.radius)
        out[k : k + chunk] = mat @ leak
    return out
