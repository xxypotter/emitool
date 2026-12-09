"""Grade-level fast path of the N-layer Green's function.

Through the full digital-filter kernel a surface grid over a grounding solution in a layered soil
costs one filter sum per (observation point, segment, Gauss point) triple. The fast path
tabulates the smooth remainder of the kernel for observation points at grade (z = 0) on a
log-spaced horizontal-distance grid and on the source depths of the segmentation, interpolates
(cubic in log r, cubic in depth) and keeps the closed-form singular terms exact.

Acceptance: the fast surface potentials agree with the direct layered path to 1e-6 relative,
point by point, on the pole example of ``examples/pole_ground_multilayer.toml`` (12 m grid,
frequency-domain and LF solves) and on the IEEE 80 B.1 grid in the same five-layer soil; touch
and step maxima to 1e-6; the same 1e-6 on deep and sloping conductors (a 30 m rod and a 0.4 to
15 m slope in three-layer soils, a 1 to 5 m slope in the five-layer soil), whose layers take the
graded depth grid since the adaptive source quadrature of ``LayeredSoil.source_pieces`` places
Gauss points anywhere along a vertical or sloping segment (layers of horizontal segments keep
their distinct depths exactly); the compiled and the numpy evaluations of the table agree to
1e-10; uniform soils and two-layer soils that use the image series keep that path; the direct
path can be forced by argument or by ``EMITOOL_SURFACE_METHOD``; the chosen method is recorded
in the summaries.
"""

from __future__ import annotations

import numpy as np
import pytest

from emitool.engine.geometry import Polyline
from emitool.engine.grounding import fields, greens, mom, surface
from emitool.engine.models import SoilModel
from emitool.results import store

FIVE_LAYER = SoilModel((100.0, 400.0, 1200.0, 350.0, 30.0), (0.4, 0.25, 0.2, 6.0))  # invented, examples/pole_ground_multilayer.toml
needs_numba = pytest.mark.skipif(not greens.numba_available(), reason="numba (fast extra) not installed")


def pole_electrodes() -> list[mom.Electrode]:
    """The ring and the two rods of examples/pole_ground_multilayer.toml."""
    ring = np.array([[-1.0, -1.0, -0.5], [1.0, -1.0, -0.5], [1.0, 1.0, -0.5], [-1.0, 1.0, -0.5], [-1.0, -1.0, -0.5]])
    return [
        mom.Electrode("ring", Polyline(ring), 0.0067, 5.8e7, 1.0),
        mom.Electrode("rod_a", Polyline(np.array([[-1.0, -1.0, -0.5], [-1.0, -1.0, -3.548]])), 0.0079, 5.8e7, 1.0),
        mom.Electrode("rod_b", Polyline(np.array([[1.0, 1.0, -0.5], [1.0, 1.0, -3.548]])), 0.0079, 5.8e7, 1.0),
    ]


def b1_electrodes(radius_m: float = 0.005) -> list[mom.Electrode]:
    els = []
    for i, x in enumerate(np.linspace(0.0, 70.0, 11)):
        els.append(mom.Electrode(f"x{i}", Polyline(np.array([[x, 0.0, -0.5], [x, 70.0, -0.5]])), radius_m))
    for j, y in enumerate(np.linspace(0.0, 70.0, 11)):
        els.append(mom.Electrode(f"y{j}", Polyline(np.array([[0.0, y, -0.5], [70.0, y, -0.5]])), radius_m))
    return els


def rel_err(got: np.ndarray, want: np.ndarray, floor: float = 0.0) -> float:
    """Largest point-by-point relative deviation (complex arrays by magnitude of the difference);
    ``floor`` (a fraction of the largest magnitude) protects entries that are exactly zero by
    symmetry, for example step voltages across a line of mirror symmetry."""
    assert got.shape == want.shape and np.all(np.isfinite(got))
    scale = np.maximum(np.abs(want), floor * np.max(np.abs(want)))
    return float(np.max(np.abs(got - want) / scale))


def assert_same_extrema(fast: fields.SurfaceGrid, direct: fields.SurfaceGrid, rel: float = 1e-6) -> None:
    """Touch and step maxima agree to ``rel`` and each path's argmax is a maximum of the other to
    ``rel`` (symmetric electrodes hold tied maxima that roundoff orders differently)."""
    for name in ("touch_v", "step_v"):
        f, d = getattr(fast, name), getattr(direct, name)
        assert np.max(f) == pytest.approx(np.max(d), rel=rel)
        assert d.flat[int(np.argmax(f))] == pytest.approx(np.max(d), rel=rel)
        assert f.flat[int(np.argmax(d))] == pytest.approx(np.max(f), rel=rel)


@pytest.fixture(scope="module")
def pole_freq():
    return mom.solve_grounding_frequency(pole_electrodes(), FIVE_LAYER, 60.0, injection_a=1500.0, injection_point=[-1.0, -1.0, -0.5], max_segment_m=0.5)


@pytest.fixture(scope="module")
def pole_lf():
    return mom.solve_grounding(pole_electrodes(), FIVE_LAYER, 1500.0, max_segment_m=0.5)


def _grid_12m():
    return np.arange(-6.0, 6.0 + 1e-9, 0.5), np.arange(-6.0, 6.0 + 1e-9, 0.5)


# --------------------------------------------------------------------------------------
# Accuracy against the direct layered path
# --------------------------------------------------------------------------------------
def test_pole_example_frequency_domain_matches_direct_to_1e6(pole_freq):
    x, y = _grid_12m()
    assert pole_freq.soil.kind == "layered"
    fast = fields.surface_grid(pole_freq, x, y, stride_m=1.0)
    direct = fields.surface_grid(pole_freq, x, y, stride_m=1.0, method="direct")
    assert fast.method == "layered_tabulated" and direct.method == "layered_direct"
    assert rel_err(fast.potential_v, direct.potential_v) < 1e-6
    assert rel_err(fast.touch_v, direct.touch_v) < 1e-6
    assert_same_extrema(fast, direct)
    # the complex potentials themselves, not only their magnitudes
    pts = fields._points(x, y)
    assert rel_err(pole_freq.surface_potential(pts), pole_freq.surface_potential(pts, method="direct")) < 1e-6


def test_pole_example_lf_matches_direct_to_1e6(pole_lf):
    x, y = _grid_12m()
    fast = fields.surface_grid(pole_lf, x, y, stride_m=1.0)
    direct = fields.surface_grid(pole_lf, x, y, stride_m=1.0, method="direct")
    assert fast.method == "layered_tabulated"
    assert rel_err(fast.potential_v, direct.potential_v) < 1e-6
    assert fast.touch_max_v == pytest.approx(direct.touch_max_v, rel=1e-6)
    assert fast.step_max_v == pytest.approx(direct.step_max_v, rel=1e-6)
    # a line profile at grade also takes the fast path (default) and agrees with the profile
    # through the direct kernel (method="direct"), which equals the direct surface potential
    d_fast, p_fast = fields.profile(pole_lf, [-8.0, -3.0, 0.0], [8.0, 3.0, 0.0], 41)
    d_dir, p_dir = fields.profile(pole_lf, [-8.0, -3.0, 0.0], [8.0, 3.0, 0.0], 41, method="direct")
    assert np.array_equal(d_fast, d_dir)
    p_ref = pole_lf.surface_potential(np.column_stack([np.linspace(-8, 8, 41), np.linspace(-3, 3, 41), np.zeros(41)]), method="direct")
    assert rel_err(p_dir, p_ref) < 1e-12  # same kernel, points formed differently (roundoff)
    assert not np.array_equal(p_fast, p_ref)  # two different evaluations, not the same call twice
    assert rel_err(p_fast, p_ref) < 1e-6


def test_b1_grid_five_layer_matches_direct_to_1e6():
    """The B.1 grid (coarse, 110 segments) in the five-layer soil; the 770-segment grid and its
    71 x 71 surface are the benchmark entry in tests/benchmark/test_grounding_performance.py."""
    sol = mom.solve_grounding(b1_electrodes(), FIVE_LAYER, 1908.0, max_segment_m=14.0)
    assert sol.segmentation.n == 110 and sol.soil.kind == "layered"
    x = np.linspace(0.0, 70.0, 15)
    fast = fields.surface_grid(sol, x, x, stride_m=1.0)
    direct = fields.surface_grid(sol, x, x, stride_m=1.0, method="direct")
    assert rel_err(fast.potential_v, direct.potential_v) < 1e-6
    assert rel_err(fast.step_v, direct.step_v) < 1e-6
    assert fast.touch_max_v == pytest.approx(direct.touch_max_v, rel=1e-6)
    assert fast.step_max_v == pytest.approx(direct.step_max_v, rel=1e-6)
    # far outside the electrode (beyond the table range of the first call: the table grows)
    far = np.array([[300.0, 0.0, 0.0], [0.0, -250.0, 0.0], [500.0, 500.0, 0.0]])
    assert rel_err(sol.surface_potential(far), sol.surface_potential(far, method="direct")) < 1e-6


def _grids_agree(sol, x, y) -> tuple[fields.SurfaceGrid, fields.SurfaceGrid]:
    """Fast and direct surface grids (potential, step grid, touch and step maxima) to 1e-6."""
    fast = fields.surface_grid(sol, x, y, stride_m=1.0)
    direct = fields.surface_grid(sol, x, y, stride_m=1.0, method="direct")
    assert fast.method == "layered_tabulated" and direct.method == "layered_direct"
    assert rel_err(fast.potential_v, direct.potential_v) < 1e-6
    assert rel_err(fast.step_v, direct.step_v, floor=1e-6) < 1e-6
    assert_same_extrema(fast, direct)
    return fast, direct


def test_depth_grid_follows_the_smoothness_scale():
    """Geometric nodes with the ratio exp(ln 10 / 200) below the first layer (scale z_s), uniform
    nodes ln 10 / 200 first-layer thicknesses apart in the first layer (scale h_1), at least the
    cubic stencil, never denser than needed."""
    soil = greens.LayeredSoil.from_model(SoilModel((100.0, 300.0, 50.0), (0.3, 0.5)))
    step = np.log(10.0) / surface.DEPTH_POINTS_PER_DECADE
    z = surface.depth_grid(soil, 2, 1.0, 30.0)
    assert z[0] == 1.0 and z[-1] == 30.0 and z.size == int(np.ceil(np.log(30.0) / step)) + 1 == 297
    ratios = z[1:] / z[:-1]
    assert np.allclose(ratios, ratios[0]) and ratios[0] <= np.exp(step) and ratios[0] > np.exp(step * 0.99)
    z0 = surface.depth_grid(soil, 0, 0.02, 0.28)
    assert z0[0] == 0.02 and z0[-1] == 0.28 and z0.size == int(np.ceil(0.26 / (step * 0.3))) + 1 == 77
    assert np.allclose(np.diff(z0), np.diff(z0)[0]) and np.diff(z0)[0] <= step * 0.3
    assert surface.depth_grid(soil, 1, 0.4, 0.4001).size == 4 and surface.depth_grid(soil, 0, 0.1, 0.1).size == 4
    assert surface.depth_grid(soil, 2, 1.0, 30.0, 100).size == 149  # half the density, half the nodes
    with pytest.raises(ValueError, match="positive"):
        surface.depth_grid(soil, 1, 0.0, 1.0)
    with pytest.raises(ValueError, match="points_per_decade"):
        surface.depth_grid(soil, 1, 0.5, 1.0, 3)


def test_many_distinct_source_depths_use_the_graded_depth_grid():
    """A sloping wire in the five-layer soil: under the adaptive source quadrature a sloping
    segment has no finite set of Gauss-point depths, so the table takes the geometric grid
    spanning the end depths of the layer-3 segments (1.0 to 5.0 m) and interpolates in depth,
    while the horizontal wire's layer keeps its single depth exactly; both agree with the direct
    path to 1e-6."""
    els = [
        mom.Electrode("slope", Polyline(np.array([[-5.0, 0.0, -1.0], [5.0, 0.0, -5.0]])), 0.008),
        mom.Electrode("wire", Polyline(np.array([[-3.0, 2.0, -0.5], [3.0, 2.0, -0.5]])), 0.006),
    ]
    sol = mom.solve_grounding(els, FIVE_LAYER, 500.0, max_segment_m=0.25)
    seg = sol.segmentation
    x, y = _grid_12m()
    _grids_agree(sol, x, y)
    table = sol._grade_table
    assert isinstance(table, surface.GradeTable)
    layers = sol.soil.layer_of(seg.mid[:, 2])
    assert set(layers) == {1, 3}
    _depth_nodes_as_designed(sol, 3)
    assert table.n_z[3] > surface.MAX_DEPTH_NODES
    assert table.depth_exact[1] and table.n_z[1] == 1


def _depth_nodes_as_designed(sol, layer: int) -> None:
    """The layer holds a vertical or sloping segment: the table's depth nodes are the graded grid
    of ``surface.depth_grid`` spanning the end depths of the layer's segments (never the exact
    flag, since the adaptive source quadrature puts Gauss points anywhere along a segment)."""
    seg = sol.segmentation
    table = sol._grade_table
    layers = sol.soil.layer_of(seg.mid[:, 2])
    za, zb = -seg.a[layers == layer, 2], -seg.b[layers == layer, 2]
    assert np.any(za != zb)
    grid = surface.depth_grid(sol.soil, layer, float(min(za.min(), zb.min())), float(max(za.max(), zb.max())))
    assert not bool(table.depth_exact[layer]) and table.n_z[layer] == grid.size >= 4
    assert np.array_equal(table.depth_nodes[layer], grid)


@pytest.mark.parametrize("max_segment_m, n_segments", [(0.5, 60), (0.25, 119)])
def test_deep_rod_three_layer_soil(max_segment_m, n_segments):
    """A 30 m vertical rod in SoilModel((100, 300, 50), (0.3, 0.5)): the rod pieces of the second
    layer (0.5 to 0.8 m) and of the bottom layer (0.8 to 30 m) go on the graded depth grids
    spanning those depths (uniform in the first layer's scale, geometric below), whatever the
    segment length. A uniform 128-node depth grid misses 1e-6 here by up to 1.07 times on the
    potential and 7.5 times on the step maximum (measured 2026-12-08)."""
    soil = SoilModel((100.0, 300.0, 50.0), (0.3, 0.5))
    rod = mom.Electrode("rod", Polyline(np.array([[0.0, 0.0, -0.5], [0.0, 0.0, -30.0]])), 0.008)
    sol = mom.solve_grounding([rod], soil, 1000.0, max_segment_m=max_segment_m)
    assert sol.segmentation.n == n_segments
    x, y = _grid_12m()
    _grids_agree(sol, x, y)
    table = sol._grade_table
    assert table.n_z[0] == 0
    _depth_nodes_as_designed(sol, 1)
    _depth_nodes_as_designed(sol, 2)
    assert table.n_z[2] > surface.MAX_DEPTH_NODES


@pytest.mark.parametrize("max_segment_m", [0.25, 0.125])
def test_sloping_conductor_three_layer_soil(max_segment_m):
    """A conductor sloping from 0.4 to 15 m depth plus a horizontal wire at 0.5 m, all in the
    20 m thick second layer of SoilModel((300, 100, 50), (0.3, 20.0)): the layer takes the
    geometric depth grid spanning 0.4 to 15 m at either segment length. A uniform 128-node depth
    grid misses 1e-6 here by 1.7 times on the potential and up to 21 times on the step grid
    (measured 2026-12-08)."""
    soil = SoilModel((300.0, 100.0, 50.0), (0.3, 20.0))
    els = [
        mom.Electrode("slope", Polyline(np.array([[-5.0, 0.0, -0.4], [5.0, 0.0, -15.0]])), 0.008),
        mom.Electrode("wire", Polyline(np.array([[-3.0, 2.0, -0.5], [3.0, 2.0, -0.5]])), 0.006),
    ]
    sol = mom.solve_grounding(els, soil, 500.0, max_segment_m=max_segment_m)
    x, y = _grid_12m()
    _grids_agree(sol, x, y)
    pts = fields._points(x, y)
    assert rel_err(sol.surface_potential(pts), sol.surface_potential(pts, method="direct")) < 1e-6
    table = sol._grade_table
    assert list(table.n_z[[0, 2]]) == [0, 0]
    _depth_nodes_as_designed(sol, 1)
    assert table.n_z[1] > surface.MAX_DEPTH_NODES


# --------------------------------------------------------------------------------------
# Table structure, compiled path, references
# --------------------------------------------------------------------------------------
def test_table_takes_the_graded_depth_nodes_of_the_pole(pole_lf):
    x, y = _grid_12m()
    pole_lf.surface_potential(fields._points(x, y))
    t = pole_lf._grade_table
    # the ring at 0.5 m shares layer 1 with the first rod pieces, layers 2 and 3 hold rod pieces
    # only: every layer with segments has a vertical one and takes the graded grid
    assert list(t.n_z[[0, 4]]) == [0, 0]
    for k in (1, 2, 3):
        _depth_nodes_as_designed(pole_lf, k)
    assert t.table.shape == (5, t.n_r, int(t.n_z.max())) and t.points_per_decade == surface.POINTS_PER_DECADE
    assert t.r_min_m == pytest.approx(0.0067) and t.r_max_m >= np.hypot(7.0, 7.0)
    # the tabulated secondary kernel at a node reproduces the numpy reference kernel to roundoff
    # (the filter sum of one pair and of a block of pairs accumulate in different orders) when the
    # table is filled by it, and to roundoff when the compiled kernel fills it
    k = 3
    r_k = np.exp(t.u0 + 17 * t.du)
    want = pole_lf.soil._secondary_pairs(np.array([r_k]), np.array([0.0]), np.array([t.depth_nodes[k][5]]), np.array([0]), np.array([k]))[0]
    seg = pole_lf.segmentation
    t_np = surface.build_grade_table(pole_lf.soil, seg.a, seg.b, seg.radius, t.r_max_m, pole_lf.soil.n_src_gauss, backend="numpy")
    assert t_np.table[k, 17, 5] == pytest.approx(want, rel=1e-14) and np.array_equal(t_np.z_nodes, t.z_nodes, equal_nan=True)
    assert t.table[k, 17, 5] == pytest.approx(want, rel=1e-12)
    if greens.numba_available():
        t_nb = surface.build_grade_table(pole_lf.soil, seg.a, seg.b, seg.radius, t.r_max_m, pole_lf.soil.n_src_gauss, backend="numba")
        assert np.allclose(t_nb.table, t_np.table, rtol=1e-12, atol=1e-12 * np.max(np.abs(t_np.table)))
        assert np.max(np.abs(t_nb.table - t_np.table)) > 0.0  # two fills, not one copied


@needs_numba
def test_compiled_table_evaluation_equals_numpy(pole_lf):
    seg = pole_lf.segmentation
    rng = np.random.default_rng(5)
    obs = np.column_stack([rng.uniform(-7, 7, 60), rng.uniform(-7, 7, 60), np.zeros(60)])
    obs[:3, :2] = seg.mid[:3, :2]  # points right above segments (clamped radius)
    table = surface.build_grade_table(pole_lf.soil, seg.a, seg.b, seg.radius, 30.0, pole_lf.soil.n_src_gauss)
    fast = surface.grade_line_potential(table, obs, seg.a, seg.b, seg.radius, backend="numba")
    ref = surface.grade_line_potential(table, obs, seg.a, seg.b, seg.radius, backend="numpy")
    assert fast.shape == ref.shape == (60, seg.n)
    assert np.allclose(fast, ref, rtol=1e-10, atol=1e-10 * np.max(np.abs(ref)))
    # and both against the direct kernel (both backends) to 1e-6 per matrix entry
    direct = pole_lf.soil.line_potential(obs, seg.a, seg.b, seg.radius, backend="numpy")
    assert rel_err(ref, direct) < 1e-6
    assert rel_err(pole_lf.soil.line_potential(obs, seg.a, seg.b, seg.radius, backend="numba"), direct) < 1e-10


def test_image_soils_keep_their_closed_form_path():
    els = b1_electrodes()
    pts = fields._points(np.linspace(0.0, 70.0, 8), np.linspace(0.0, 70.0, 8))
    for soil in (SoilModel.uniform(400.0), SoilModel((100.0, 400.0), (2.0,))):
        sol = mom.solve_grounding(els, soil, 1908.0, max_segment_m=14.0)
        assert sol.soil.kind in ("uniform", "two_layer")
        assert surface.resolve_method(sol, pts) == "image"
        want = sol.soil.line_potential(pts, sol.segmentation.a, sol.segmentation.b, sol.segmentation.radius) @ sol.leakage_a
        assert np.array_equal(sol.surface_potential(pts), want)
        assert fields.surface_grid(sol, np.linspace(0.0, 70.0, 8), np.linspace(0.0, 70.0, 8)).method == "image"
        with pytest.raises(ValueError, match="layered"):
            sol.surface_potential(pts, method="tabulated")


def test_method_switch_argument_and_environment(pole_lf, monkeypatch):
    x, y = _grid_12m()
    pts = fields._points(x, y)
    below = pts.copy()
    below[:, 2] = -0.2
    assert surface.resolve_method(pole_lf, pts) == "layered_tabulated"
    assert surface.resolve_method(pole_lf, below) == "layered_direct"  # not at grade: direct kernel
    assert surface.resolve_method(pole_lf, pts, "direct") == "layered_direct"
    with pytest.raises(ValueError, match="grade"):
        pole_lf.surface_potential(below, method="tabulated")
    with pytest.raises(ValueError, match="method"):
        pole_lf.surface_potential(pts, method="fourier")
    direct_values = pole_lf.surface_potential(pts, method="direct")
    monkeypatch.setenv("EMITOOL_SURFACE_METHOD", "direct")
    assert surface.resolve_method(pole_lf, pts) == "layered_direct"
    assert np.array_equal(pole_lf.surface_potential(pts), direct_values)
    assert fields.surface_grid(pole_lf, x, y).method == "layered_direct"
    monkeypatch.setenv("EMITOOL_SURFACE_METHOD", "tabulated")
    assert surface.resolve_method(pole_lf, pts) == "layered_tabulated"
    monkeypatch.setenv("EMITOOL_SURFACE_METHOD", "fast")
    with pytest.raises(ValueError, match="EMITOOL_SURFACE_METHOD"):
        surface.resolve_method(pole_lf, pts)


def test_summary_records_the_surface_method(pole_lf, examples_dir):
    x, y = _grid_12m()
    grid = fields.surface_grid(pole_lf, x, y)
    s = store.grounding_summary(pole_lf, [("surface", grid)])
    assert s["surface_method"] == "layered_tabulated" and s["grids"][0]["method"] == "layered_tabulated"
    assert store.grounding_summary(pole_lf, [("surface", fields.surface_grid(pole_lf, x, y, method="direct"))])["surface_method"] == "layered_direct"
    assert store.grounding_summary(pole_lf)["surface_method"] is None
    # through the CLI executor on the example files
    from emitool.cli.main import _execute
    from emitool.io import loader

    for name, want in (("pole_ground_multilayer.toml", "layered_tabulated"), ("ieee80_b1_grid.toml", "image")):
        loaded = loader.load_case(examples_dir / name)
        summary, _ds, _prov = _execute(loaded, loader.to_engine(loaded), store.new_run_id())
        assert summary["surface_method"] == want
