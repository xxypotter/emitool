"""Performance acceptance of the grounding solver: the IEEE 80 B.1 grid (70 m x 70 m, 7 m
spacing, 0.5 m deep, 770 segments at 2 m) solved with the compiled kernels

* in a two-layer soil of the |K| = 0.6 class (image series, 2 x 52 + 1 orders) in under 10 s,
* in the invented five-layer soil of ``examples/pole_ground_multilayer.toml`` (digital-filter
  kernel) in under 60 s.

The numpy reference path took 62 s for the two-layer case (measured 2026-11-06) and 190 s for the
five-layer case (measured 2026-12-08). Timings are wall-clock on the machine running the suite,
after a warm-up solve that absorbs the JIT compilation (cached on disk by numba after the first
run). The coarse compiled solve is checked against the coarse numpy solve, and the fine
resistances against physical brackets; the five-layer resistance is also pinned at its present
value (0.752230 ohm within 1e-5, measured 2026-12-08), a regression pin rather than an acceptance
bound, since the bracket's width follows the soil's contrast.
"""

from __future__ import annotations

import time
import tomllib

import numpy as np
import pytest

from emitool.engine.geometry import Polyline
from emitool.engine.grounding import fields, greens, mom
from emitool.engine.models import SoilModel

pytestmark = [pytest.mark.slow, pytest.mark.skipif(not greens.numba_available(), reason="numba (fast extra) not installed")]


def b1_grid(radius_m: float = 0.005) -> list[mom.Electrode]:
    els = []
    for i, x in enumerate(np.linspace(0.0, 70.0, 11)):
        els.append(mom.Electrode(f"x{i}", Polyline(np.array([[x, 0.0, -0.5], [x, 70.0, -0.5]])), radius_m))
    for j, y in enumerate(np.linspace(0.0, 70.0, 11)):
        els.append(mom.Electrode(f"y{j}", Polyline(np.array([[0.0, y, -0.5], [70.0, y, -0.5]])), radius_m))
    return els


def five_layer_soil(examples_dir) -> SoilModel:
    raw = tomllib.loads((examples_dir / "pole_ground_multilayer.toml").read_text(encoding="utf-8"))
    return SoilModel(tuple(float(r) for r in raw["soil"]["rho_ohm_m"]), tuple(float(t) for t in raw["soil"]["thickness_m"]))


def _timed_solve(els, soil, seg_m):
    t0 = time.perf_counter()
    sol = mom.solve_grounding(els, soil, 1908.0, max_segment_m=seg_m)
    return sol, time.perf_counter() - t0


def test_b1_grid_two_layer_under_10_s(record_property):
    soil = SoilModel((100.0, 400.0), (2.0,))  # K = +0.6, grid in the top layer: image series
    els = b1_grid()
    greens.set_backend("numba")
    try:
        warm, _ = _timed_solve(els, soil, 14.0)  # 110 segments: compiles and caches the kernels
        sol, dt = _timed_solve(els, soil, 2.0)
        greens.set_backend("numpy")
        ref, dt_ref = _timed_solve(els, soil, 14.0)
    finally:
        greens.set_backend("auto")
    assert sol.segmentation.n == 770 and sol.soil.kind == "two_layer" and sol.soil.n_orders == 105
    record_property("two_layer_770_segments_s", round(dt, 2))
    record_property("two_layer_110_segments_numpy_s", round(dt_ref, 2))
    # coarse compiled solve equals the coarse numpy solve; the fine solve lies below it
    assert warm.resistance_ohm == pytest.approx(ref.resistance_ohm, rel=1e-10)
    assert 0.0 < sol.resistance_ohm < warm.resistance_ohm
    assert dt < 10.0, f"two-layer B.1 grid took {dt:.1f} s (target < 10 s)"


def test_b1_grid_five_layer_under_60_s(examples_dir, record_property):
    soil = five_layer_soil(examples_dir)
    els = b1_grid()
    greens.set_backend("numba")
    try:
        warm, _ = _timed_solve(els, soil, 14.0)
        sol, dt = _timed_solve(els, soil, 2.0)
    finally:
        greens.set_backend("auto")
    assert sol.segmentation.n == 770 and sol.soil.kind == "layered" and sol.soil.n_layers == 5
    record_property("five_layer_770_segments_s", round(dt, 2))
    # the 0.5 m grid depth lies in the 400 ohm-m second layer over 1200 / 350 / 30 ohm-m: the
    # resistance must sit between the uniform-soil B.1 values for the lowest and highest layer (a
    # gross physical check whose width follows the soil's 40:1 contrast)
    r_uniform_30 = 2.645 * 30.0 / 400.0
    r_uniform_1200 = 2.645 * 1200.0 / 400.0
    assert r_uniform_30 < sol.resistance_ohm < r_uniform_1200
    # regression pin of the present state (not acceptance): 0.7522298 ohm on 2026-12-08
    assert sol.resistance_ohm == pytest.approx(0.752230, rel=1e-5)
    assert sol.resistance_ohm < warm.resistance_ohm * 1.02
    assert dt < 60.0, f"five-layer B.1 grid took {dt:.1f} s (target < 60 s)"


def test_b1_grid_five_layer_surface_grid_under_10_s(examples_dir, record_property):
    """The 71 x 71 surface grid with its two stride grids (15 123 points) over the 770-segment
    B.1 grid in the five-layer soil through the grade-level table in under 10 s with the compiled
    kernels (the direct layered kernel takes 77 s on a 16-thread machine), agreeing with the
    direct path to 1e-6 point by point and in the touch and step maxima."""
    soil = five_layer_soil(examples_dir)
    els = b1_grid()
    x = np.linspace(0.0, 70.0, 71)
    greens.set_backend("numba")
    try:
        warm, _ = _timed_solve(els, soil, 14.0)
        fields.surface_grid(warm, x[::10], x[::10])  # compiles and caches the table kernel
        fields.surface_grid(warm, x[::10], x[::10], method="direct")
        sol, dt_solve = _timed_solve(els, soil, 2.0)
        t0 = time.perf_counter()
        fast = fields.surface_grid(sol, x, x, stride_m=1.0)
        dt = time.perf_counter() - t0
        t0 = time.perf_counter()
        direct = fields.surface_grid(sol, x, x, stride_m=1.0, method="direct")
        dt_direct = time.perf_counter() - t0
    finally:
        greens.set_backend("auto")
    assert sol.segmentation.n == 770 and sol.soil.kind == "layered"
    assert fast.method == "layered_tabulated" and direct.method == "layered_direct"
    record_property("five_layer_770_segments_solve_s", round(dt_solve, 2))
    record_property("surface_71x71_tabulated_s", round(dt, 2))
    record_property("surface_71x71_direct_s", round(dt_direct, 2))
    worst = float(np.max(np.abs(fast.potential_v - direct.potential_v) / direct.potential_v))
    record_property("surface_worst_relative_deviation", worst)
    assert worst < 1e-6
    assert np.max(np.abs(fast.step_v - direct.step_v) / direct.step_v) < 1e-6
    assert fast.touch_max_v == pytest.approx(direct.touch_max_v, rel=1e-6)
    assert fast.step_max_v == pytest.approx(direct.step_max_v, rel=1e-6)
    # the square grid holds tied touch maxima that roundoff orders differently between the paths:
    # the direct touch voltage at the table's argmax must itself be the direct maximum to 1e-6
    assert direct.touch_v.flat[int(np.argmax(fast.touch_v))] == pytest.approx(direct.touch_max_v, rel=1e-6)
    assert dt < 10.0, f"71 x 71 surface grid took {dt:.1f} s through the table (target < 10 s)"
