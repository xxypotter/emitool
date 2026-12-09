"""Compiled (numba) path of the grounding Green's functions against the numpy reference path.

Acceptance: the compiled kernels must reproduce the numpy path to 1e-10 relative for the
two-layer image series (ImageSoil) and the N-layer digital-filter kernel (LayeredSoil), for point
and line sources, with observation points and segments in every layer. The numpy path is the
reference; when numba is not installed the compiled path is absent and the solver falls back to
numpy, which these tests check as well.
"""

from __future__ import annotations

import numpy as np
import pytest

from emitool.engine.grounding import greens
from emitool.engine.models import SoilModel

needs_numba = pytest.mark.skipif(not greens.numba_available(), reason="numba (fast extra) not installed")

FIVE_LAYER = SoilModel((100.0, 400.0, 1200.0, 350.0, 30.0), (0.4, 0.25, 0.2, 6.0))  # invented, examples/pole_ground_multilayer.toml


def _points(rng, n, z_lo, z_hi, span=8.0):
    return np.column_stack([rng.uniform(-span, span, n), rng.uniform(-span, span, n), rng.uniform(z_lo, z_hi, n)])


def _layer_bounds(soil: greens.LayeredSoil, tail=8.0):
    tops = np.concatenate([[0.0], soil.interfaces])
    bottoms = np.concatenate([soil.interfaces, [soil.interfaces[-1] + tail]])
    return list(zip(tops, bottoms, strict=True))


def _points_in_every_layer(rng, soil, per_layer):
    return np.vstack([_points(rng, per_layer, -(b - 1e-3), -(t + 1e-3)) for t, b in _layer_bounds(soil)])


def _segments_in_every_layer(rng, soil: greens.LayeredSoil, per_layer=3, max_len=1.0):
    """Short segments that each lie within one layer (horizontal and sloping)."""
    a_list, b_list = [], []
    for t, b in _layer_bounds(soil):
        for _ in range(per_layer):
            z0 = -rng.uniform(t + 0.02 * (b - t), b - 0.02 * (b - t))
            start = np.array([rng.uniform(-6, 6), rng.uniform(-6, 6), z0])
            d = rng.uniform(-1, 1, 3)
            d[2] *= 0.1 * (b - t) / max_len
            d = d / np.linalg.norm(d) * rng.uniform(0.2, max_len)
            end = start + d
            end[2] = float(np.clip(end[2], -b + 1e-3, -t - 1e-3))
            a_list.append(start)
            b_list.append(end)
    return np.array(a_list), np.array(b_list)


def _compare(got, want, rtol):
    assert got.shape == want.shape
    assert np.all(np.isfinite(got))
    scale = np.max(np.abs(want))
    worst = float(np.max(np.abs(got - want) / np.maximum(np.abs(want), 1e-300)))
    assert np.allclose(got, want, rtol=rtol, atol=rtol * scale), worst


def test_backend_selection_and_fallback(monkeypatch):
    assert greens.active_backend() in ("numpy", "numba")
    monkeypatch.setattr(greens, "_BACKEND", "numpy")
    assert greens.active_backend() == "numpy"
    with pytest.raises(ValueError):
        greens.set_backend("fortran")
    if greens.numba_available():
        greens.set_backend("numba")
        assert greens.active_backend() == "numba"
        greens.set_backend("auto")
        assert greens.active_backend() == "numba"
    else:
        with pytest.raises(RuntimeError):
            greens.set_backend("numba")
        greens.set_backend("auto")
        assert greens.active_backend() == "numpy"
    # a soil object answers the numpy path on request whatever the global setting
    soil = greens.from_soil_model(SoilModel.uniform(100.0))
    obs = np.array([[1.0, 0.0, -0.3]])
    src = np.array([[0.0, 0.0, -0.5]])
    want = 100.0 / (4 * np.pi) * (1 / np.sqrt(1 + 0.04) + 1 / np.sqrt(1 + 0.64))
    assert soil.point_potential(obs, src, backend="numpy")[0, 0] == pytest.approx(want, rel=1e-12)


@needs_numba
def test_image_soil_compiled_equals_numpy():
    rng = np.random.default_rng(7)
    soil = greens.from_soil_model(SoilModel((100.0, 400.0), (2.0,)), tol=1e-9)  # |K| = 0.6, 105 image orders
    assert soil.kind == "two_layer" and soil.n_orders > 50
    obs = _points(rng, 25, -1.95, -0.02)
    src = _points(rng, 17, -1.95, -0.02)
    for radius in (0.0, 0.01):
        _compare(soil.point_potential(obs, src, radius, backend="numba"), soil.point_potential(obs, src, radius, backend="numpy"), 1e-10)
    a = _points(rng, 19, -1.8, -0.2)
    b = a + np.column_stack([rng.uniform(-2, 2, 19), rng.uniform(-2, 2, 19), rng.uniform(-0.1, 0.1, 19)])
    radii = rng.uniform(0.004, 0.02, 19)
    _compare(soil.line_potential(obs, a, b, radii, backend="numba"), soil.line_potential(obs, a, b, radii, backend="numpy"), 1e-10)
    # scalar radius broadcast and observation points on the segments themselves (self terms)
    mid = 0.5 * (a + b)
    _compare(soil.line_potential(mid, a, b, 0.005, backend="numba"), soil.line_potential(mid, a, b, 0.005, backend="numpy"), 1e-10)
    # uniform soil (one image order)
    uni = greens.from_soil_model(SoilModel.uniform(250.0))
    _compare(uni.line_potential(obs, a, b, radii, backend="numba"), uni.line_potential(obs, a, b, radii, backend="numpy"), 1e-10)


@needs_numba
def test_layered_soil_compiled_equals_numpy_every_layer_pair():
    rng = np.random.default_rng(11)
    soil = greens.LayeredSoil.from_model(FIVE_LAYER)
    obs = _points_in_every_layer(rng, soil, 4)
    src = _points_in_every_layer(rng, soil, 3)
    assert set(soil.layer_of(obs[:, 2])) == set(range(5)) and set(soil.layer_of(src[:, 2])) == set(range(5))
    for radius in (0.0, 0.0079):
        _compare(soil.point_potential(obs, src, radius, backend="numba"), soil.point_potential(obs, src, radius, backend="numpy"), 1e-10)
    a, b = _segments_in_every_layer(rng, soil)
    assert set(soil.layer_of(0.5 * (a[:, 2] + b[:, 2]))) == set(range(5))
    radii = rng.uniform(0.004, 0.02, a.shape[0])
    _compare(soil.line_potential(obs, a, b, radii, backend="numba"), soil.line_potential(obs, a, b, radii, backend="numpy"), 1e-10)
    # Galerkin-type observation points on the segments themselves
    on = a + rng.uniform(0.0, 1.0, (a.shape[0], 1)) * (b - a)
    _compare(soil.line_potential(on, a, b, radii, backend="numba"), soil.line_potential(on, a, b, radii, backend="numpy"), 1e-10)


@needs_numba
def test_two_layer_layered_kernel_compiled_equals_numpy():
    """Two-layer soil through the digital-filter kernel (electrodes crossing the interface)."""
    rng = np.random.default_rng(3)
    soil = greens.LayeredSoil.from_model(SoilModel((100.0, 25.0), (1.5,)))
    obs = _points(rng, 10, -4.0, -0.05)
    a = _points(rng, 6, -3.0, -1.6)
    b = a + np.array([0.0, 0.0, -0.8])
    a2 = _points(rng, 6, -1.4, -0.1)
    b2 = a2 + np.array([0.7, -0.4, 0.0])
    aa, bb = np.vstack([a, a2]), np.vstack([b, b2])
    _compare(soil.line_potential(obs, aa, bb, 0.008, backend="numba"), soil.line_potential(obs, aa, bb, 0.008, backend="numpy"), 1e-10)
    _compare(soil.point_potential(obs, aa, 0.0, backend="numba"), soil.point_potential(obs, aa, 0.0, backend="numpy"), 1e-10)


@needs_numba
def test_solver_results_identical_across_backends():
    """A small ring with a rod through the five-layer soil: LF resistance, leakage and surface
    potentials from the compiled kernels equal the numpy solve to 1e-10."""
    from emitool.engine.geometry import Polyline
    from emitool.engine.grounding import mom

    ring = np.array([[-1.0, -1.0, -0.5], [1.0, -1.0, -0.5], [1.0, 1.0, -0.5], [-1.0, 1.0, -0.5], [-1.0, -1.0, -0.5]])
    els = [
        mom.Electrode("ring", Polyline(ring), 0.0067),
        mom.Electrode("rod", Polyline(np.array([[-1.0, -1.0, -0.5], [-1.0, -1.0, -3.548]])), 0.0079),
    ]
    greens.set_backend("numpy")
    try:
        ref = mom.solve_grounding(els, FIVE_LAYER, 100.0, max_segment_m=0.5)
        greens.set_backend("numba")
        fast = mom.solve_grounding(els, FIVE_LAYER, 100.0, max_segment_m=0.5)
    finally:
        greens.set_backend("auto")
    assert fast.resistance_ohm == pytest.approx(ref.resistance_ohm, rel=1e-10)
    assert np.allclose(fast.leakage_a, ref.leakage_a, rtol=1e-9, atol=1e-12 * abs(ref.leakage_a).max())
    pts = np.column_stack([np.linspace(-5, 5, 21), np.zeros(21), np.zeros(21)])
    assert np.allclose(fast.surface_potential(pts), ref.surface_potential(pts), rtol=1e-10)
    assert fast.summary()["soil"]["kernel_backend"] == "numba"
    assert ref.summary()["soil"]["kernel_backend"] == "numpy"
