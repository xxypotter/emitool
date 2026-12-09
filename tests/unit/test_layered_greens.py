"""N-layer soil Green's function (digital-filter Hankel transforms) against closed forms.

Anchors: the two-layer image series (Sunde) for points in the top layer; the classical two-layer
lower-medium image series V2 = rho1 (1+K)/(4 pi) sum K^n [ 1/R(z - zs + 2nh) + 1/R(z + zs + 2nh) ]
(Tagg / Telford) for an observation below the interface; the uniform half-space closed form when
every layer has the same resistivity; reciprocity and interface continuity of potential and
normal current density, which any correct layered Green's function must satisfy.
"""

from __future__ import annotations

import numpy as np
import pytest

from emitool.engine.geometry import Polyline
from emitool.engine.grounding import greens, mom
from emitool.engine.models import SoilModel


def _pts(rng, n, z_lo, z_hi, span=6.0):
    return np.column_stack([rng.uniform(-span, span, n), rng.uniform(-span, span, n), rng.uniform(z_lo, z_hi, n)])


def test_two_layer_top_layer_matches_image_series():
    rng = np.random.default_rng(1)
    model = SoilModel((100.0, 400.0), (2.0,))
    img = greens.from_soil_model(model, tol=1e-11)
    lay = greens.LayeredSoil.from_model(model)
    assert img.kind == "two_layer" and lay.kind == "layered" and lay.n_layers == 2
    obs = _pts(rng, 12, -1.9, -0.05)
    src = _pts(rng, 9, -1.9, -0.05)
    # exact point sources (no thin-wire term): the two formulations must agree to the filter accuracy
    p_img = img.point_potential(obs, src, 0.0)
    p_lay = lay.point_potential(obs, src, 0.0)
    assert np.allclose(p_lay, p_img, rtol=1e-7, atol=0.0)
    # the image series regularises every image with the wire radius (an approximation for the far
    # images), the layered kernel only the direct term and the air mirror; with a 1 cm radius the
    # two differ at the 1e-4 level for points a few decimetres apart near the interface
    assert np.allclose(lay.point_potential(obs, src, 0.01), img.point_potential(obs, src, 0.01), rtol=1e-3, atol=0.0)
    a = _pts(rng, 7, -1.8, -0.2)
    b = a + np.column_stack([rng.uniform(-1, 1, 7), rng.uniform(-1, 1, 7), np.zeros(7)])
    l_img = img.line_potential(obs, a, b, 1e-4)
    l_lay = lay.line_potential(obs, a, b, 1e-4)
    assert np.allclose(l_lay, l_img, rtol=2e-6, atol=0.0)  # Gauss integration of the smooth secondary part


def test_two_layer_observation_below_interface_matches_lower_medium_images():
    rho1, rho2, h = 100.0, 25.0, 1.5
    k = (rho2 - rho1) / (rho2 + rho1)
    lay = greens.LayeredSoil.from_model(SoilModel((rho1, rho2), (h,)))
    src = np.array([[0.0, 0.0, -0.6]])
    obs = np.array([[1.0, 0.5, -2.0], [3.0, -1.0, -5.0], [0.2, 0.1, -1.6]])
    r = np.hypot(obs[:, 0] - src[0, 0], obs[:, 1] - src[0, 1])
    z, zs = -obs[:, 2], -src[0, 2]
    n = np.arange(0, 4000)[:, None]
    series = (k**n * (1.0 / np.sqrt(r**2 + (z - zs + 2 * n * h) ** 2) + 1.0 / np.sqrt(r**2 + (z + zs + 2 * n * h) ** 2))).sum(axis=0)
    want = rho1 * (1.0 + k) / (4.0 * np.pi) * series
    got = lay.point_potential(obs, src)[:, 0]
    assert np.allclose(got, want, rtol=1e-7)


def test_uniform_limit_in_any_layer():
    rng = np.random.default_rng(2)
    lay = greens.LayeredSoil.from_model(SoilModel((100.0, 100.0, 100.0, 100.0), (0.5, 1.0, 2.0)))
    uni = greens.from_soil_model(SoilModel.uniform(100.0))
    obs = _pts(rng, 10, -6.0, -0.05)
    src = _pts(rng, 8, -6.0, -0.05)
    assert np.allclose(lay.point_potential(obs, src, 0.0), uni.point_potential(obs, src, 0.0), rtol=1e-8)
    a = _pts(rng, 6, -5.0, -0.2)
    b = a + np.column_stack([rng.uniform(-1, 1, 6), rng.uniform(-1, 1, 6), rng.uniform(-0.3, 0.3, 6)])
    # segments must stay within one layer for the line closed form: keep those that do
    same = lay.layer_of(a[:, 2]) == lay.layer_of(b[:, 2])
    assert np.any(same)
    assert np.allclose(lay.line_potential(obs, a[same], b[same], 1e-4), uni.line_potential(obs, a[same], b[same], 1e-4), rtol=3e-6)


def test_reciprocity_and_interface_continuity_three_layers():
    model = SoilModel((300.0, 50.0, 800.0), (1.0, 2.0))
    lay = greens.LayeredSoil.from_model(model)
    p = np.array([[0.0, 0.0, -0.4], [2.0, 1.0, -1.7], [-1.0, 3.0, -4.5]])  # one point per layer
    g = lay.point_potential(p, p, 0.01)
    assert np.allclose(g, g.T, rtol=1e-8)
    assert list(lay.layer_of(p[:, 2])) == [0, 1, 2]
    # continuity across each interface of V and of (1/rho) dV/dz, source in the top layer
    src = np.array([[0.0, 0.0, -0.3]])
    for depth, rho_above, rho_below in ((1.0, 300.0, 50.0), (3.0, 50.0, 800.0)):
        eps, dlt = 1e-7, 2e-3
        above = np.array([[1.5, 0.0, -(depth - eps)], [1.5, 0.0, -(depth - eps - dlt)]])
        below = np.array([[1.5, 0.0, -(depth + eps)], [1.5, 0.0, -(depth + eps + dlt)]])
        va = lay.point_potential(above, src)[:, 0]
        vb = lay.point_potential(below, src)[:, 0]
        assert va[0] == pytest.approx(vb[0], rel=1e-5)
        j_above = (va[0] - va[1]) / dlt / rho_above  # d/d(depth) just above
        j_below = (vb[1] - vb[0]) / dlt / rho_below
        assert j_above == pytest.approx(j_below, rel=1e-2)  # one-sided differences over 2 mm


def test_three_layer_with_merged_lower_layers_equals_two_layer_series():
    rng = np.random.default_rng(3)
    two = greens.from_soil_model(SoilModel((100.0, 400.0), (2.0,)), tol=1e-11)
    three = greens.LayeredSoil.from_model(SoilModel((100.0, 400.0, 400.0), (2.0, 3.0)))
    obs = _pts(rng, 8, -1.9, -0.1)
    src = _pts(rng, 5, -1.9, -0.1)
    assert np.allclose(three.point_potential(obs, src, 0.0), two.point_potential(obs, src, 0.0), rtol=1e-7)


def test_rod_crossing_interface_solves_and_matches_uniform_when_layers_agree():
    rod = mom.Electrode("rod", Polyline(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -3.0]])), 0.008)
    uni = mom.solve_grounding([rod], SoilModel.uniform(100.0), max_segment_m=0.25)
    same = mom.solve_grounding([rod], SoilModel((100.0, 100.0), (1.0,)), max_segment_m=0.25)
    assert same.soil.kind == "layered"  # the rod crosses the interface, so the N-layer kernel is used
    assert same.resistance_ohm == pytest.approx(uni.resistance_ohm, rel=2e-6)
    # a segment boundary sits exactly on the interface
    z_nodes = np.concatenate([same.segmentation.a[:, 2], same.segmentation.b[:, 2]])
    assert np.any(np.isclose(z_nodes, -1.0))
    r_lo = mom.solve_grounding([rod], SoilModel((100.0, 30.0), (1.0,)), max_segment_m=0.25).resistance_ohm
    r_hi = mom.solve_grounding([rod], SoilModel((100.0, 300.0), (1.0,)), max_segment_m=0.25).resistance_ohm
    assert r_lo < uni.resistance_ohm < r_hi
    # bracketed by the uniform rods in either resistivity
    assert greens.rod_resistance_dwight(30.0, 3.0, 0.008) < r_lo and r_hi < greens.rod_resistance_dwight(300.0, 3.0, 0.008)


def test_small_grid_in_five_layer_soil_runs_lf_and_frequency():
    model = SoilModel((100.0, 400.0, 1200.0, 350.0, 30.0), (0.4, 0.25, 0.2, 6.0))  # the invented soil of examples/pole_ground_multilayer.toml
    grid = [
        mom.Electrode("gx1", Polyline(np.array([[-3.0, -3.0, -0.5], [3.0, -3.0, -0.5]])), 0.006, 5.8e7, 1.0),
        mom.Electrode("gx2", Polyline(np.array([[-3.0, 3.0, -0.5], [3.0, 3.0, -0.5]])), 0.006, 5.8e7, 1.0),
        mom.Electrode("gy1", Polyline(np.array([[-3.0, -3.0, -0.5], [-3.0, 3.0, -0.5]])), 0.006, 5.8e7, 1.0),
        mom.Electrode("gy2", Polyline(np.array([[3.0, -3.0, -0.5], [3.0, 3.0, -0.5]])), 0.006, 5.8e7, 1.0),
        mom.Electrode("rod", Polyline(np.array([[3.0, 3.0, -0.5], [3.0, 3.0, -3.0]])), 0.008, 5.8e7, 1.0),
    ]
    lf = mom.solve_grounding(grid, model, max_segment_m=1.0)
    assert lf.soil.kind == "layered" and lf.resistance_ohm > 0.0
    fd = mom.solve_grounding_frequency(grid, model, 60.0, max_segment_m=1.0)
    assert abs(fd.impedance_ohm) == pytest.approx(lf.resistance_ohm, rel=0.05)
    # the surface potential above the grid is below the GPR and positive
    phi = lf.surface_potential(np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]))
    assert 0.0 < phi[1] < phi[0] < lf.gpr_v
