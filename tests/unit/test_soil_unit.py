"""Closed-form references for the soil module: filters, Pekeris recursion, array reductions."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from emitool.engine.models import SoilModel, Sounding
from emitool.engine.soil import filters as flt
from emitool.engine.soil import forward, invert, twolayer

ALL_FILTERS = sorted(flt.EXPORTED)


def test_filter_table_provenance():
    prov = flt.table_provenance()
    assert prov["source_package"]["name"] == "libdlf"
    assert "J_nu" in prov["convention"] or "J_nu(lambda r)" in prov["convention"] or "J_nu" in prov["convention"].replace("ν", "nu")
    for name in ALL_FILTERS:
        entry = prov["filters"][name]
        assert entry["source_sha256"] and "1997" in entry["reference"] or "19" in entry["reference"] or "20" in entry["reference"]
        f = flt.load_filter(name)
        assert f.n == entry["n"]
        assert np.all(np.diff(np.log(f.base)) > 0)  # log-spaced, increasing abscissae


# Rated accuracy on the Lipschitz pairs, measured at export time (tests/unit, 2026-11-06). The
# Key 2012 and Werthmueller 2018 sets are tuned for EM kernels and are kept for cross-checks only.
RATED_ACCURACY = {
    "gupt_120_1997": 1e-8,
    "gupt_140_1997": 1e-8,
    "gupt_61_1997": 1e-6,
    "gupt_47_1997": 1e-6,
    "anderson_801_1982": 1e-7,
    "key_201_2012": 1e-3,
}


@pytest.mark.parametrize("name", ALL_FILTERS)
def test_lipschitz_pairs_for_every_filter(name):
    """int e^{-c l} J0(l r) dl = 1/sqrt(c^2+r^2);  int e^{-c l} J1(l r) dl = (1 - c/sqrt(c^2+r^2))/r."""
    f = flt.load_filter(name)
    c = 1.0
    r = np.logspace(-2, 2, 17)
    tol = RATED_ACCURACY[name]
    if 0 in f.orders:
        calc = f.transform(lambda lam: np.exp(-c * lam), r, 0)
        assert np.max(np.abs(calc * np.sqrt(c * c + r * r) - 1.0)) < tol
    if 1 in f.orders:
        calc = f.transform(lambda lam: np.exp(-c * lam), r, 1)
        ref = (1.0 - c / np.sqrt(c * c + r * r)) / r
        assert np.max(np.abs(calc / ref - 1.0)) < tol


def test_hankel_1_oracle_default_pair():
    """HANKEL-1 (design 6.1): int l e^{-c l} J0(l r) dl = c/(c^2+r^2)^(3/2), and the J1 analogue."""
    pair = flt.FilterPair.default()
    c = 2.0
    r = np.logspace(-2, 3, 26)
    j0 = pair.hankel0(lambda lam: lam * np.exp(-c * lam), r)
    assert np.max(np.abs(j0 / (c / (c * c + r * r) ** 1.5) - 1.0)) < 1e-5
    j1 = pair.hankel1(lambda lam: lam * np.exp(-c * lam), r)
    assert np.max(np.abs(j1 / (r / (c * c + r * r) ** 1.5) - 1.0)) < 1e-5


def test_resistivity_transform_limits_and_closed_form():
    lam = np.logspace(-4, 3, 200)
    assert np.allclose(forward.resistivity_transform(lam, [123.0], []), 123.0)
    rho1, rho2, h = 100.0, 300.0, 2.0
    k = (rho2 - rho1) / (rho2 + rho1)
    t = forward.resistivity_transform(lam, [rho1, rho2], [h])
    closed = rho1 * (1.0 + k * np.exp(-2.0 * lam * h)) / (1.0 - k * np.exp(-2.0 * lam * h))
    assert np.allclose(t, closed, rtol=1e-12)
    assert t[0] == pytest.approx(rho2, rel=1e-3)  # lambda -> 0
    assert t[-1] == pytest.approx(rho1, rel=1e-12)  # lambda -> inf
    three = forward.resistivity_transform(np.array([1e-7, 1e3]), [100.0, 20.0, 500.0], [1.0, 5.0])
    assert three[0] == pytest.approx(500.0, rel=1e-4) and three[-1] == pytest.approx(100.0, rel=1e-12)


def test_uniform_earth_is_exact():
    m = SoilModel.uniform(77.0)
    a = np.logspace(-1, 3, 9)
    assert np.allclose(forward.apparent_resistivity_wenner(m, a), 77.0)
    assert np.allclose(forward.apparent_resistivity_schlumberger(m, a), 77.0)
    assert np.allclose(forward.apparent_resistivity_general(m, a, 2 * a, 2 * a, a), 77.0, rtol=1e-12)


def test_general_array_reduces_to_wenner_and_schlumberger():
    m = SoilModel((100.0, 25.0, 400.0), (2.0, 10.0))
    a = np.logspace(-0.5, 2.5, 13)
    w = forward.apparent_resistivity_wenner(m, a)
    g = forward.apparent_resistivity_general(m, a, 2 * a, 2 * a, a)
    assert np.allclose(w, g, rtol=1e-9)
    s = a
    ideal = forward.apparent_resistivity_schlumberger(m, s)
    for frac in (0.02, 0.005):
        finite = forward.apparent_resistivity_schlumberger(m, s, mn=frac * 2 * s)
        assert np.max(np.abs(finite / ideal - 1.0)) < 4.0 * frac**2 + 1e-6


def test_two_layer_series_matches_potential_superposition():
    rho1, rho2, h = 100.0, 10.0, 3.0
    a = np.logspace(-1, 2, 7)
    direct = twolayer.wenner_two_layer(a, rho1, rho2, h)
    via_potential = twolayer.general_two_layer(a, 2 * a, 2 * a, a, rho1, rho2, h)
    assert np.allclose(direct, via_potential, rtol=1e-10)
    s = a
    ideal = twolayer.schlumberger_two_layer(s, rho1, rho2, h)
    finite = twolayer.schlumberger_two_layer(s, rho1, rho2, h, mn=1e-3 * s)
    assert np.allclose(ideal, finite, rtol=1e-6)


@pytest.mark.slow
def test_filter_forward_matches_quadrature_three_layer():
    m = SoilModel((100.0, 25.0, 400.0), (2.0, 10.0))
    a = np.array([0.5, 2.0, 10.0, 40.0])
    snd = Sounding.wenner(a, np.ones_like(a))
    ref = forward.apparent_resistivity_quad(m, snd)
    calc = forward.apparent_resistivity(m, snd)
    assert np.max(np.abs(calc / ref - 1.0)) < 1e-6
    s = Sounding.schlumberger(a, np.ones_like(a), mn_m=0.2 * a)
    assert np.max(np.abs(forward.apparent_resistivity(m, s) / forward.apparent_resistivity_quad(m, s) - 1.0)) < 1e-6


@settings(max_examples=25, deadline=None)
@given(
    rho1=st.floats(1.0, 1e4),
    ratio=st.floats(0.02, 50.0),
    h=st.floats(0.1, 100.0),
)
def test_two_layer_asymptotes_property(rho1, ratio, h):
    rho2 = rho1 * ratio
    m = SoilModel.two_layer(rho1, rho2, h)
    small, large = forward.apparent_resistivity_wenner(m, [1e-3 * h, 1e4 * h])
    assert small == pytest.approx(rho1, rel=2e-2)
    assert large == pytest.approx(rho2, rel=2e-2)
    mid = forward.apparent_resistivity_wenner(m, [h])[0]
    assert min(rho1, rho2) * 0.999 <= mid <= max(rho1, rho2) * 1.001


def test_pack_unpack_and_seed():
    m = SoilModel((100.0, 25.0, 400.0), (2.0, 10.0))
    back = invert.unpack(invert.pack(m), 3)
    assert np.allclose(back.rho, m.rho, rtol=1e-14) and np.allclose(back.thickness, m.thickness, rtol=1e-14)
    a = np.logspace(-1, 2.5, 20)
    snd = Sounding.wenner(a, forward.apparent_resistivity_wenner(m, a))
    seed = invert.seed_model(snd, 3)
    assert seed.n_layers == 3 and np.all(seed.thickness > 0)
    assert invert.classify_curve(m) == "H"
    assert invert.classify_curve(SoilModel((10.0, 100.0, 1000.0, 50.0), (1.0, 2.0, 3.0))) == "AK"


def test_occam_recovers_two_layer_trend():
    m = SoilModel.two_layer(100.0, 300.0, 2.0)
    a = np.logspace(-1, 3, 25)
    snd = Sounding.wenner(a, forward.apparent_resistivity_wenner(m, a), rel_error=0.03)
    res = invert.occam_invert(snd, n_layers=16, data_error=0.03)
    assert res.chi2 <= res.chi2_target * 1.05
    assert res.model.rho[0] == pytest.approx(100.0, rel=0.1)
    assert res.model.rho[-1] == pytest.approx(300.0, rel=0.1)
    # a smooth model of a step: bounded overshoot and the transition at the right depth
    assert res.model.rho.min() > 90.0 and res.model.rho.max() < 330.0
    depth_mid = np.concatenate([[0.0], res.model.interface_depths_m])
    crossing = depth_mid[np.argmax(res.model.rho > np.sqrt(100.0 * 300.0))]
    assert 1.0 < crossing < 4.0
