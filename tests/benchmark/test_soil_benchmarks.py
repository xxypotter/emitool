"""Phase 1 acceptance: soil resistivity inversion against published benchmarks.

Design references: Section 4.1 (methods), Section 6.1 rows HANKEL-1, SOIL-2L, SOIL-SUPP,
Section 7 Phase 1 acceptance. Tolerances are those of the cited design rows unless a tighter one
is justified where it is asserted.

Published anchors
-----------------
SOIL-2L   Sunde (1949) / IEEE Std 81 two-layer image series, rho = [100, 300] ohm-m, h = 2 m,
          K = 0.5: rho_a(a = h) = 121.0 ohm-m; rho_a -> 100 (a -> 0) and -> 300 (a -> inf).
BHEE-22   Dautbasic & Dujak (2022), B&H Electrical Engineering 16 (s1) 7-11,
          DOI 10.2478/bhee-2022-0007. Table I: Wenner a = 4, 6, 8, 10, 12, 14 m,
          rho_a = 439, 174, 118, 102, 95.4, 99.2 ohm-m. Table II: two-layer model
          rho1 = 2026.6, rho2 = 92.91 ohm-m, h1 = 1.7574 m (Sunde image-series forward model,
          gradient-descent least squares on apparent resistivity).
TELFORD   Telford, Geldart & Sheriff (1990) Wenner field data, Malagash, Nova Scotia (18
          readings, a = 40..380 ft), as tabulated in Unsworth, UAlberta Geophysics 223 (2009)
          Sec. B3.4. Only a data-fit criterion is asserted here; the published interpretation
          lives in tests/needs_confirmation until transcribed from Telford.
"""

from __future__ import annotations

import numpy as np
import pytest

from emitool.engine.models import SoilModel, Sounding, geometric_factor
from emitool.engine.soil import forward, invert, twolayer
from emitool.engine.soil.filters import FilterPair
from emitool.engine.units import ft_to_m

SOIL_2L = SoilModel.two_layer(100.0, 300.0, 2.0)

BHEE_A_M = np.array([4.0, 6.0, 8.0, 10.0, 12.0, 14.0])
BHEE_RHO_A = np.array([439.0, 174.0, 118.0, 102.0, 95.4, 99.2])
BHEE_PUBLISHED = SoilModel.two_layer(2026.6, 92.91, 1.7574)

TELFORD_A_FT = np.array([40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300, 320, 340, 360, 380], float)
TELFORD_RHO_A = np.array([28.5, 27.1, 25.3, 23.5, 21.7, 19.8, 18.0, 16.3, 14.5, 12.9, 11.3, 9.9, 8.7, 7.8, 7.1, 6.7, 6.5, 6.4])


@pytest.fixture(scope="module")
def filters() -> FilterPair:
    return FilterPair.default()


# --------------------------------------------------------------------------------------
# Forward model against the closed-form two-layer series (within 0.5 %)
# --------------------------------------------------------------------------------------
def test_soil_2l_published_point_and_asymptotes(filters):
    assert twolayer.wenner_two_layer(2.0, 100.0, 300.0, 2.0) == pytest.approx(121.0, abs=0.1)
    assert forward.apparent_resistivity_wenner(SOIL_2L, [2.0], filters)[0] == pytest.approx(121.0, abs=0.1)
    small, large = forward.apparent_resistivity_wenner(SOIL_2L, [2.0e-3, 2.0e4], filters)
    assert small == pytest.approx(100.0, rel=1e-2)
    assert large == pytest.approx(300.0, rel=1e-2)


@pytest.mark.parametrize(
    "rho1, rho2, h",
    [(100.0, 300.0, 2.0), (100.0, 10.0, 3.0), (100.0, 1000.0, 5.0), (50.0, 5000.0, 1.0), (1000.0, 20.0, 10.0)],
)
def test_forward_matches_two_layer_series_wenner(filters, rho1, rho2, h):
    model = SoilModel.two_layer(rho1, rho2, h)
    a = np.logspace(-2, 3, 41) * h
    ref = twolayer.wenner_two_layer(a, rho1, rho2, h)
    calc = forward.apparent_resistivity_wenner(model, a, filters)
    assert np.max(np.abs(calc / ref - 1.0)) < 5e-3


@pytest.mark.parametrize("rho1, rho2, h", [(100.0, 300.0, 2.0), (100.0, 10.0, 3.0), (100.0, 1000.0, 5.0)])
def test_forward_matches_two_layer_series_schlumberger(filters, rho1, rho2, h):
    model = SoilModel.two_layer(rho1, rho2, h)
    s = np.logspace(-2, 3, 41) * h
    ref = twolayer.schlumberger_two_layer(s, rho1, rho2, h)
    calc = forward.apparent_resistivity_schlumberger(model, s, filters=filters)
    assert np.max(np.abs(calc / ref - 1.0)) < 5e-3
    # finite MN (MN = AB/10) against the series potential difference
    mn = 0.2 * s
    ref_mn = twolayer.schlumberger_two_layer(s, rho1, rho2, h, mn=mn)
    calc_mn = forward.apparent_resistivity_schlumberger(model, s, mn=mn, filters=filters)
    assert np.max(np.abs(calc_mn / ref_mn - 1.0)) < 5e-3


def test_hankel_1_filter_oracle(filters):
    """HANKEL-1: int_0^inf lambda e^{-c lambda} J0(lambda r) dlambda = c / (c^2 + r^2)^(3/2)."""
    c = 1.0
    r = np.logspace(-2, 3, 26)
    calc = filters.hankel0(lambda lam: lam * np.exp(-c * lam), r)
    ref = c / (c * c + r * r) ** 1.5
    assert np.max(np.abs(calc / ref - 1.0)) < 1e-5


def test_schlumberger_geometric_factor_confirmed():
    """Design 4.1(a): K = pi (s^2 - b^2) / (2 b) follows from the general factor."""
    s, b = 50.0, 5.0
    k_general = geometric_factor(s - b, s + b, s + b, s - b)
    assert k_general == pytest.approx(np.pi * (s * s - b * b) / (2.0 * b), rel=1e-12)
    assert geometric_factor(3.0, 6.0, 6.0, 3.0) == pytest.approx(2.0 * np.pi * 3.0, rel=1e-12)


# --------------------------------------------------------------------------------------
# Inversion: recover the SOIL-2L model (clean and noisy)
# --------------------------------------------------------------------------------------
def _wenner_curve(model: SoilModel, a, filters) -> Sounding:
    return Sounding.wenner(a, forward.apparent_resistivity_wenner(model, a, filters))


def test_soil_2l_inversion_clean(filters):
    a = np.logspace(-1, 3, 25)
    snd = _wenner_curve(SOIL_2L, a, filters)
    res = invert.invert_sounding(snd, n_layers=2, filters=filters, multistart=4, seed=0)
    assert res.converged
    assert res.model.rho[0] == pytest.approx(100.0, rel=1e-3)
    assert res.model.rho[1] == pytest.approx(300.0, rel=1e-3)
    assert res.model.thickness[0] == pytest.approx(2.0, rel=1e-3)
    assert res.rms_log < 1e-5


def test_soil_2l_inversion_noisy(filters):
    rng = np.random.default_rng(20261106)  # per-test generator: independent of test order
    a = np.logspace(-1, 3, 25)
    clean = forward.apparent_resistivity_wenner(SOIL_2L, a, filters)
    noisy = clean * np.exp(0.03 * rng.standard_normal(a.size))
    snd = Sounding.wenner(a, noisy, rel_error=0.03)
    res = invert.invert_sounding(snd, n_layers=2, filters=filters, multistart=4, seed=0)
    assert res.model.rho[0] == pytest.approx(100.0, rel=0.05)
    assert res.model.rho[1] == pytest.approx(300.0, rel=0.05)
    assert res.model.thickness[0] == pytest.approx(2.0, rel=0.10)
    # chi-square per point ~ 1 with correct error model; uncertainties must bracket the truth
    assert 0.3 < res.chi2 / res.dof < 3.0
    assert res.rho_ci95_factor[0] > 1.0
    assert abs(np.log(res.model.rho[1] / 300.0)) < np.log(res.rho_ci95_factor[1]) * 2.0


def test_bic_selects_two_layers(filters):
    rng = np.random.default_rng(20261107)  # per-test generator: independent of test order
    a = np.logspace(-1, 3, 25)
    clean = forward.apparent_resistivity_wenner(SOIL_2L, a, filters)
    noisy = clean * np.exp(0.03 * rng.standard_normal(a.size))
    snd = Sounding.wenner(a, noisy, rel_error=0.03)
    best, cands = invert.select_layer_count(snd, max_layers=4, filters=filters, multistart=4, seed=0)
    assert best.model.n_layers == 2
    assert len(cands) == 4


# --------------------------------------------------------------------------------------
# Suppression and three-layer curve types (design SOIL-SUPP, 4.1 validation cases)
# --------------------------------------------------------------------------------------
def test_soil_supp_thin_intermediate_bed_is_invisible(filters):
    three = SoilModel((100.0, 300.0, 1000.0), (2.0, 0.5))
    a = np.logspace(-1, 3, 30)
    snd = _wenner_curve(three, a, filters)
    res = invert.invert_sounding(snd, n_layers=2, filters=filters, multistart=4, seed=0)
    diff = np.abs(res.rho_a_calc / snd.rho_a_ohm_m - 1.0)
    assert np.max(diff) < 1e-2  # a 2-layer model reproduces the 3-layer curve within 1 %
    assert res.model.rho[0] == pytest.approx(100.0, rel=0.02)
    assert res.model.rho[1] == pytest.approx(1000.0, rel=0.02)


@pytest.mark.parametrize(
    "label, rho, h",
    [
        ("H", (300.0, 50.0, 800.0), (2.0, 8.0)),
        ("K", (50.0, 300.0, 20.0), (2.0, 8.0)),
        ("A", (50.0, 200.0, 800.0), (2.0, 8.0)),
        ("Q", (800.0, 200.0, 50.0), (2.0, 8.0)),
    ],
)
def test_three_layer_types_recovered(filters, label, rho, h):
    model = SoilModel(rho, h)
    s = np.logspace(0, 2.5, 30)
    snd = Sounding.schlumberger(s, forward.apparent_resistivity_schlumberger(model, s, filters=filters))
    res = invert.invert_sounding(snd, n_layers=3, filters=filters, multistart=8, seed=1)
    assert res.rms_log < 1e-4
    assert res.curve_type == label
    assert res.model.rho[0] == pytest.approx(rho[0], rel=0.02)
    assert res.model.rho[2] == pytest.approx(rho[2], rel=0.02)
    dz_true, dz_fit = model.dar_zarrouk(), res.model.dar_zarrouk()
    if label == "H":  # conductive middle layer: longitudinal conductance S is the resolved quantity
        assert dz_fit["S_siemens"][1] == pytest.approx(dz_true["S_siemens"][1], rel=0.05)
    elif label == "K":  # resistive middle layer: transverse resistance Tr is resolved
        assert dz_fit["Tr_ohm_m2"][1] == pytest.approx(dz_true["Tr_ohm_m2"][1], rel=0.05)
    else:  # A / Q: intermediate layer subject to suppression; basement depth is the resolved aggregate
        assert dz_fit["depth_to_basement_m"][0] == pytest.approx(dz_true["depth_to_basement_m"][0], rel=0.10)


# --------------------------------------------------------------------------------------
# Published field benchmark: Dautbasic & Dujak (2022) Wenner sounding and two-layer model
# --------------------------------------------------------------------------------------
def test_bhee2022_published_model_reproduces_its_data(filters):
    """The published model must fit the published readings (sanity on the transcription)."""
    calc = forward.apparent_resistivity_wenner(BHEE_PUBLISHED, BHEE_A_M, filters)
    rel = np.abs(calc / BHEE_RHO_A - 1.0)
    assert np.max(rel) < 0.08  # the a = 14 m reading (99.2 > 95.4) is non-monotonic noise


def test_bhee2022_inversion_matches_published_two_layer_model(filters):
    """Published model vs ours (measured 2026-11-06).

    The paper's gradient-descent solution (2026.6, 92.91, 1.7574) has RMSE 2.94 ohm-m on its own
    six readings; the least-squares optimum of the same Sunde model is (2297, 94.3, 1.688) with
    RMSE 1.79 ohm-m, so the published triple is not fully converged. The top layer is only
    sampled by the a = 4 m reading and trades off against h along the transverse-resistance
    equivalence valley (corr(rho1, h) = -0.96). The honest acceptance criteria are therefore:
    lower misfit than the published model in its own metric, the published values inside our
    95 % confidence region, and the well-resolved parameters (rho2, h) within a few percent.
    """
    snd = Sounding.wenner(BHEE_A_M, BHEE_RHO_A, label="Dautbasic & Dujak 2022 Table I")
    # Same objective as the paper (least squares on rho_a) for a like-for-like comparison
    res = invert.invert_sounding(snd, n_layers=2, residual="linear", filters=filters, multistart=8, seed=0)
    assert res.converged
    rmse_published = np.sqrt(np.mean((forward.apparent_resistivity_wenner(BHEE_PUBLISHED, BHEE_A_M, filters) - BHEE_RHO_A) ** 2))
    assert res.rmse_ohm_m <= rmse_published * (1.0 + 1e-6)
    assert res.model.rho[1] == pytest.approx(92.91, rel=0.03)
    assert res.model.thickness[0] == pytest.approx(1.7574, rel=0.05)
    assert res.model.rho[0] == pytest.approx(2026.6, rel=0.15)
    # published values inside our 95 % confidence region, parameter by parameter
    for ours, published, ci in (
        (res.model.rho[0], 2026.6, res.rho_ci95_factor[0]),
        (res.model.rho[1], 92.91, res.rho_ci95_factor[1]),
        (res.model.thickness[0], 1.7574, res.thickness_ci95_factor[0]),
    ):
        assert abs(np.log(published / ours)) < np.log(ci)
    assert res.correlation[0, 2] < -0.9  # rho1-h equivalence is reported, not hidden
    tr_ours = res.model.rho[0] * res.model.thickness[0]
    assert abs(np.log(2026.6 * 1.7574 / tr_ours)) < np.log(res.dar_zarrouk_ci95_factor["Tr_ci95_factor"][0])
    # the default log-residual objective lands in the same neighbourhood
    res_log = invert.invert_sounding(snd, n_layers=2, filters=filters, multistart=8, seed=0)
    assert res_log.model.rho[1] == pytest.approx(92.91, rel=0.05)
    assert res_log.model.thickness[0] == pytest.approx(1.7574, rel=0.05)


# --------------------------------------------------------------------------------------
# Published field data: Telford Malagash (data-fit criterion only; interpretation pending)
# --------------------------------------------------------------------------------------
def test_telford_malagash_two_layer_fit(filters):
    a_m = ft_to_m(TELFORD_A_FT)
    snd = Sounding.wenner(a_m, TELFORD_RHO_A, rel_error=0.03, label="Malagash NS, Telford et al. 1990")
    res = invert.invert_sounding(snd, n_layers=2, filters=filters, multistart=8, seed=0)
    assert res.converged
    assert res.rms_rel_pct < 5.0
    # physically consistent with the curve: starts near 28.5 and falls to ~6.4 ohm-m
    assert 20.0 < res.model.rho[0] < 40.0
    assert 3.0 < res.model.rho[1] < 10.0
    assert 5.0 < res.model.thickness[0] < 80.0
