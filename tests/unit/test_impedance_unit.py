"""Closed-form checks for the earth-return and internal impedance kernels (design 4.2, 6.1).

CARSON-R, CARSON-DE, DERI-P are exact constants. Internal-impedance limits are exact asymptotes.
Cross-kernel consistency checks (Carson integral vs Pollaczek at zero height/depth, Pollaczek vs
Carson-Clem at low frequency, Deri vs the exact integrals) are the published relations between
the methods; the test docstrings give the measured differences behind the wider tolerances.
"""

from __future__ import annotations

import numpy as np
import pytest

from emitool.engine.impedance import (
    carson,
    deri,
    internal,
    mutual_impedance,
    pollaczek,
    self_impedance,
)
from emitool.engine.units import MU0, ft_to_m, ohm_per_m_to_ohm_per_km, ohm_per_m_to_ohm_per_mile

RHO = 100.0
F60 = 60.0


def test_carson_r_earth_resistance_constant():
    assert ohm_per_m_to_ohm_per_km(carson.earth_resistance_ohm_per_m(60.0)) == pytest.approx(0.05922, rel=1e-4)
    assert ohm_per_m_to_ohm_per_km(carson.earth_resistance_ohm_per_m(50.0)) == pytest.approx(0.04935, rel=1e-4)
    assert ohm_per_m_to_ohm_per_mile(carson.earth_resistance_ohm_per_m(60.0)) == pytest.approx(0.09530, rel=1e-4)
    # exact value 0.079418 (0.07941 when truncated)
    assert ohm_per_m_to_ohm_per_mile(carson.earth_resistance_ohm_per_m(50.0)) == pytest.approx(0.07942, rel=1e-4)
    # identical to omega mu0 / 8
    assert carson.earth_resistance_ohm_per_m(60.0) == pytest.approx(2 * np.pi * 60 * MU0 / 8, rel=1e-12)


def test_carson_de_equivalent_depth():
    assert carson.equivalent_depth_m(100.0, 60.0) == pytest.approx(849.9, rel=1e-4)
    assert carson.equivalent_depth_m(100.0, 50.0) == pytest.approx(931.0, rel=1e-4)


def test_deri_p_complex_depth():
    p = deri.complex_depth_m(60.0, 100.0)
    assert abs(p) == pytest.approx(459.5, rel=1e-3)
    assert p.real > 0.0 and p.imag < 0.0  # principal branch of sqrt(rho / (j omega mu0))
    assert np.angle(p) == pytest.approx(-np.pi / 4, rel=1e-12)


def test_kersting_modified_carson_recomputed():
    """Kersting modified-Carson self/mutual (rho = 100, 60 Hz): 336.4 kcmil 26/7 ACSR, r = 0.306
    ohm/mile, GMR 0.0244 ft -> 0.4013 + j1.4133 ohm/mile; mutual at 2.5 ft -> 0.0953 + j0.8515."""
    r_ac = 0.306 / 1609.344
    z_self = ohm_per_m_to_ohm_per_mile(carson.modified_carson_self(F60, RHO, ft_to_m(0.0244), r_ac))
    assert z_self.real == pytest.approx(0.4013, rel=1e-3)
    assert z_self.imag == pytest.approx(1.4133, rel=1e-3)
    z_mut = ohm_per_m_to_ohm_per_mile(carson.modified_carson_mutual(F60, RHO, ft_to_m(2.5)))
    assert z_mut.real == pytest.approx(0.0953, rel=1e-3)
    assert z_mut.imag == pytest.approx(0.8515, rel=1e-3)
    # Kersting's reactance factor 0.12134 ohm/mile per unit ln
    assert ohm_per_m_to_ohm_per_mile(carson.reactance_factor_ohm_per_m(F60)) == pytest.approx(0.12134, rel=1e-4)


# --------------------------------------------------------------------------------------
# Internal impedance (skin effect)
# --------------------------------------------------------------------------------------
SIGMA_CU = 5.8e7


def test_internal_solid_dc_and_hf_limits():
    r = 0.01
    z_lf = internal.solid_round(r, SIGMA_CU, 1.0, 1e-4)  # r/delta ~ 0.05: R_ac/R_dc - 1 ~ (r/delta)^4/48 ~ 1e-7
    assert z_lf.real == pytest.approx(internal.dc_resistance_solid(r, SIGMA_CU), rel=1e-6)
    assert z_lf.imag / (2 * np.pi * 1e-4) == pytest.approx(MU0 / (8 * np.pi), rel=1e-4)  # L_int -> mu0/8pi
    f_hi = 1e8  # r/delta ~ 1500: the first-order correction delta/(2 r) is ~3e-4
    z_hf = internal.solid_round(r, SIGMA_CU, 1.0, f_hi)
    asym = internal.surface_impedance_asymptote(r, SIGMA_CU, 1.0, f_hi)
    assert z_hf == pytest.approx(asym, rel=1e-3)
    # no overflow at extreme arguments
    z_x = internal.solid_round(0.5, SIGMA_CU, 1.0, 1e9)
    assert np.isfinite(z_x) and z_x.real > 0


def test_internal_tubular_limits():
    a, b = 0.42, 0.43  # 10 mm steel wall
    sigma, mu_r = 5.8e6, 300.0
    z_dc = internal.tubular(a, b, sigma, mu_r, 1e-6)  # wall/delta ~ 1e-3
    assert z_dc.real == pytest.approx(internal.dc_resistance_tubular(a, b, sigma), rel=1e-5)
    # thick wall relative to the skin depth: outer-surface impedance -> thin-skin pipe formula
    z60 = internal.tubular(a, b, sigma, mu_r, 60.0)
    assert internal.skin_depth_m(60.0, sigma, mu_r) < 0.2 * (b - a)
    assert z60 == pytest.approx(internal.pipe_thin_skin(2 * b, sigma, mu_r, 60.0), rel=1e-2)
    # tube with a vanishing bore reduces to the solid conductor
    assert internal.tubular(1e-6, 0.01, SIGMA_CU, 1.0, 1e3) == pytest.approx(internal.solid_round(0.01, SIGMA_CU, 1.0, 1e3), rel=1e-6)


# --------------------------------------------------------------------------------------
# Exact integrals vs closed forms (published relations between the methods)
# --------------------------------------------------------------------------------------
H_I, H_J, X, R_COND = 18.0, 24.0, 5.0, 0.0153


def test_deri_vs_carson_integral_overhead():
    """Deri et al. (1981): complex-depth closed form within a few percent of Carson's integral
    (measured 2026-11-06: 1.4 % on this mutual)."""
    z_c = carson.carson_mutual(F60, RHO, H_I, H_J, X)
    z_d = deri.deri_mutual(F60, RHO, H_I, H_J, X)
    assert abs(z_d - z_c) / abs(z_c) < 2e-2
    z_cs = carson.carson_self(F60, RHO, H_I, R_COND)
    z_ds = deri.deri_self(F60, RHO, H_I, R_COND)
    assert abs(z_ds - z_cs) / abs(z_cs) < 2e-2


def test_carson_integral_first_order_series_and_carson_clem():
    """Carson's correction = (omega mu0 / pi)(P + jQ) with P = pi/8 - a cos(theta)/(3 sqrt 2) + O(a^2 ln a),
    a = D' sqrt(omega mu0 / rho), theta the image-vector angle from vertical. At 60 Hz, rho = 100 and
    D' = 42 m, a = 0.092 and the first-order term lowers the earth resistance 5.5 % below omega mu0/8;
    the Carson-Clem reactance (a -> 0 limit) stays within 2 %."""
    z_c = carson.carson_mutual(F60, RHO, H_I, H_J, X)
    omega = 2 * np.pi * F60
    d_image = np.hypot(H_I + H_J, X)
    a = d_image * np.sqrt(omega * MU0 / RHO)
    cos_theta = (H_I + H_J) / d_image
    p_first = np.pi / 8 - a * cos_theta / (3 * np.sqrt(2.0))
    assert z_c.real == pytest.approx(omega * MU0 / np.pi * p_first, rel=1e-2)
    assert z_c.real < carson.earth_resistance_ohm_per_m(F60)  # below the a -> 0 limit
    z_mc = carson.modified_carson_mutual(F60, RHO, np.hypot(H_I - H_J, X))
    assert z_mc.imag == pytest.approx(z_c.imag, rel=2e-2)
    # the modified-Carson limit is recovered as a -> 0 (low frequency, high resistivity)
    z_lo = carson.carson_mutual(1.0, 1.0e4, H_I, H_J, X)
    z_mc_lo = carson.modified_carson_mutual(1.0, 1.0e4, np.hypot(H_I - H_J, X))
    assert z_lo.real == pytest.approx(z_mc_lo.real, rel=2e-3)
    assert z_lo.imag == pytest.approx(z_mc_lo.imag, rel=2e-3)


def test_pollaczek_reduces_to_carson_at_the_surface():
    """Both integrals coincide when every conductor sits at the interface (h = d = 0)."""
    z_c = carson.carson_mutual(F60, RHO, 1e-9, 1e-9, X)
    z_p = pollaczek.pollaczek_mutual(F60, RHO, 1e-9, 1e-9, X)
    z_m = pollaczek.mixed_mutual(F60, RHO, 1e-9, 1e-9, X)
    assert z_p == pytest.approx(z_c, rel=1e-6)
    assert z_m == pytest.approx(z_c, rel=1e-6)


def test_pollaczek_low_frequency_limit_is_carson_clem():
    """For |m d| << 1 the buried mutual tends to R_e + j (omega mu0 / 2 pi) ln(D_e / d)."""
    f, rho = 1.0, 1000.0  # |m| d ~ 1e-4
    z_p = pollaczek.pollaczek_mutual(f, rho, 1.0, 1.5, 3.0)
    d = np.hypot(0.5, 3.0)
    z_cc = carson.modified_carson_mutual(f, rho, d)
    assert z_p.real == pytest.approx(z_cc.real, rel=1e-2)
    assert z_p.imag == pytest.approx(z_cc.imag, rel=1e-2)


def test_deri_vs_pollaczek_buried_and_mixed():
    """Deri's signed-height form against the exact Pollaczek / mixed integrals: 'a few percent'
    (measured 2026-11-06: 2.0 % on the overhead-to-buried mutual)."""
    z_p = pollaczek.pollaczek_mutual(F60, RHO, 1.5, 1.0, 10.0)
    z_d = deri.deri_mutual(F60, RHO, -1.5, -1.0, 10.0)
    assert abs(z_d - z_p) / abs(z_p) < 3e-2
    z_px = pollaczek.mixed_mutual(F60, RHO, 18.0, 1.5, 15.0)
    z_dx = deri.deri_mutual(F60, RHO, 18.0, -1.5, 15.0)
    assert abs(z_dx - z_px) / abs(z_px) < 3e-2
    z_ps = pollaczek.pollaczek_self(F60, RHO, 1.5, 0.4318)
    z_ds = deri.deri_self(F60, RHO, -1.5, 0.4318)
    assert abs(z_ds - z_ps) / abs(z_ps) < 3e-2


def test_dispatchers_and_matrix_symmetry():
    z = mutual_impedance(F60, RHO, 18.0, -1.5, 15.0, method="exact")
    assert z == pytest.approx(pollaczek.mixed_mutual(F60, RHO, 18.0, 1.5, 15.0), rel=1e-12)
    assert mutual_impedance(F60, RHO, 18.0, -1.5, 15.0, method="carson_clem") == pytest.approx(
        carson.modified_carson_mutual(F60, RHO, np.hypot(19.5, 15.0)), rel=1e-12
    )
    zs = self_impedance(F60, RHO, 18.0, R_COND, method="deri", z_int=0.1e-3)
    assert zs == pytest.approx(deri.deri_self(F60, RHO, 18.0, R_COND, 0.1e-3), rel=1e-12)
    zmat = deri.impedance_matrix(F60, RHO, [18.0, 24.0, -1.5], [0.0, 0.0, 15.0], [R_COND, 0.0056, 0.4318])
    assert zmat.shape == (3, 3)
    assert np.allclose(zmat, zmat.T)
    assert np.all(np.diag(zmat).real >= carson.earth_resistance_ohm_per_m(F60) * 0.9)
