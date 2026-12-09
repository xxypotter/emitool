"""Phase 5 acceptance: multi-conductor line constants and bundle equivalents.

Anchors (textbook closed forms, Glover-Sarma / Kersting / Grainger-Stevenson):
* Equilateral three-phase line, Carson-Clem earth: the earth terms cancel in the positive sequence,
  Z1 = Zs - Zm exactly, X1 = (omega mu0 / 2 pi) ln(D / GMR); Z0 = Zs + 2 Zm.
* Bundle equivalents: GMR_b = (n GMR R^(n-1))^(1/n) with R the bundle circle radius; for two
  subconductors GMR_b = sqrt(GMR d), for four GMR_b = 1.0905 (GMR d^3)^(1/4); resistance R/n.
* Capacitance from Maxwell potential coefficients with the perfect-earth image: C1 of an
  equilateral line equals 2 pi eps0 / (ln(D/r) - ln(H_m/H_s)), H_s = 2h, H_m the mutual image
  distance; the no-earth value 2 pi eps0 / ln(D/r) within a few percent for tall lines.
* Kron reduction of a grounded shield wire equals solving the full system with V_shield = 0.
"""

from __future__ import annotations

import numpy as np
import pytest

from emitool.engine.lines import pul
from emitool.engine.units import EPS0, MU0

F60, RHO = 60.0, 100.0


def _equilateral(d: float, h: float = 20.0, r: float = 0.0153, gmr: float = 0.0122, r_ac: float = 1.0e-4):
    # conductors at the vertices of an equilateral triangle of side d, centroid height h
    s = d / np.sqrt(3.0)
    return [
        pul.LineConductor("a", x_m=-d / 2, z_m=h - s / 2, radius_m=r, gmr_m=gmr, r_ac_ohm_per_m=r_ac, phase="A"),
        pul.LineConductor("b", x_m=d / 2, z_m=h - s / 2, radius_m=r, gmr_m=gmr, r_ac_ohm_per_m=r_ac, phase="B"),
        pul.LineConductor("c", x_m=0.0, z_m=h + s, radius_m=r, gmr_m=gmr, r_ac_ohm_per_m=r_ac, phase="C"),
    ]


def test_equilateral_sequence_impedances_closed_form():
    d = 8.0
    lc = pul.line_constants(_equilateral(d), F60, RHO, method="carson_clem")
    z = lc.z_phase_ohm_per_m
    assert z.shape == (3, 3)
    zs, zm = z[0, 0], z[0, 1]
    assert np.allclose(np.diag(z), zs) and np.allclose(z[np.triu_indices(3, 1)], zm)
    z0, z1, z2 = lc.sequence_impedances_ohm_per_m
    assert z1 == pytest.approx(zs - zm, rel=1e-12)
    assert z2 == pytest.approx(z1, rel=1e-12)
    assert z0 == pytest.approx(zs + 2 * zm, rel=1e-12)
    omega = 2 * np.pi * F60
    assert z1.imag == pytest.approx(omega * MU0 / (2 * np.pi) * np.log(d / 0.0122), rel=1e-12)
    assert z1.real == pytest.approx(1.0e-4, rel=1e-12)  # earth resistance cancels in the positive sequence


def test_bundle_equivalents():
    gmr, r, d = 0.0122, 0.0153, 0.45
    b2 = pul.bundle_equivalent(r, gmr, 2, d)
    assert b2.gmr_m == pytest.approx(np.sqrt(gmr * d), rel=1e-12)
    assert b2.radius_m == pytest.approx(np.sqrt(r * d), rel=1e-12)
    b3 = pul.bundle_equivalent(r, gmr, 3, d)
    assert b3.gmr_m == pytest.approx(np.cbrt(gmr * d * d), rel=1e-12)
    b4 = pul.bundle_equivalent(r, gmr, 4, d)
    assert b4.gmr_m == pytest.approx(1.0905 * (gmr * d**3) ** 0.25, rel=2e-4)
    assert b4.resistance_factor == pytest.approx(0.25)
    lc_single = pul.line_constants(_equilateral(8.0), F60, RHO)
    bundled = [pul.LineConductor(c.name, c.x_m, c.z_m, c.radius_m, c.gmr_m, c.r_ac_ohm_per_m, phase=c.phase, bundle_n=2, bundle_spacing_m=d) for c in _equilateral(8.0)]
    lc_bundle = pul.line_constants(bundled, F60, RHO)
    assert lc_bundle.sequence_impedances_ohm_per_m[1].imag < lc_single.sequence_impedances_ohm_per_m[1].imag
    assert lc_bundle.sequence_impedances_ohm_per_m[1].real == pytest.approx(0.5e-4, rel=1e-12)


def test_capacitance_against_image_closed_form():
    d, h, r = 8.0, 20.0, 0.0153
    conds = _equilateral(d, h=h, r=r)
    lc = pul.line_constants(conds, F60, RHO)
    c_matrix = lc.c_phase_f_per_m
    assert np.allclose(c_matrix, c_matrix.T)
    # exact: positive-sequence capacitance from the potential coefficients of this geometry
    hs = [2 * c.z_m for c in conds]
    hm = []
    for i in range(3):
        for j in range(i + 1, 3):
            hm.append(np.hypot(conds[i].x_m - conds[j].x_m, conds[i].z_m + conds[j].z_m))
    p_self = np.mean([np.log(h_ / r) for h_ in hs]) / (2 * np.pi * EPS0)
    p_mut = np.mean([np.log(h_ / d) for h_ in hm]) / (2 * np.pi * EPS0)
    c1_ref = 1.0 / (p_self - p_mut)
    c0, c1, c2 = lc.sequence_capacitances_f_per_m
    # the untransposed triangle has slightly unequal heights, so the sequence matrix carries small
    # off-diagonal terms: the averaged closed form holds to about 1e-3
    assert c1 == pytest.approx(c1_ref, rel=1e-2)
    assert c1 == pytest.approx(2 * np.pi * EPS0 / np.log(d / r), rel=3e-2)  # no-earth textbook value
    # exact matrix identity: sequence capacitances are the diagonal of A^-1 C A
    a = np.exp(2j * np.pi / 3)
    amat = np.array([[1, 1, 1], [1, a * a, a], [1, a, a * a]])
    c012 = np.linalg.inv(amat) @ c_matrix @ amat
    assert np.allclose([c0, c1, c2], np.real(np.diag(c012)), rtol=1e-12)
    assert c0 < c1
    y = lc.y_phase_s_per_m
    assert np.allclose(y.imag, 2 * np.pi * F60 * c_matrix) and np.allclose(y.real, 0.0)


def test_kron_reduction_equals_grounded_shield_solve():
    conds = _equilateral(8.0) + [pul.LineConductor("sw", x_m=0.0, z_m=30.0, radius_m=0.0056, gmr_m=0.0044, r_ac_ohm_per_m=2.0e-3, kind="shield")]
    lc = pul.line_constants(conds, F60, RHO, method="deri")
    z_full = lc.z_ohm_per_m
    assert z_full.shape == (4, 4) and np.allclose(z_full, z_full.T)
    z_red = lc.z_phase_ohm_per_m
    assert z_red.shape == (3, 3)
    rng = np.random.default_rng(1)
    i_phase = rng.standard_normal(3) + 1j * rng.standard_normal(3)
    # full system with the shield grounded (V_s = 0): solve for the shield current, then phase drops
    i_s = -z_full[3, :3] @ i_phase / z_full[3, 3]
    v_full = z_full[:3, :3] @ i_phase + z_full[:3, 3] * i_s
    assert np.allclose(z_red @ i_phase, v_full, rtol=1e-12)
    assert lc.shield_current_factors.shape == (1, 3)
    assert np.allclose(lc.shield_current_factors @ i_phase, i_s)
    # removing the shield's coupling restores the bare-phase matrix
    assert np.allclose(pul.kron_reduce(z_full, [0, 1, 2], [3]), z_red)


def test_line_constants_summary_and_units():
    lc = pul.line_constants(_equilateral(8.0), F60, RHO)
    s = lc.summary()
    assert s["frequency_hz"] == 60.0 and s["n_conductors"] == 3 and s["n_phase"] == 3
    assert abs(complex(s["z1_ohm_per_km"]) - lc.sequence_impedances_ohm_per_m[1] * 1e3) < 1e-12
    assert s["c1_nf_per_km"] == pytest.approx(lc.sequence_capacitances_f_per_m[1] * 1e12, rel=1e-12)
    assert s["method"] == "carson_clem"
