"""Phase 9c acceptance (item F) against published closed forms and trends.

Anchors
-------
DIPOLE-1  Centre-fed thin dipole in free space, L = lambda / 2: the induced-EMF input impedance
          (Balanis, Antenna Theory, section 8.5, eqs. 8-60a and 8-60b with C = 0.5772), computed
          here with scipy's sine and cosine integrals, is 73.13 + j42.54 ohm with eta = 120 pi
          (73.08 + j42.52 with the exact eta_0). The induced-EMF method assumes the sinusoidal
          current of an infinitely thin wire, so it is the a -> 0 limit of a moment-method solve:
          the full-wave solve with a two-node (delta-gap type) feed must land within 3 % on |Z_in|
          in the thin-wire limit (a = L / 1e8), the reactance within 5 % at a = L / 1e4,
          where the resistance carries the finite-radius correction of King's theory (above the
          induced-EMF value and decreasing towards it with the radius; 79 + j43 ohm at a = L / 1e4,
          what NEC-type codes give for such a wire), and the resonance X_in = 0 sits a few percent
          below L = lambda / 2.
TREND-1   A horizontal buried wire: above the frequency where the inductive reactance exceeds the
          low-frequency resistance, |Z| is monotone non-decreasing (Grcev's rod and wire curves);
          the static-referenced |Z| (uniform gauge term taken off) starts within 5 % of Sunde's
          resistance and is reported only while |k| D <= 0.3 (NaN above; its first-order derivation
          holds nowhere else, so no trend is asserted on it beyond that bound).
TREND-2   A 10 m rod in 100 ohm m soil: |Z| at 1 MHz exceeds its DC resistance.
PASSIVE   Re(Z_in) > 0 at every frequency of the example sweeps.
E2E       The two shipped examples through the CLI; the grid example's sweep time is recorded
          (not asserted, so that a busy machine cannot fail a physics test; the measured timings
          are in docs/fullwave.md).
"""

from __future__ import annotations

import json
import time

import numpy as np
import pytest
from scipy.special import sici

from emitool.engine.fullwave import kernels as fwk
from emitool.engine.fullwave import solve as fws
from emitool.engine.geometry import Polyline
from emitool.engine.grounding import greens, mom
from emitool.engine.models import SoilModel
from emitool.engine.units import EPS0, MU0

C0 = 299_792_458.0
ETA0 = float(np.sqrt(MU0 / EPS0))
EULER_GAMMA = 0.5772156649015329
COPPER = {"sigma_s_per_m": 5.8e7, "mu_r": 1.0}
RHO = 100.0
EPS_R = 10.0


def induced_emf_impedance(length_m: float, radius_m: float, f_hz: float, eta: float = ETA0) -> complex:
    """Balanis eqs. 8-60a, 8-60b: dipole input impedance referred to the current maximum."""
    k = 2.0 * np.pi * f_hz / C0
    kl = k * length_m
    si_kl, ci_kl = sici(kl)
    si_2kl, ci_2kl = sici(2.0 * kl)
    _, ci_a = sici(2.0 * k * radius_m**2 / length_m)
    r = (eta / (2.0 * np.pi)) * (EULER_GAMMA + np.log(kl) - ci_kl + 0.5 * np.sin(kl) * (si_2kl - 2.0 * si_kl) + 0.5 * np.cos(kl) * (EULER_GAMMA + np.log(kl / 2.0) + ci_2kl - 2.0 * ci_kl))
    x = (eta / (4.0 * np.pi)) * (2.0 * si_kl + np.cos(kl) * (2.0 * si_kl - si_2kl) - np.sin(kl) * (2.0 * ci_kl - ci_2kl - ci_a))
    return complex(r, x)


def dipole(length_m: float, radius_m: float, gap_m: float) -> tuple[list[mom.Electrode], np.ndarray, np.ndarray]:
    up = mom.Electrode("arm_up", Polyline(np.array([[0.0, 0.0, gap_m / 2.0], [0.0, 0.0, length_m / 2.0]])), radius_m)
    down = mom.Electrode("arm_down", Polyline(np.array([[0.0, 0.0, -gap_m / 2.0], [0.0, 0.0, -length_m / 2.0]])), radius_m)
    return [up, down], up.geometry.points_m[0], down.geometry.points_m[0]


def test_induced_emf_closed_form_reproduces_the_textbook_value():
    length = C0 / 1e6 / 2.0
    z = induced_emf_impedance(length, length / 1e4, 1e6, eta=120.0 * np.pi)
    assert z.real == pytest.approx(73.13, abs=0.01)
    assert z.imag == pytest.approx(42.54, abs=0.01)
    z0 = induced_emf_impedance(length, length / 1e4, 1e6)
    assert z0.real == pytest.approx(73.08, abs=0.01) and z0.imag == pytest.approx(42.52, abs=0.01)
    # the radius enters the reactance only, through Ci(2 k a^2 / l), and weakly
    z_thin = induced_emf_impedance(length, length / 1e8, 1e6)
    assert z_thin.real == pytest.approx(z0.real, rel=1e-12) and abs(z_thin.imag - z0.imag) < 0.05


def _dipole_solve(length: float, radius: float, f: float, n_per_arm: int = 60, n_gauss: int = 4):
    els, feed_a, feed_b = dipole(length, radius, gap_m=1e-3)
    return fws.solve_fullwave(els, fwk.Medium.free_space(), f, injection_point=feed_a, return_point=feed_b, max_segment_m=length / n_per_arm, n_gauss=n_gauss, segments_per_wavelength=10)


def test_half_wave_dipole_in_free_space_against_the_induced_emf_method(record_property):
    f = 1e6
    lam = C0 / f
    length = lam / 2.0
    z_ref = induced_emf_impedance(length, length / 1e4, f)
    # the a = L / 1e4 wire: reactance within 5 % (a delta-gap feed's reactance moves
    # logarithmically with the feed segment length), resistance above the induced-EMF value by
    # the finite-radius correction (less than 10 %), |Z| within 8 %
    sol = _dipole_solve(length, length / 1e4, f)
    z = sol.impedance_ohm
    record_property("dipole_z_in_a_1e-4L", (z.real, z.imag))
    record_property("dipole_z_induced_emf", (z_ref.real, z_ref.imag))
    assert abs(z.imag / z_ref.imag - 1.0) < 5e-2
    assert z_ref.real < z.real < 1.10 * z_ref.real
    assert abs(abs(z) / abs(z_ref) - 1.0) < 8e-2
    assert z.imag > 0.0  # inductive at exactly lambda / 2, as the closed form
    assert sol.impedance_static_reference_ohm == sol.impedance_ohm  # no uniform term with a two-node feed
    # the thin-wire limit a = L / 1e8: |Z_in| within 3 % of the induced-EMF value, and the resistance
    # decreases monotonically towards it as the wire gets thinner (King's finite-radius correction)
    r_prev = z.real
    for ratio in (1e6, 1e8):
        z_thin = _dipole_solve(length, length / ratio, f).impedance_ohm
        assert z_ref.real < z_thin.real < r_prev
        r_prev = z_thin.real
    record_property("dipole_z_in_a_1e-8L", (z_thin.real, z_thin.imag))
    assert abs(abs(z_thin) / abs(z_ref) - 1.0) < 3e-2
    assert abs(z_thin.real / z_ref.real - 1.0) < 3.5e-2
    assert abs(z_thin.imag / z_ref.imag - 1.0) < 3e-2
    # the current is largest at the feed and vanishes towards the ends (sinusoidal standing wave)
    i_mag = np.abs(sol.series_currents_a)
    mid = sol.segmentation.mid[:, 2]
    assert i_mag[np.argmin(np.abs(mid))] == pytest.approx(i_mag.max(), rel=0.05)
    assert i_mag[np.argmax(np.abs(mid))] < 0.1 * i_mag.max()
    # resonance (X_in = 0) a few percent below L = lambda / 2: sweep the frequency at fixed length
    els, feed_a, feed_b = dipole(length, length / 1e4, gap_m=1e-3)
    freqs = np.linspace(0.90, 1.0, 11) * f
    sw = fws.sweep_fullwave(els, fwk.Medium.free_space(), freqs, injection_point=feed_a, return_point=feed_b, max_segment_m=length / 60.0)
    x = sw.impedance_ohm.imag
    assert x[0] < 0.0 < x[-1]
    k = int(np.argmax(x > 0.0))
    f_res = freqs[k - 1] - x[k - 1] * (freqs[k] - freqs[k - 1]) / (x[k] - x[k - 1])
    l_over_lambda = length * f_res / C0
    record_property("dipole_resonance_l_over_lambda", float(l_over_lambda))
    assert 0.46 < l_over_lambda < 0.495
    assert np.all(sw.impedance_ohm.real > 0.0)
    # convergence: halving the segments moves |Z_in| by less than 1.5 %, doubling the Gauss order by less than 0.1 %
    coarse = _dipole_solve(length, length / 1e4, f, n_per_arm=30)
    assert abs(abs(coarse.impedance_ohm) / abs(z) - 1.0) < 1.5e-2
    fine = _dipole_solve(length, length / 1e4, f, n_gauss=8)
    assert abs(abs(fine.impedance_ohm) / abs(z) - 1.0) < 1e-3


def test_short_dipole_radiation_resistance():
    """A short dipole (L = 0.1 lambda) has the triangular current whose radiation resistance is
    20 pi^2 (L / lambda)^2 = 1.974 ohm (Balanis eq. 4-37 referred to the feed), independent of the
    radius: the solve lands within 6 % at a = L / 1e4 and within 4 % at a = L / 1e6."""
    f = 1e6
    length = 0.1 * C0 / f
    r_ref = 20.0 * np.pi**2 * 0.1**2
    for ratio, tol in ((1e4, 6e-2), (1e6, 4e-2)):
        z = _dipole_solve(length, length / ratio, f).impedance_ohm
        assert abs(z.real / r_ref - 1.0) < tol
        assert z.imag < -1000.0  # strongly capacitive


def _wire(length: float, depth: float = 0.5, radius: float = 0.005) -> mom.Electrode:
    return mom.Electrode("wire", Polyline(np.array([[0.0, 0.0, -depth], [length, 0.0, -depth]])), radius, **COPPER)


def _rod(length: float = 10.0, radius: float = 0.0079) -> mom.Electrode:
    return mom.Electrode("rod", Polyline(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -length]])), radius, **COPPER)


def test_horizontal_wire_impedance_is_monotone_above_the_inductive_corner():
    earth = fwk.Medium.earth(RHO, EPS_R)
    freqs = np.array([50.0, 1e2, 2e2, 5e2, 1e3, 2e3, 5e3, 1e4, 2e4, 5e4, 1e5, 2e5, 5e5, 1e6, 2e6, 5e6, 1e7])
    wire = _wire(20.0)
    sw = fws.sweep_fullwave([wire], earth, freqs, injection_point=np.array([0.0, 0.0, -0.5]), max_segment_m=0.5)
    z = sw.impedance_ohm
    assert np.all(z.real > 0.0)
    # the inductive corner: the reactance exceeds the low-frequency resistance (a lossy buried wire
    # tends to its characteristic impedance with an angle below 45 degrees, so X never exceeds R(f))
    r_lf = z[0].real
    above = np.flatnonzero(z.imag > r_lf)
    assert 2 <= above.size <= freqs.size - 4, "the sweep must reach the inductive region"
    k0 = int(above[0])
    mag = np.abs(z[k0:])
    assert np.all(np.diff(mag) >= -1e-9 * mag[:-1])
    assert np.all(np.degrees(np.angle(z)) < 45.0)
    # the raw Lorenz-gauge magnitude dips by a few percent before the corner (the uniform gauge
    # term grows as sqrt(f)); the static reference is reported while |k| D <= 0.3 (D = 20.0 m for
    # this wire and its image: up to 2 kHz) and NaN above, where its derivation no longer holds
    dip = np.min(np.abs(z)) / abs(z[0])
    assert 0.95 < dip < 1.0
    zs = sw.impedance_static_reference_ohm
    shown = np.isfinite(zs)
    assert shown.tolist() == (freqs <= 2e3).tolist()
    assert np.all(zs.imag[shown][1:] > 0.0)
    assert np.all(np.diff(np.abs(zs[shown])) >= -1e-9 * np.abs(zs[shown][:-1]))
    # the low-frequency value is Sunde's horizontal wire within a few percent (below it, as
    # non-uniform leakage must), the static reference closer than the raw value
    r_sunde = greens.horizontal_wire_resistance_sunde(RHO, 20.0, 0.005, 0.5)
    assert 0.95 < abs(z[0]) / r_sunde < 1.0
    assert abs(abs(zs[0]) / r_sunde - 1.0) < abs(abs(z[0]) / r_sunde - 1.0)
    assert abs(z[-1]) > 2.0 * abs(z[0])


def test_rod_impedance_at_1_mhz_exceeds_its_dc_resistance():
    earth = fwk.Medium.earth(RHO, EPS_R)
    rod = _rod()
    lf = mom.solve_grounding([rod], SoilModel.uniform(RHO), max_segment_m=0.5)
    hf = fws.solve_fullwave([rod], earth, 1e6, injection_point=np.array([0.0, 0.0, 0.0]), max_segment_m=0.5)
    assert abs(hf.impedance_ohm) > 1.1 * lf.resistance_ohm
    assert hf.impedance_ohm.real > 0.0 and hf.impedance_ohm.imag > 0.0
    # the far end of the rod carries a smaller potential than the top at 1 MHz (attenuation)
    assert abs(hf.node_potentials[hf.far_node]) < 0.9 * abs(hf.node_potentials[hf.injection_node])


@pytest.mark.parametrize("name", ["rod_harmonic_impedance.toml", "grid_harmonic_impedance.toml"])
def test_examples_end_to_end_passive_and_timed(examples_dir, tmp_path, name, record_property):
    from typer.testing import CliRunner

    from emitool.cli.main import app

    runner = CliRunner()
    t0 = time.perf_counter()
    r = runner.invoke(app, ["run", str(examples_dir / name), "--out", str(tmp_path), "--json"])
    elapsed = time.perf_counter() - t0
    assert r.exit_code == 0, r.output
    s = json.loads(r.output)
    record_property(f"{name}_run_s", round(elapsed, 2))
    record_property(f"{name}_sweep_s", s["timing"]["sweep_s"])
    assert s["kind"] == "em_fields"
    rows = s["sweep"]
    assert rows[0]["frequency_hz"] == 50.0 and rows[-1]["frequency_hz"] == 1e7
    assert all(row["impedance_ohm"]["real"] > 0.0 for row in rows)
    mags = np.array([row["impedance_ohm"]["magnitude"] for row in rows])
    assert mags[-1] > mags[0]
    assert s["segment_rule"]["max_segment_m"] <= s["segment_rule"]["allowed_max_segment_m"]
    if name.startswith("rod"):
        assert abs(mags[0] / greens.rod_resistance_dwight(RHO, 10.0, 0.0079) - 1.0) < 1.5e-2
        assert s["n_segments"] == 20
    else:
        assert s["n_segments"] == 400 and s["total_length_m"] == pytest.approx(200.0)
        assert 2.0 < mags[0] < 3.5  # a 20 m square grid with 5 m meshes in 100 ohm m soil
    # the static reference is null above the |k| D bound and present below it
    valid = [row["impedance_static_reference_ohm"]["valid"] for row in rows]
    assert valid[0] is True and valid[-1] is False and valid == sorted(valid, reverse=True)
    assert rows[-1]["impedance_static_reference_ohm"]["magnitude"] is None
    assert s["static_reference"]["valid_up_to_hz"] == (2e3 if name.startswith("rod") else 1e3)
