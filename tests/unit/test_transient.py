"""Phase 9d acceptance (item T): transients by the frequency-domain method on the full-wave sweep.

Method under test (Grcev and Dawalibi 1990; Grcev 1996): the injected current i(t) is sampled on a
uniform grid, transformed with I_k = dt sum_n i_n exp(-j 2 pi k n / N) (numpy rfft scaled by dt),
multiplied by the harmonic transfer functions interpolated onto the FFT grid (PCHIP of ln|H| and of
the unwrapped phase against ln f, the DC bin from the quasi-static solve, held above the highest
sweep frequency) and transformed back with v = irfft(H_k I_k) / dt. Impulse impedance
Z_imp = v_max / i_max and impulse coefficient A = Z_imp / R_LF after Grcev 2009.

Closed forms used here are written independently of the module under test:

* Heidler current (Heidler 1985, the IEC 62305-1 form) i = (I0 / eta) x^n / (1 + x^n) exp(-t / tau2),
  x = t / tau1, eta = exp(-(tau1 / tau2) (n tau2 / tau1)^(1/n)), and its derivative;
* double exponential i = I0 (exp(-alpha t) - exp(-beta t)), crest at ln(beta / alpha) / (beta - alpha),
  derivative and Fourier transform I0 [1 / (alpha + j w) - 1 / (beta + j w)];
* the series R-L response v = R i + L di/dt.

Measured values (docs/transients.md repeats them):

* (b1) R-L with the smooth Heidler current: the exact transfer on the FFT grid agrees with
  R i + L di/dt to 9.8e-11 of the crest of v; with the transfer sampled at 6 points per decade and
  interpolated the response band is 5.1e-5 of the crest (the interpolated transfer itself is within
  8.6e-4 of R + j w L; asserted below 1e-4, a factor 2 margin);
* (b2) R-L with the double exponential: the step L I0 (beta - alpha) of the exact response at t = 0
  is reproduced by the band-limited reconstruction with Gibbs ringing of about 0.25 / n of the
  crest at sample n (19.5 % at sample 1, 2.5 % at 10, 0.83 % at 30, 0.42 % at 60, 0.25 % at 100,
  0.025 % at 1000); it falls below 1e-2 from sample 25 on (1.04 % at sample 24, 0.9995 % at 25,
  the 1 % point of the 0.25 / n law) and, since the onset kink is also the wrap point of the
  periodic grid, from 25 samples before the end of the window backwards; asserted below 1e-2 from
  sample 30 to 30 samples before the end (a 17 % margin) with the crossing pinned at sample 25;
* (d) interpolation band on the 10 m rod from the 17-point sweep of the harmonic example: 0.77 % in
  |Z| and 0.79 degree in phase at the geometric midpoints of neighbouring sweep frequencies, the
  largest in the inductive rise between 300 kHz and 10 MHz (asserted below 2 % and 2 degrees);
* (e) spectrum convention: the discrete spectrum of the sampled double exponential agrees with the
  analytic transform within 1e-3 up to f_nyq / 40 (6.5e-4; 1.05e-3 at f_nyq / 30) and the deviation
  at f_nyq / 10 is the Euler-Maclaurin alias term dt^2 i'(0+) / 12 of the kink at t = 0,
  (pi / 10)^2 / 12 = 8.2e-3 relative (8.4e-3 measured), independent of dt; 1e-3 up to
  f_nyq / 10 is not reachable by the plain DFT of a kinked waveform (docs/transients.md);
* (g) causality through the rod's interpolated Z with a 20 us delay: |v| before the onset is
  2.9e-3 of the crest within 10 dt of it, 8.8e-4 two microseconds before it and 8.6e-4 ten
  microseconds before it with the 17-point sweep, not 1e-6. Two causes,
  both demonstrated in the test: the interpolated transfer function is not exactly causal (PCHIP of
  magnitude and phase does not keep the Kramers-Kronig relation; the leak falls to 3.0e-4 at
  16 points per decade), and the Lorenz-gauge term -K (j omega)^(1/2) of the harmonic impedance has
  a t^(-3/2) impulse response whose periodic images set a floor of 3.0e-4 at L = 0.655 ms (2.2e-5
  once that term is taken off, relative to the Lorenz-gauge crest; 4.1e-5 with a 2.6 ms window);
* (h) the Heidler crest is 0.15 % below i0 for n = 10, tau1 = 1 us, tau2 = 50 us (eta is the
  approximate crest correction);
* (i) on the tail, where the current varies slowly (20 to 200 us), touch and step follow the
  quasi-static transfers (R_LF - phi_dc) i(t) and (phi_dc,p - phi_dc,q) i(t) within 1 % (0.990 to
  0.995 measured, asserted 2 %) while the GPR departs from R_LF i(t) by up to 7.5 % there (the
  Lorenz-gauge term, which cancels in the differences).

The lower bounds on error quantities (the interpolation band, the acausal leak, the chord error)
are regression pins of the present state, labelled as such beside the acceptance bounds: they are
to be lowered when a Kramers-Kronig-consistent interpolation replaces the PCHIP of magnitude and
phase, not loosened.
"""

from __future__ import annotations

import json
import re
import tomllib

import numpy as np
import pytest
from scipy.optimize import brentq

from emitool.engine.fullwave import kernels as fwk
from emitool.engine.fullwave import solve as fws
from emitool.engine.geometry import Polyline
from emitool.engine.grounding import greens, mom
from emitool.engine.models import SoilModel
from emitool.engine.transient import response as tr
from emitool.engine.transient import waveforms as wf

COPPER = {"sigma_s_per_m": 5.8e7, "mu_r": 1.0}
RHO = 100.0
EPS_R = 10.0
ORIGIN = np.zeros(3)

# illustrative waveform parameters of the tests (not standard waveforms)
I0 = 1.0e4
TAU1, TAU2, N_H = 1.0e-6, 50.0e-6, 10
ALPHA, BETA = 1.4e4, 6.0e6
R_OHM, L_H = 10.0, 1.0e-5


# --------------------------------------------------------------------------------------
# Independent closed forms (never imported from the module under test)
# --------------------------------------------------------------------------------------
def heidler_eta(tau1: float, tau2: float, n: int) -> float:
    return float(np.exp(-(tau1 / tau2) * (n * tau2 / tau1) ** (1.0 / n)))


def heidler(t, i0: float, tau1: float, tau2: float, n: int, delay: float = 0.0) -> np.ndarray:
    tt = np.asarray(t, dtype=float) - delay
    out = np.zeros_like(tt)
    m = tt > 0.0
    x = tt[m] / tau1
    out[m] = (i0 / heidler_eta(tau1, tau2, n)) * x**n / (1.0 + x**n) * np.exp(-tt[m] / tau2)
    return out


def heidler_derivative(t, i0: float, tau1: float, tau2: float, n: int, delay: float = 0.0) -> np.ndarray:
    tt = np.asarray(t, dtype=float) - delay
    out = np.zeros_like(tt)
    m = tt > 0.0
    x = tt[m] / tau1
    g = x**n / (1.0 + x**n)
    dg = n * x ** (n - 1) / (tau1 * (1.0 + x**n) ** 2)
    out[m] = (i0 / heidler_eta(tau1, tau2, n)) * np.exp(-tt[m] / tau2) * (dg - g / tau2)
    return out


def double_exp(t, i0: float, alpha: float, beta: float, delay: float = 0.0) -> np.ndarray:
    tt = np.asarray(t, dtype=float) - delay
    out = np.zeros_like(tt)
    m = tt >= 0.0
    out[m] = i0 * (np.exp(-alpha * tt[m]) - np.exp(-beta * tt[m]))
    return out


def double_exp_derivative(t, i0: float, alpha: float, beta: float, delay: float = 0.0) -> np.ndarray:
    tt = np.asarray(t, dtype=float) - delay
    out = np.zeros_like(tt)
    m = tt >= 0.0
    out[m] = i0 * (-alpha * np.exp(-alpha * tt[m]) + beta * np.exp(-beta * tt[m]))
    return out


def double_exp_spectrum(f, i0: float, alpha: float, beta: float, delay: float = 0.0) -> np.ndarray:
    w = 2.0 * np.pi * np.asarray(f, dtype=float)
    return i0 * (1.0 / (alpha + 1j * w) - 1.0 / (beta + 1j * w)) * np.exp(-1j * w * delay)


def double_exp_crest_time(alpha: float, beta: float) -> float:
    return float(np.log(beta / alpha) / (beta - alpha))


def _rod(length: float = 10.0, radius: float = 0.0079) -> mom.Electrode:
    return mom.Electrode("rod", Polyline(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -length]])), radius, **COPPER)


def _earth() -> fwk.Medium:
    return fwk.Medium.earth(RHO, EPS_R)


def _example_sweep(examples_dir) -> list[float]:
    data = tomllib.loads((examples_dir / "rod_harmonic_impedance.toml").read_text(encoding="utf-8"))
    assert len(data["frequency"]["sweep_hz"]) == 17
    return [float(f) for f in data["frequency"]["sweep_hz"]]


def _rl_on_grid(grid) -> np.ndarray:
    return R_OHM + 1j * 2.0 * np.pi * grid.frequency_hz * L_H


# --------------------------------------------------------------------------------------
# Time grid and spectrum convention
# --------------------------------------------------------------------------------------
def test_time_grid_definition():
    g = tr.TimeGrid.build(1.0e-8, 4.0e-4)
    assert g.n_fft == 65536 and g.n_fft * g.dt_s >= 4.0e-4 and (g.n_fft // 2) * g.dt_s < 4.0e-4
    assert g.length_s == pytest.approx(65536 * 1.0e-8, rel=1e-15)
    assert g.time_s.shape == (g.n_fft,) and g.time_s[1] == pytest.approx(1.0e-8) and g.time_s[0] == 0.0
    assert g.frequency_hz.shape == (g.n_fft // 2 + 1,) and g.frequency_hz[0] == 0.0
    assert g.df_hz == pytest.approx(1.0 / g.length_s, rel=1e-15) and g.frequency_hz[1] == pytest.approx(g.df_hz)
    assert g.f_nyquist_hz == pytest.approx(0.5 / 1.0e-8) and g.frequency_hz[-1] == pytest.approx(g.f_nyquist_hz)
    # an exact power of two is kept, one sample more goes to the next power
    assert tr.TimeGrid.build(1.0e-8, 65536 * 1.0e-8).n_fft == 65536
    assert tr.TimeGrid.build(1.0e-8, 65537 * 1.0e-8).n_fft == 131072
    with pytest.raises(ValueError, match="window_s"):
        tr.TimeGrid.build(1.0e-8, 1.0e-8)


def test_spectrum_convention_against_the_analytic_double_exponential():
    """(e) dt * rfft of the sampled double exponential against I0 [1/(alpha + jw) - 1/(beta + jw)]:
    within 1e-3 up to f_nyq / 40 (6.5e-4 there, 1.05e-3 at f_nyq / 30, 4.5e-4 at f_nyq / 50); the
    DC bin equals the charge I0 (1/alpha - 1/beta) to 1e-6 (7e-7); and the deviation at f_nyq / 10
    is the alias term of the kink at t = 0, dt^2 i'(0+) / 12 relative to |I(f)| = I0 (beta - alpha)
    / w^2 there, which is (pi / 10)^2 / 12 = 8.2e-3 whatever dt (Poisson summation of the 1 / w^2
    tail; 8.4e-3 measured at both time steps)."""
    g = tr.TimeGrid.build(1.0e-8, 1.0e-3)
    i = double_exp(g.time_s, I0, ALPHA, BETA)
    spec = tr.spectrum(i, g.dt_s)
    assert spec.shape == g.frequency_hz.shape
    exact = double_exp_spectrum(g.frequency_hz, I0, ALPHA, BETA)
    rel = np.abs(spec - exact) / np.abs(exact)
    assert abs(spec[0] / (I0 * (1.0 / ALPHA - 1.0 / BETA)) - 1.0) < 1e-6
    f = g.frequency_hz
    assert np.max(rel[(f > 0.0) & (f <= g.f_nyquist_hz / 40.0)]) < 1e-3
    assert np.max(rel[(f > 0.0) & (f <= g.f_nyquist_hz / 50.0)]) < 5e-4
    k10 = int(np.argmin(np.abs(f - g.f_nyquist_hz / 10.0)))
    alias = (np.pi / 10.0) ** 2 / 12.0
    assert rel[k10] == pytest.approx(alias, rel=0.1)
    # the same ratio at half the time step: the alias term does not depend on dt
    g2 = tr.TimeGrid.build(5.0e-9, 1.0e-3)
    spec2 = tr.spectrum(double_exp(g2.time_s, I0, ALPHA, BETA), g2.dt_s)
    exact2 = double_exp_spectrum(g2.frequency_hz, I0, ALPHA, BETA)
    k10b = int(np.argmin(np.abs(g2.frequency_hz - g2.f_nyquist_hz / 10.0)))
    assert abs(spec2[k10b] - exact2[k10b]) / abs(exact2[k10b]) == pytest.approx(alias, rel=0.1)
    # the delay is a phase factor
    spec_d = tr.spectrum(double_exp(g.time_s, I0, ALPHA, BETA, delay=2.0e-5), g.dt_s)
    exact_d = double_exp_spectrum(g.frequency_hz, I0, ALPHA, BETA, delay=2.0e-5)
    assert np.max(np.abs(spec_d - exact_d)[f <= g.f_nyquist_hz / 40.0]) < 1e-3 * np.abs(exact_d[0])


# --------------------------------------------------------------------------------------
# (a) resistive ground: v = R i for every waveform kind, exact transfer and interpolated transfer
# --------------------------------------------------------------------------------------
def _waveform(kind: str, tmp_path):
    from emitool.io import loader

    if kind == "double_exponential":
        return wf.DoubleExponential(I0, ALPHA, BETA)
    if kind == "heidler":
        return wf.Heidler(I0, TAU1, TAU2, N_H)
    t = np.arange(0.0, 6.0e-4 + 0.5e-7, 1.0e-7)
    path = tmp_path / "current.csv"
    rows = ["time_s,current_a"] + [f"{tk:.10e},{ik:.10e}" for tk, ik in zip(t, heidler(t, I0, TAU1, TAU2, N_H), strict=True)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    time_s, current_a = loader.read_current_samples(path)
    assert time_s.shape == t.shape and current_a[0] == 0.0
    return wf.Sampled(time_s, current_a)


@pytest.mark.parametrize("kind", ["double_exponential", "heidler", "sampled"])
def test_resistive_ground_gives_r_times_the_current(kind, tmp_path):
    g = tr.TimeGrid.build(1.0e-8, 1.0e-3)
    w = _waveform(kind, tmp_path)
    i = w(g.time_s)
    assert i.shape == g.time_s.shape and np.max(np.abs(i)) > 0.9 * I0
    spec = tr.spectrum(i, g.dt_s)
    v = tr.transient_response(np.full(g.frequency_hz.shape, R_OHM, dtype=complex), spec, g)
    assert v.shape == i.shape
    assert np.max(np.abs(v - R_OHM * i)) < 1e-9 * R_OHM * np.max(np.abs(i))
    # the same R at 20 log-spaced sweep points plus R at DC through the interpolation
    f_sweep = np.logspace(np.log10(g.df_hz), np.log10(g.f_nyquist_hz), 20)
    f_sweep[0] = g.df_hz
    h = tr.interpolate_transfer(f_sweep, np.full(20, R_OHM, dtype=complex), R_OHM, g.frequency_hz)
    assert h.shape == g.frequency_hz.shape and np.allclose(h, R_OHM, rtol=1e-12, atol=0.0)
    v2 = tr.transient_response(h, spec, g)
    assert np.max(np.abs(v2 - R_OHM * i)) < 1e-9 * R_OHM * np.max(np.abs(i))
    # the sampled waveform is the Heidler one between its samples: linear interpolation is exact at
    # the sample instants, which lie on the FFT grid every tenth sample
    if kind == "sampled":
        exact = heidler(g.time_s, I0, TAU1, TAU2, N_H)
        on_samples = (np.arange(g.n_fft) % 10 == 0) & (g.time_s <= 6.0e-4)
        assert np.max(np.abs(i[on_samples] - exact[on_samples])) < 1e-9 * I0
        # between the samples the chord error of the 0.1 us sampling on the front, below
        # h^2 max|i''| / 8 with |i''| up to about 13 I0 / tau1^2 for n = 10 (1.6e-2 I0; measured 1.3e-2 I0, |i''| 11 I0 / tau1^2)
        chord = float(np.max(np.abs(i - exact)))
        assert chord < (1.0e-7) ** 2 * 13.0 * I0 / TAU1**2 / 8.0
        # regression pin of the present state (not acceptance): the chord error of the linear interpolation
        assert chord == pytest.approx(1.3e-2 * I0, rel=0.25)
        assert np.all(i[g.time_s > 6.0e-4 + 1e-12] == i[np.argmin(np.abs(g.time_s - 6.0e-4))])


# --------------------------------------------------------------------------------------
# (b1) series R-L with the smooth Heidler current
# --------------------------------------------------------------------------------------
def test_rl_series_with_the_heidler_current_exact_and_interpolated_transfer():
    """Exact R + j w L on the FFT grid: v = R i + L di/dt to 1e-6 of the crest of v at every sample
    (9.8e-11 measured; the spectral derivative of a C^9 waveform whose spectrum is 4e-16 of its
    maximum at Nyquist and whose tail is 4e-12 of the crest at the end of the window). With the
    transfer sampled at 6 points per decade from df to f_nyq and interpolated (PCHIP of ln|H| and
    phase against ln f) the response band is 5.1e-5 of the crest (the interpolated transfer within
    8.6e-4 of R + j w L), asserted below 1e-4."""
    g = tr.TimeGrid.build(1.0e-8, 1.0e-3)
    i = heidler(g.time_s, I0, TAU1, TAU2, N_H)
    assert abs(i[-1]) < 1e-3 * np.max(i)
    spec = tr.spectrum(i, g.dt_s)
    assert abs(spec[-1]) < 1e-3 * np.max(np.abs(spec))
    v_exact = R_OHM * i + L_H * heidler_derivative(g.time_s, I0, TAU1, TAU2, N_H)
    crest = float(np.max(np.abs(v_exact)))
    v = tr.transient_response(_rl_on_grid(g), spec, g)
    assert np.max(np.abs(v - v_exact)) < 1e-6 * crest
    # interpolated transfer
    n_dec = np.log10(g.f_nyquist_hz / g.df_hz)
    f_sweep = np.logspace(np.log10(g.df_hz), np.log10(g.f_nyquist_hz), int(np.ceil(6.0 * n_dec)) + 1)
    f_sweep[0], f_sweep[-1] = g.df_hz, g.f_nyquist_hz
    h_sweep = R_OHM + 1j * 2.0 * np.pi * f_sweep * L_H
    h = tr.interpolate_transfer(f_sweep, h_sweep, R_OHM + 0j, g.frequency_hz)
    assert h[0] == R_OHM
    v_i = tr.transient_response(h, spec, g)
    band = float(np.max(np.abs(v_i - v_exact)) / crest)
    assert band < 1e-4, band
    h_band = float(np.max(np.abs(h[1:] / _rl_on_grid(g)[1:] - 1.0)))
    assert h_band < 2e-3, h_band
    # regression pins of the present state (not acceptance): PCHIP of ln|H| and phase at 6 points per
    # decade leaves these bands; to be lowered when a Kramers-Kronig-consistent interpolation replaces it
    assert band == pytest.approx(5.1e-5, rel=0.3)
    assert h_band == pytest.approx(8.6e-4, rel=0.3)


# --------------------------------------------------------------------------------------
# (b2) series R-L with the double exponential: the step in di/dt at t = 0 rings
# --------------------------------------------------------------------------------------
def test_rl_series_with_the_double_exponential_rings_at_the_onset():
    """The exact response jumps by L I0 (beta - alpha) at t = 0 (5.986e5 V here, the crest of v). The
    band-limited reconstruction reproduces it with Gibbs ringing of about 0.25 / n of the crest at
    sample n: 50.8 % at sample 0 (the band-limited step takes half the jump there), 19.5 % at 1,
    2.5 % at 10, 1.66 % at 15, 0.83 % at 30, 0.42 % at 60, 0.25 % at 100 and 0.025 % at 1000
    (measured). The onset kink is also the wrap point of the periodic grid, so the same ringing
    sits at the end of the window (19.1 % at the last sample). The 1 % crossing sits at sample 25
    on both sides (1.04 % at sample 24 and 0.9995 % at 25 from the onset, 1.04 % at the 24th and
    0.998 % at the 25th sample before the end), which is the 1 % point of the 0.25 / n law itself,
    so the asserted window starts 30 samples from either end (0.83 % there, a 17 % margin) and the
    crossing is pinned within 5 % of 1 % at sample 25; also asserted: the 1 / n decay (the envelope
    over [n, 2n) halves as n doubles, within 10 %) and the 0.25 / n law within 20 % at samples 10,
    100 and 1000. This is the documented reason to prefer a smooth (Heidler) waveform,
    docs/transients.md."""
    g = tr.TimeGrid.build(1.0e-8, 1.0e-3)
    i = double_exp(g.time_s, I0, ALPHA, BETA)
    spec = tr.spectrum(i, g.dt_s)
    v_exact = R_OHM * i + L_H * double_exp_derivative(g.time_s, I0, ALPHA, BETA)
    assert v_exact[0] == pytest.approx(L_H * I0 * (BETA - ALPHA), rel=1e-12)
    crest = float(np.max(np.abs(v_exact)))
    assert crest == pytest.approx(v_exact[0], rel=1e-12)
    v = tr.transient_response(_rl_on_grid(g), spec, g)
    dev = np.abs(v - v_exact) / crest
    n_window = 30
    assert np.max(dev[n_window:-n_window]) < 1e-2, np.max(dev[n_window:-n_window])
    assert dev[24] > 1e-2 and dev[-24] > 1e-2
    assert dev[25] == pytest.approx(1e-2, rel=0.05) and dev[-25] == pytest.approx(1e-2, rel=0.05)
    assert 0.4 < dev[0] < 0.6 and dev[1] > 0.15 and dev[-1] > 0.15
    # 1 / n decay of the envelope: the maximum deviation over [n, 2n) halves as n doubles
    e15, e30, e60, e120 = (float(np.max(dev[k : 2 * k])) for k in (15, 30, 60, 120))
    for a, b in ((e15, e30), (e30, e60), (e60, e120)):
        assert 0.9 < (a / b) / 2.0 < 1.1
    for n in (10, 100, 1000):
        assert dev[n] == pytest.approx(0.25 / n, rel=0.2)


# --------------------------------------------------------------------------------------
# (c) the checks refuse with messages that name the quantity and the fix
# --------------------------------------------------------------------------------------
def test_check_window_too_short_names_the_time_the_current_falls_below_the_cutoff():
    w = wf.DoubleExponential(I0, ALPHA, BETA)
    with pytest.raises(ValueError, match="window_s too short") as info:
        tr.solve_transient([_rod()], _earth(), [50.0, 1e3, 1e5, 1e6, 1e7], w, 1.0e-8, 1.0e-4, injection_point=ORIGIN, max_segment_m=0.5)
    msg = str(info.value)
    assert "tail_cutoff" in msg and "falls below" in msg
    m = re.search(r"at t = ([0-9.eE+-]+) s", msg)
    assert m, msg
    crest = I0 * (np.exp(-ALPHA * double_exp_crest_time(ALPHA, BETA)) - np.exp(-BETA * double_exp_crest_time(ALPHA, BETA)))
    t_expected = np.log(I0 / (1e-3 * crest)) / ALPHA
    assert float(m.group(1)) == pytest.approx(t_expected, rel=1e-2)


def test_check_time_step_too_coarse_names_the_nyquist_ratio():
    w = wf.DoubleExponential(I0, ALPHA, BETA)
    g = tr.TimeGrid.build(5.0e-7, 1.0e-3)
    spec = tr.spectrum(w(g.time_s), g.dt_s)
    ratio = abs(spec[-1]) / np.max(np.abs(spec))
    assert ratio > 1e-3
    with pytest.raises(ValueError, match="time_step_s too coarse") as info:
        tr.solve_transient([_rod()], _earth(), [50.0, 1e3, 1e5, 1e6, 1e7], w, 5.0e-7, 1.0e-3, injection_point=ORIGIN, max_segment_m=0.5)
    msg = str(info.value)
    assert "Nyquist" in msg and f"{g.f_nyquist_hz:.4g}" in msg and f"{ratio:.3g}" in msg and "halve the time step" in msg


def test_check_sweep_must_start_at_or_below_df_and_reach_f_need():
    w = wf.Heidler(I0, TAU1, TAU2, N_H)
    g = tr.TimeGrid.build(1.0e-8, 4.0e-4)
    with pytest.raises(ValueError, match="at or below") as info:
        tr.solve_transient([_rod()], _earth(), [5.0e3, 1e4, 1e5, 1e6, 1e7], w, 1.0e-8, 4.0e-4, injection_point=ORIGIN, max_segment_m=0.5)
    assert f"{g.df_hz:.4g}" in str(info.value) and "df" in str(info.value)
    # f_need, computed here from the spectrum: the highest FFT frequency still above the cutoff
    spec = tr.spectrum(w(g.time_s), g.dt_s)
    above = np.nonzero(np.abs(spec) > 1e-3 * np.max(np.abs(spec)))[0]
    f_need = float(g.frequency_hz[above[-1]])
    assert 1e5 < f_need < 1e7
    assert np.all(np.abs(spec[above[-1] + 1 :]) <= 1e-3 * np.max(np.abs(spec)))
    with pytest.raises(ValueError, match="f_need") as info:
        tr.solve_transient([_rod()], _earth(), [50.0, 1e3, 1e4, 1e5], w, 1.0e-8, 4.0e-4, injection_point=ORIGIN, max_segment_m=0.5)
    assert f"{f_need:.4g}" in str(info.value) and "add sweep frequencies" in str(info.value)
    assert tr.f_need_hz(spec, g, 1e-3) == pytest.approx(f_need)


def test_check_phase_continuity_refuses_a_step_above_90_degrees():
    f = np.array([1e3, 1e4, 1e5, 1e6])
    smooth = 10.0 * np.exp(1j * np.radians([0.0, 20.0, 50.0, 85.0]))
    assert tr.check_phase_continuity(f, smooth) == pytest.approx(35.0)
    jumpy = 10.0 * np.exp(1j * np.radians([0.0, 20.0, 125.0, 130.0]))
    with pytest.raises(ValueError, match="add sweep frequencies between") as info:
        tr.check_phase_continuity(f, jumpy)
    msg = str(info.value)
    assert "1e+04" in msg and "1e+05" in msg and "105" in msg
    # the phase is unwrapped: a wrap of the principal value is not a step
    wrapped = 10.0 * np.exp(1j * np.radians([150.0, 170.0, -170.0, -150.0]))
    assert tr.check_phase_continuity(f, wrapped) == pytest.approx(20.0)


# --------------------------------------------------------------------------------------
# (d) interpolation band on the rod between the sweep points
# --------------------------------------------------------------------------------------
def test_interpolation_band_on_the_rod_at_the_sweep_midpoints(examples_dir):
    """From the 17-point sweep of the harmonic example, Z interpolated at the geometric midpoints
    of neighbouring sweep frequencies against solve_fullwave at those midpoints: 0.77 % in |Z| and
    0.79 degree in phase measured, the largest in the inductive rise between 300 kHz and 10 MHz
    (below 1e-4 and 0.02 degree up to 14 kHz); asserted below 2 % and 2 degrees. The lightning
    example adds six points in that rise, which brings the band to 0.31 % and 0.30 degree."""
    f_sweep = np.array(_example_sweep(examples_dir))
    earth = _earth()
    sw = fws.sweep_fullwave([_rod()], earth, f_sweep, injection_point=ORIGIN, max_segment_m=0.5)
    r_lf = mom.solve_grounding([_rod()], SoilModel.uniform(RHO), max_segment_m=0.5).resistance_ohm
    f_mid = np.sqrt(f_sweep[:-1] * f_sweep[1:])
    z_mid = np.array([fws.solve_fullwave([_rod()], earth, f, injection_point=ORIGIN, max_segment_m=0.5).impedance_ohm for f in f_mid])
    z_i = tr.interpolate_transfer(f_sweep, sw.impedance_ohm, r_lf, f_mid)
    mag = np.abs(np.abs(z_i) / np.abs(z_mid) - 1.0)
    ang = np.abs(np.degrees(np.angle(z_i * np.conj(z_mid))))
    assert np.max(mag) < 2e-2, mag
    assert np.max(ang) < 2.0, ang
    # the sweep points themselves are reproduced exactly, and the DC bin takes the DC value
    z_at = tr.interpolate_transfer(f_sweep, sw.impedance_ohm, r_lf, np.concatenate([[0.0], f_sweep]))
    assert z_at[0] == r_lf
    assert np.allclose(z_at[1:], sw.impedance_ohm, rtol=1e-12, atol=0.0)
    # above the highest sweep frequency the transfer is held
    held = tr.interpolate_transfer(f_sweep, sw.impedance_ohm, r_lf, np.array([2e7, 5e7]))
    assert np.all(held == sw.impedance_ohm[-1])
    # below the lowest sweep frequency nothing is interpolated: refused
    with pytest.raises(ValueError, match="below the lowest sweep frequency"):
        tr.interpolate_transfer(f_sweep, sw.impedance_ohm, r_lf, np.array([10.0]))
    # an array of transfer functions (M, n) interpolates column by column
    h2 = np.stack([sw.impedance_ohm, 2.0 * sw.impedance_ohm], axis=1)
    out = tr.interpolate_transfer(f_sweep, h2, np.array([r_lf, 2.0 * r_lf]), np.concatenate([[0.0], f_mid]))
    assert out.shape == (f_mid.size + 1, 2)
    assert np.allclose(out[1:, 0], z_i, rtol=1e-12, atol=0.0) and np.allclose(out[:, 1], 2.0 * out[:, 0], rtol=1e-12, atol=0.0)


# --------------------------------------------------------------------------------------
# (f) linearity
# --------------------------------------------------------------------------------------
def test_linearity_doubling_i0_doubles_the_response():
    g = tr.TimeGrid.build(1.0e-8, 1.0e-3)
    h = _rl_on_grid(g)
    v1 = tr.transient_response(h, tr.spectrum(wf.Heidler(I0, TAU1, TAU2, N_H)(g.time_s), g.dt_s), g)
    v2 = tr.transient_response(h, tr.spectrum(wf.Heidler(2.0 * I0, TAU1, TAU2, N_H)(g.time_s), g.dt_s), g)
    assert np.max(np.abs(v2 - 2.0 * v1)) < 1e-12 * np.max(np.abs(v2))


# --------------------------------------------------------------------------------------
# (g) causality and wrap-around through the rod's interpolated impedance
# --------------------------------------------------------------------------------------
def _gauge_offset(f, rho: float, eps_r: float) -> np.ndarray:
    """Uniform first-order term of the Lorenz-gauge potential coefficient (the closed form of
    tests/unit/test_fullwave.py): -j k (1 + Gamma) / (4 pi (sigma + j omega eps))."""
    from emitool.engine.units import EPS0, MU0

    f = np.asarray(f, dtype=float)
    omega = 2.0 * np.pi * f
    sigma = 1.0 / rho
    k = np.sqrt(omega**2 * MU0 * eps_r * EPS0 - 1j * omega * MU0 * sigma + 0j)
    k = np.where(k.imag <= 0.0, k, -k)
    eps_c = eps_r * EPS0 - 1j * sigma / np.where(omega > 0.0, omega, 1.0)
    gamma = (eps_c - EPS0) / (eps_c + EPS0)
    c = -1j * k * (1.0 + gamma) / (4.0 * np.pi * (sigma + 1j * omega * eps_r * EPS0))
    return np.where(f > 0.0, c, 0.0)


def test_causality_and_wrap_around_with_a_delayed_heidler_current(examples_dir):
    """Heidler current delayed by 20 us through the interpolated Z of the rod (17-point sweep,
    0.655 ms grid): before the onset |v| is 2.9e-3 of the crest within 10 dt, 8.8e-4 at 2 us and
    8.6e-4 at 10 us (measured; 1e-6 at 10 dt is not reachable). Two causes, both shown here:
    (1) the interpolated transfer function is causal only at the sweep points (PCHIP of magnitude
    and phase does not keep the Kramers-Kronig relation), and the leak falls with the sweep density
    (3.0e-4 at 16 points per decade); (2) the uniform Lorenz-gauge term -K (j omega)^(1/2) of the
    harmonic impedance has a t^(-3/2) impulse response, so the GPR keeps an algebraic tail after the
    current has gone (44 V at the end of the grid, 2.9e-4 of the crest) whose periodic images set
    the floor before the onset; with that term taken off (closed form written here) the floor is
    2.2e-5 at 16 points per decade (relative to the Lorenz-gauge crest; 1.9e-5 relative to its own).
    The end of the grid is below the tail cutoff times the crest and the current's tail ratio is
    3e-6. The measured leaks are also pinned as the present state (labelled below), to be lowered
    when a causal interpolation replaces the PCHIP one. docs/transients.md states the numbers."""
    w = wf.Heidler(I0, TAU1, TAU2, N_H, delay_s=2.0e-5)
    sol = tr.solve_transient([_rod()], _earth(), _example_sweep(examples_dir), w, 1.0e-8, 4.0e-4, injection_point=ORIGIN, max_segment_m=0.5)
    t, dt = sol.grid.time_s, sol.grid.dt_s
    crest = float(np.max(np.abs(sol.gpr_v)))
    assert sol.current_a[t < 2.0e-5].max() == 0.0 and sol.current_a[np.argmin(np.abs(t - 2.1e-5))] > 0.0
    leak_10dt = float(np.max(np.abs(sol.gpr_v[t < 2.0e-5 - 10.0 * dt])) / crest)
    leak_2us = float(np.max(np.abs(sol.gpr_v[t < 2.0e-5 - 2.0e-6])) / crest)
    assert leak_10dt < 5e-3, leak_10dt
    assert leak_2us < 1.5e-3, leak_2us
    # regression pins of the present state (not acceptance): the acausal leak of the PCHIP interpolation
    # with the 17-point sweep; to be lowered when a Kramers-Kronig-consistent interpolation replaces it
    assert leak_10dt == pytest.approx(2.9e-3, rel=0.3)
    assert leak_2us == pytest.approx(8.8e-4, rel=0.3)
    assert abs(sol.gpr_v[-1]) < sol.tail_cutoff * crest
    assert abs(sol.current_a[-1]) < sol.tail_cutoff * np.max(sol.current_a)
    assert sol.checks["tail_ratio"] < 1e-5
    # the crest of the GPR comes after the onset, near the current crest (the GPR leads: inductive)
    assert t[np.argmax(np.abs(sol.gpr_v))] > 2.0e-5
    assert sol.summary()["gpr"]["crest_time_s"] > 2.0e-5 and sol.lag_s < 0.0
    # (1) a sweep of 16 points per decade shrinks the interpolation leak to the gauge-tail floor
    dense = np.geomspace(50.0, 1.0e7, 86)
    sol_d = tr.solve_transient([_rod()], _earth(), dense, w, 1.0e-8, 4.0e-4, injection_point=ORIGIN, max_segment_m=0.5)
    floor = float(np.max(np.abs(sol_d.gpr_v[t < 2.0e-5 - 10.0 * dt])) / crest)
    assert floor < 6e-4, floor
    assert floor == pytest.approx(3.0e-4, rel=0.3)  # regression pin of the present state, as above
    assert floor < leak_10dt / 5.0
    assert sol_d.impulse_impedance_ohm == pytest.approx(sol.impulse_impedance_ohm, rel=1e-3)
    # (2) with the gauge term taken off the interpolated Z the floor falls by an order of magnitude
    c = _gauge_offset(sol_d.grid.frequency_hz, RHO, EPS_R)
    assert np.allclose(c[1:], [_earth().gauge_offset_ohm(f) for f in sol_d.grid.frequency_hz[1:]], rtol=1e-10, atol=0.0)
    v_static = tr.transient_response(sol_d.impedance_grid_ohm - c, sol_d.current_spectrum_a_s, sol_d.grid)
    floor_static = float(np.max(np.abs(v_static[t < 2.0e-5 - 10.0 * dt])) / crest)
    assert floor_static < 5e-5 and floor_static < floor / 8.0, (floor_static, floor)
    assert abs(v_static[-1]) < 1e-5 * crest
    # the gauge term's own response is the algebraic tail: positive at the end of the grid, of the
    # order of K Q t^(-3/2) / (2 sqrt(pi)) with K = sqrt(mu0 rho) / (2 pi) (its periodic images double it)
    from emitool.engine.units import MU0

    v_c = tr.transient_response(c, sol_d.current_spectrum_a_s, sol_d.grid)
    q = float(sol_d.current_spectrum_a_s[0].real)
    tail = np.sqrt(MU0 * RHO) / (2.0 * np.pi) * q / (2.0 * np.sqrt(np.pi)) * (sol_d.grid.length_s - 2.0e-5) ** -1.5
    assert 1.5 * tail < v_c[-1] < 4.0 * tail and v_c[-1] > 0.0
    assert v_c[-1] == pytest.approx(sol_d.gpr_v[-1] - v_static[-1], rel=1e-9)
    # the crest itself depends on the convention: the gauge term's half-derivative response lowers
    # it (the reported Lorenz-gauge value against Z with the uniform term taken off over the whole
    # band, a convention sensitivity and not the static reference of docs/fullwave.md, which is
    # defined only below |k| D = 0.3), recorded in the docs
    assert 0.80 < np.max(np.abs(sol_d.gpr_v)) / np.max(np.abs(v_static)) < 0.92


# --------------------------------------------------------------------------------------
# (h) waveform closed forms and timing marks
# --------------------------------------------------------------------------------------
def test_waveform_closed_forms_and_timing_marks():
    g = tr.TimeGrid.build(1.0e-8, 1.0e-3)
    d = wf.DoubleExponential(I0, ALPHA, BETA)
    i_d = d(g.time_s)
    assert np.allclose(i_d, double_exp(g.time_s, I0, ALPHA, BETA), rtol=1e-14, atol=0.0)
    assert np.allclose(d.derivative(g.time_s), double_exp_derivative(g.time_s, I0, ALPHA, BETA), rtol=1e-12, atol=1e-12 * I0 * BETA)
    assert np.allclose(d.spectrum(g.frequency_hz), double_exp_spectrum(g.frequency_hz, I0, ALPHA, BETA), rtol=1e-12, atol=0.0)
    marks = tr.timing_marks(g.time_s, i_d)
    t_c = double_exp_crest_time(ALPHA, BETA)
    assert abs(marks["crest_time_s"] - t_c) <= g.dt_s
    assert marks["crest_a"] == pytest.approx(I0 * (np.exp(-ALPHA * t_c) - np.exp(-BETA * t_c)), rel=1e-6)
    assert marks["t10_s"] < marks["t90_s"] < marks["crest_time_s"] < marks["half_value_time_s"]
    half = brentq(lambda t: double_exp(t, I0, ALPHA, BETA) - 0.5 * marks["crest_a"], t_c, 1.0e-3)
    assert abs(marks["half_value_time_s"] - half) <= g.dt_s
    assert marks["front_10_90_s"] == pytest.approx(marks["t90_s"] - marks["t10_s"])
    # Heidler: the crest is within 2 % of i0 (0.15 % below for these parameters), eta as written
    h = wf.Heidler(I0, TAU1, TAU2, N_H)
    i_h = h(g.time_s)
    assert h.eta == pytest.approx(heidler_eta(TAU1, TAU2, N_H), rel=1e-14)
    assert np.allclose(i_h, heidler(g.time_s, I0, TAU1, TAU2, N_H), rtol=1e-13, atol=0.0)
    assert np.allclose(h.derivative(g.time_s), heidler_derivative(g.time_s, I0, TAU1, TAU2, N_H), rtol=1e-11, atol=1e-11 * I0 / TAU1)
    crest = float(np.max(i_h))
    assert abs(crest / I0 - 1.0) < 2e-2
    assert 0.99 < crest / I0 < 1.0
    mh = tr.timing_marks(g.time_s, i_h)
    assert mh["t10_s"] < mh["t90_s"] < mh["crest_time_s"] < mh["half_value_time_s"]
    assert 1.0e-6 < mh["crest_time_s"] < 3.0e-6 and 3.0e-5 < mh["half_value_time_s"] < 6.0e-5
    # delay shifts every mark by the delay and leaves the shape alone
    hd = wf.Heidler(I0, TAU1, TAU2, N_H, delay_s=2.0e-5)
    md = tr.timing_marks(g.time_s, hd(g.time_s))
    for k in ("t10_s", "t90_s", "crest_time_s", "half_value_time_s"):
        assert md[k] == pytest.approx(mh[k] + 2.0e-5, abs=1.5 * g.dt_s)
    assert np.all(hd(g.time_s)[g.time_s < 2.0e-5] == 0.0)
    # summaries and the spec builder
    assert d.summary()["kind"] == "double_exponential" and h.summary()["kind"] == "heidler"
    assert wf.waveform_from_spec({"kind": "heidler", "i0_a": I0, "tau1_s": TAU1, "tau2_s": TAU2, "n": N_H}).summary() == h.summary()
    assert wf.waveform_from_spec({"kind": "double_exponential", "i0_a": I0, "alpha_per_s": ALPHA, "beta_per_s": BETA, "delay_s": 0.0}).summary() == d.summary()
    s = wf.waveform_from_spec({"kind": "sampled", "time_s": [0.0, 1.0e-6, 2.0e-6], "current_a": [0.0, 1.0, 0.5], "file": "x.csv"})
    assert s(np.array([-1.0, 0.5e-6, 1.5e-6, 3.0e-6])).tolist() == [0.0, 0.5, 0.75, 0.5]
    assert s.summary()["kind"] == "sampled" and s.summary()["n_samples"] == 3
    with pytest.raises(ValueError, match="kind"):
        wf.waveform_from_spec({"kind": "cigre"})
    with pytest.raises(ValueError, match="beta"):
        wf.DoubleExponential(I0, BETA, ALPHA)
    with pytest.raises(ValueError, match="n"):
        wf.Heidler(I0, TAU1, TAU2, 1)


# --------------------------------------------------------------------------------------
# (i) probes and identities
# --------------------------------------------------------------------------------------
def test_probes_touch_and_step_identities_and_the_dc_transfer(examples_dir):
    probes = [tr.Probe("touch_1m", np.array([1.0, 0.0, 0.0]), np.array([2.0, 0.0, 0.0])), tr.Probe("touch_3m", np.array([3.0, 0.0, 0.0]), None)]
    w = wf.Heidler(I0, TAU1, TAU2, N_H)
    sol = tr.solve_transient([_rod()], _earth(), _example_sweep(examples_dir), w, 1.0e-8, 4.0e-4, injection_point=ORIGIN, probes=probes, max_segment_m=0.5)
    assert sol.probe_potential_v.shape == (sol.grid.n_fft, 2) and sol.touch_v.shape == sol.step_v.shape == sol.probe_potential_v.shape
    scale = float(np.max(np.abs(sol.gpr_v)))
    assert np.max(np.abs(sol.touch_v - (sol.gpr_v[:, None] - sol.probe_potential_v))) < 1e-12 * scale
    assert np.max(np.abs(sol.step_v[:, 0] - (sol.probe_potential_v[:, 0] - sol.step_partner_potential_v[:, 0]))) < 1e-12 * scale
    assert np.all(np.isnan(sol.step_v[:, 1]))
    # the DC transfer of a probe is the quasi-static surface potential per ampere
    qs = mom.solve_grounding([_rod()], SoilModel.uniform(RHO), injection_a=1.0, max_segment_m=0.5)
    pts = np.array([[1.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    assert np.allclose(sol.probe_transfer_dc_v_per_a, qs.surface_potential(pts), rtol=1e-12, atol=0.0)
    assert sol.r_lf_ohm == pytest.approx(qs.resistance_ohm, rel=1e-12)
    assert sol.probe_transfer_v_per_a.shape == (17, 2)
    # independent check of the probe chain on the tail: where the current varies slowly (20 to
    # 200 us, i from 70 % to 1.9 % of its crest) touch and step follow the quasi-static transfers
    # (R_LF - phi_dc) i(t) and (phi_dc,p - phi_dc,q) i(t) within 1 % (measured 0.990 to 0.993 at
    # 1 m, 0.990 to 0.994 at 3 m, 0.993 to 0.995 for the step over 1 to 2 m; asserted 2 %), while
    # the GPR does not follow R_LF i(t) there (0.98 to 1.08: the Lorenz-gauge term and its DC-bin
    # consequence). The agreement tests the cancellation of the uniform term and the full-wave
    # probe transfer chain (interpolation, DC bin, subtraction), not the subtraction alone.
    t = sol.grid.time_s
    win = (t >= 2.0e-5) & (t <= 2.0e-4)
    i_w = sol.current_a[win]
    phi_dc = qs.surface_potential(np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]))
    for j, phi in enumerate((phi_dc[0], phi_dc[2])):
        ratio = sol.touch_v[win, j] / ((qs.resistance_ohm - phi) * i_w)
        assert np.all(np.abs(ratio - 1.0) < 2e-2), (j, float(ratio.min()), float(ratio.max()))
    step_ratio = sol.step_v[win, 0] / ((phi_dc[0] - phi_dc[1]) * i_w)
    assert np.all(np.abs(step_ratio - 1.0) < 2e-2), (float(step_ratio.min()), float(step_ratio.max()))
    assert np.max(np.abs(sol.gpr_v[win] / (qs.resistance_ohm * i_w) - 1.0)) > 5e-2
    # 1 m from the rod the touch crest is below the GPR crest, and the potential falls with distance
    s = sol.summary()
    assert s["probes"][0]["name"] == "touch_1m" and s["probes"][0]["touch_crest_v"] < s["gpr"]["crest_v"]
    assert s["probes"][0]["potential_crest_v"] > s["probes"][1]["potential_crest_v"] > 0.0
    assert s["probes"][0]["step_crest_v"] > 0.0 and s["probes"][1]["step_crest_v"] is None
    assert s["touch_crest_max_v"] == max(p["touch_crest_v"] for p in s["probes"])
    # per-node crests: the feed node carries the GPR crest, every node a positive crest
    assert sol.node_crest_v.shape == (sol.sweep.segmentation.n_nodes,)
    assert sol.node_crest_v[sol.sweep.solutions[0].injection_node] == pytest.approx(scale, rel=1e-12)
    assert np.all(sol.node_crest_v > 0.0) and sol.node_potential_v is None
    # impulse quantities on an inductive rod with a microsecond front
    assert sol.impulse_impedance_ohm == pytest.approx(scale / np.max(np.abs(sol.current_a)), rel=1e-12)
    assert sol.impulse_coefficient == pytest.approx(sol.impulse_impedance_ohm / sol.r_lf_ohm, rel=1e-12)
    assert sol.r_lf_ohm < sol.impulse_impedance_ohm < np.max(np.abs(sol.sweep.impedance_ohm))
    z_t = sol.transient_impedance_ohm
    live = np.abs(sol.current_a) > 0.01 * np.max(np.abs(sol.current_a))
    assert np.all(np.isnan(z_t[~live])) and np.all(np.isfinite(z_t[live]))
    assert np.allclose(z_t[live], sol.gpr_v[live] / sol.current_a[live], rtol=1e-12, atol=0.0)
    # the checks' ratios are in the summary
    for key in ("tail_ratio", "nyquist_ratio", "sweep_min_over_df", "f_need_over_sweep_max", "phase_step_max_deg", "dc_mismatch"):
        assert key in s["checks"] and np.isfinite(s["checks"][key])
    assert s["checks"]["tail_ratio"] <= 1e-3 and s["checks"]["nyquist_ratio"] <= 1e-3 and s["checks"]["sweep_min_over_df"] <= 1.0 and s["checks"]["f_need_over_sweep_max"] <= 1.0
    assert s["checks"]["dc_mismatch"] < 1e-2


# --------------------------------------------------------------------------------------
# (j) end to end through the CLI on the shipped example
# --------------------------------------------------------------------------------------
def test_cli_end_to_end_on_the_lightning_demo(examples_dir, tmp_path):
    pytest.importorskip("matplotlib")
    from typer.testing import CliRunner

    from emitool.cli.main import app
    from emitool.results import store

    runner = CliRunner()
    case = examples_dir / "rod_lightning_demo.toml"
    r = runner.invoke(app, ["validate", str(case)])
    assert r.exit_code == 0, r.output
    r = runner.invoke(app, ["run", str(case), "--out", str(tmp_path), "--json"])
    assert r.exit_code == 0, r.output
    s = json.loads(r.output)
    assert s["kind"] == "transient"
    r_dwight = greens.rod_resistance_dwight(RHO, 10.0, 0.0079)
    assert abs(s["r_lf_ohm"] / r_dwight - 1.0) < 1e-2
    z_max = max(row["impedance_ohm"]["magnitude"] for row in s["harmonic"]["sweep"])
    assert s["r_lf_ohm"] <= s["impulse_impedance_ohm"] <= z_max
    assert s["impulse_coefficient"] > 1.0
    assert s["impulse_coefficient"] == pytest.approx(s["impulse_impedance_ohm"] / s["r_lf_ohm"], rel=1e-12)
    assert s["gpr"]["crest_v"] == pytest.approx(s["impulse_impedance_ohm"] * s["current"]["crest_a"], rel=1e-12)
    assert s["waveform"]["kind"] == "heidler" and s["current"]["crest_a"] == pytest.approx(1.0e4, rel=2e-2)
    for key in ("tail_ratio", "nyquist_ratio", "sweep_min_over_df", "f_need_over_sweep_max", "f_need_product_over_sweep_max", "phase_step_max_deg", "phase_step_max_deg_probes", "phase_step_max_deg_nodes", "propagation_turn_max_deg_probes", "propagation_turn_max_deg_nodes", "dc_mismatch"):
        assert key in s["checks"]
    assert s["checks"]["tail_ratio"] <= s["checks"]["tail_cutoff"] and s["checks"]["nyquist_ratio"] <= s["checks"]["spectrum_cutoff"]
    # the GPR spectrum |Z I| falls below the cutoff above f_need (|Z| rises with frequency) and well below f_M
    assert s["checks"]["f_need_hz"] < s["checks"]["f_need_product_hz"] and s["checks"]["f_need_product_over_sweep_max"] < 0.5
    # the propagation turn Re k R per interval: 4 m partner and 10 m rod bottom against the measured phase steps
    assert 30.0 < s["checks"]["propagation_turn_max_deg_probes"] < s["checks"]["phase_step_max_deg_probes"] < 90.0
    assert 90.0 < s["checks"]["propagation_turn_max_deg_nodes"] < s["checks"]["phase_step_max_deg_nodes"] < 180.0
    # the node phase step above 90 degrees is reported as a warning, not a refusal
    assert any("node potentials" in w for w in s["warnings"]) and not any("f_need" in w for w in s["warnings"])
    names = [p["name"] for p in s["probes"]]
    data = tomllib.loads(case.read_text(encoding="utf-8"))
    assert names == [p["name"] for p in data["transient"]["probes"]] and len(names) == 2
    assert all(p["touch_crest_v"] > 0.0 and p["step_crest_v"] > 0.0 for p in s["probes"])
    assert s["harmonic"]["n_frequencies"] == len(data["frequency"]["sweep_hz"])
    run_dir = tmp_path / s["run_id"]
    ds = store.load_dataset(run_dir / "result.nc")
    try:
        assert ds.sizes["time"] == s["grid"]["n_fft"] and ds.sizes["fft_frequency"] == s["grid"]["n_fft"] // 2 + 1
        assert "frequency" in ds.sizes and "node" in ds.sizes and ds.sizes["probe"] == 2
        for name, dims in (("transient_current_a", ("time",)), ("transient_gpr_v", ("time",)), ("transient_impedance_ohm", ("time",)), ("node_crest_v", ("node",)), ("probe_potential_v", ("time", "probe")), ("probe_touch_v", ("time", "probe")), ("probe_step_v", ("time", "probe")), ("current_spectrum_a_s", ("fft_frequency",)), ("impedance_interpolated_magnitude_ohm", ("fft_frequency",)), ("impedance_interpolated_angle_deg", ("fft_frequency",)), ("impedance_magnitude_ohm", ("frequency",))):
            assert ds[name].dims == dims, name
        assert "transient_node_potential_v" not in ds  # store_node_potentials is false in the example
        assert float(np.max(ds["transient_gpr_v"].values)) == pytest.approx(s["gpr"]["crest_v"], rel=1e-9)
        assert float(np.max(ds["transient_current_a"].values)) == pytest.approx(s["current"]["crest_a"], rel=1e-9)
        assert ds.attrs["impulse_impedance_ohm"] == pytest.approx(s["impulse_impedance_ohm"])
        assert list(ds["probe_x_m"].values) == [p["point_m"][0] for p in data["transient"]["probes"]]
    finally:
        ds.close()
    r = runner.invoke(app, ["report", str(run_dir)])
    assert r.exit_code == 0, r.output
    html = (run_dir / "report.html").read_text(encoding="utf-8")
    assert "impulse impedance" in html and "transient" in html and html.count("data:image/png;base64,") >= 4
    assert f"{s['impulse_impedance_ohm']:.4g}" in html
    # the probe table states the convention of the probe potentials and lists touch and step first
    assert "Lorenz-gauge" in html and html.index("touch crest [V]") < html.index("potential crest [V] (Lorenz gauge)")
    # text output and the sweep command's metrics: Z_imp is independent of i0, the GPR crest doubles
    r = runner.invoke(app, ["run", str(case), "--out", str(tmp_path)])
    assert r.exit_code == 0 and "impulse" in r.output and "R_LF" in r.output, r.output
    r = runner.invoke(app, ["sweep", str(case), "transient.source.i0_a", "5000,10000", "--json"])
    assert r.exit_code == 0, r.output
    rows = json.loads(r.output)["rows"]
    assert len(rows) == 2 and all(k in rows[0] for k in ("impulse_impedance_ohm", "impulse_coefficient", "gpr_crest_v", "r_lf_ohm", "touch_crest_max_v"))
    assert rows[0]["impulse_impedance_ohm"] == pytest.approx(rows[1]["impulse_impedance_ohm"], rel=1e-9)
    assert rows[1]["gpr_crest_v"] == pytest.approx(2.0 * rows[0]["gpr_crest_v"], rel=1e-9)


# --------------------------------------------------------------------------------------
# (k) schema and loader refusals
# --------------------------------------------------------------------------------------
def _lightning(examples_dir) -> dict:
    return tomllib.loads((examples_dir / "rod_lightning_demo.toml").read_text(encoding="utf-8"))


def _errors(data: dict) -> str:
    from emitool.io import schema

    errs = schema.validation_errors(data)
    assert errs, "expected a validation error"
    return " | ".join(f"{e['loc']}: {e['msg']}" for e in errs)


def test_schema_refusals_of_the_transient_section(examples_dir):
    from emitool.io import schema

    base = _lightning(examples_dir)
    assert not schema.validation_errors(base)
    cf = schema.validate_case_dict(base)
    assert cf.analysis.mode == "transient" and cf.transient.source.kind == "heidler" and len(cf.transient.probes) == 2
    assert cf.transient.tail_cutoff == 1e-3 and cf.transient.spectrum_cutoff == 1e-3 and cf.transient.store_node_potentials is False

    def mutated(fn):
        d = json.loads(json.dumps(base))
        fn(d)
        return d

    # [transient] in another mode, mode transient without [transient]
    other = tomllib.loads((examples_dir / "rod_harmonic_impedance.toml").read_text(encoding="utf-8"))
    other["transient"] = base["transient"]
    assert "applies to analysis.mode = 'transient'" in _errors(other)
    assert "requires a [transient] block" in _errors(mutated(lambda d: d.pop("transient")))
    # no [[observation]] (a surface grid or a profile along a conductor: nothing in the transient solve
    # reads one) and no criteria in the transient mode
    assert "use [[transient.probes]]" in _errors(mutated(lambda d: d.__setitem__("observation", [{"name": "s", "along": "surface_grid", "spacing_m": 1.0, "x_min_m": -1.0, "x_max_m": 1.0, "y_min_m": -1.0, "y_max_m": 1.0}])))
    msg = _errors(mutated(lambda d: d.__setitem__("observation", [{"name": "prof", "along": "rod", "spacing_m": 1.0}])))
    assert "use [[transient.probes]]" in msg and "'prof'" in msg
    assert "power-frequency" in _errors(mutated(lambda d: d.__setitem__("criteria", {"fault_clearing_s": 0.5})))
    # probes at grade with unique names
    assert "at grade" in _errors(mutated(lambda d: d["transient"]["probes"][0].__setitem__("point_m", [1.0, 0.0, -0.5])))
    assert "at grade" in _errors(mutated(lambda d: d["transient"]["probes"][0].__setitem__("step_to_m", [2.0, 0.0, 0.1])))
    assert "unique" in _errors(mutated(lambda d: d["transient"]["probes"][1].__setitem__("name", d["transient"]["probes"][0]["name"])))
    assert "[x, y, z]" in _errors(mutated(lambda d: d["transient"]["probes"][0].__setitem__("point_m", [1.0, 0.0])))
    # the injection is per ampere
    assert "magnitude_a" in _errors(mutated(lambda d: d["energization"]["injections"][0].__setitem__("magnitude_a", 2.0)))
    assert "angle_deg" in _errors(mutated(lambda d: d["energization"]["injections"][0].__setitem__("angle_deg", 30.0)))
    # the grid controls are required engineering inputs
    assert "time_step_s" in _errors(mutated(lambda d: d["transient"].pop("time_step_s")))
    assert "window_s" in _errors(mutated(lambda d: d["transient"].pop("window_s")))
    assert "window_s" in _errors(mutated(lambda d: d["transient"].__setitem__("window_s", d["transient"]["time_step_s"])))
    assert "tail_cutoff" in _errors(mutated(lambda d: d["transient"].__setitem__("tail_cutoff", 1.5)))
    # waveform parameters by kind
    assert "beta_per_s" in _errors(mutated(lambda d: d["transient"].__setitem__("source", {"kind": "double_exponential", "i0_a": 1e4, "alpha_per_s": 6e6, "beta_per_s": 1.4e4})))
    assert "alpha_per_s" in _errors(mutated(lambda d: d["transient"].__setitem__("source", {"kind": "double_exponential", "i0_a": 1e4, "beta_per_s": 6e6})))
    assert "n >= 2" in _errors(mutated(lambda d: d["transient"]["source"].__setitem__("n", 1)))
    assert "tau1_s" in _errors(mutated(lambda d: d["transient"]["source"].pop("tau1_s")))
    assert "alpha_per_s" in _errors(mutated(lambda d: d["transient"]["source"].__setitem__("alpha_per_s", 1.4e4)))
    assert "file" in _errors(mutated(lambda d: d["transient"].__setitem__("source", {"kind": "sampled"})))
    msg = _errors(mutated(lambda d: d["transient"].__setitem__("source", {"kind": "sampled", "file": "x.csv", "i0_a": 1.0})))
    assert "does not take i0_a" in msg and "i0_a, i0_a" not in msg  # the field shared by both parametric kinds is named once
    # the em_fields requirements name the mode in force
    msg = _errors(mutated(lambda d: d["soil"].update({"model": "two_layer", "rho_ohm_m": [100.0, 50.0], "thickness_m": [2.0]})))
    assert "analysis.mode='transient'" in msg and "uniform" in msg
    assert "analysis.mode='transient'" in _errors(mutated(lambda d: d["soil"].pop("eps_r")))
    assert "analysis.mode='transient'" in _errors(mutated(lambda d: d["frequency"].pop("sweep_hz")))
    # eps_r, sweep_hz and segments_per_wavelength belong to both full-wave modes and no other
    grid = tomllib.loads((examples_dir / "ieee80_b1_grid.toml").read_text(encoding="utf-8"))
    grid["frequency"]["sweep_hz"] = [60.0]
    msg = _errors(grid)
    assert "em_fields" in msg and "transient" in msg
    grid = tomllib.loads((examples_dir / "ieee80_b1_grid.toml").read_text(encoding="utf-8"))
    grid["soil"]["eps_r"] = 10.0
    msg = _errors(grid)
    assert "em_fields" in msg and "transient" in msg
    # the JSON schema carries the section
    js = schema.case_json_schema()
    assert "transient" in js["properties"] and "Transient" in js["$defs"] and "TransientSource" in js["$defs"]


def test_loader_builds_the_transient_extras_and_reads_the_samples_sidecar(examples_dir, tmp_path):
    from emitool.io import loader, schema

    loaded = loader.load_case(examples_dir / "rod_lightning_demo.toml")
    eng = loader.to_engine(loaded)
    assert eng.mode == "transient"
    tx = eng.extras["transient"]
    assert tx["time_step_s"] == loaded.case.transient.time_step_s and tx["window_s"] == loaded.case.transient.window_s
    assert tx["source"]["kind"] == "heidler" and tx["source"]["n"] == 10 and tx["source"]["delay_s"] == 0.0
    assert [p["name"] for p in tx["probes"]] == [p.name for p in loaded.case.transient.probes]
    assert tx["probes"][0]["step_to_m"] is not None and len(tx["probes"][0]["point_m"]) == 3
    assert tx["tail_cutoff"] == 1e-3 and tx["spectrum_cutoff"] == 1e-3 and tx["store_node_potentials"] is False
    assert eng.extras["injections"][0]["current"] == 1.0
    # em_fields cases carry no transient extras
    assert loader.to_engine(loader.load_case(examples_dir / "rod_harmonic_impedance.toml")).extras["transient"] is None
    # sampled source: the CSV sidecar is read relative to the case folder with the header time_s,current_a
    data = _lightning(examples_dir)
    data["transient"]["source"] = {"kind": "sampled", "file": "current.csv"}
    case = tmp_path / "sampled.toml"
    t = np.arange(0.0, 6.0e-4 + 0.5e-7, 1.0e-7)
    good = "time_s,current_a\n" + "\n".join(f"{tk:.8e},{ik:.8e}" for tk, ik in zip(t, heidler(t, I0, TAU1, TAU2, N_H), strict=True)) + "\n"
    (tmp_path / "current.csv").write_text(good, encoding="utf-8")
    from emitool.io.tomlw import dump_toml

    case.write_text(dump_toml(data), encoding="utf-8")
    assert not schema.validation_errors(loader.read_toml(case))
    eng = loader.to_engine(loader.load_case(case))
    src = eng.extras["transient"]["source"]
    assert src["kind"] == "sampled" and src["file"] == "current.csv" and src["time_s"].shape == t.shape and src["current_a"].max() > 0.99 * I0
    w = wf.waveform_from_spec(src)
    assert isinstance(w, wf.Sampled) and w.summary()["n_samples"] == t.size
    # a wrong header, a non-increasing time column and a missing file are refused with the file named
    (tmp_path / "current.csv").write_text("t,i\n0,0\n1e-6,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="time_s,current_a"):
        loader.to_engine(loader.load_case(case))
    # through `emitool run` the same refusal is a 'refused:' line with exit 1, not a traceback (as
    # `emitool validate` reports it)
    from typer.testing import CliRunner

    from emitool.cli.main import app

    r = CliRunner().invoke(app, ["run", str(case), "--out", str(tmp_path / "runs")])
    assert r.exit_code == 1 and "refused:" in r.output and "time_s,current_a" in r.output and "Traceback" not in r.output, r.output
    (tmp_path / "current.csv").write_text("time_s,current_a\n0,0\n1e-6,1\n1e-6,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="increas"):
        loader.to_engine(loader.load_case(case))
    (tmp_path / "current.csv").unlink()
    with pytest.raises((ValueError, FileNotFoundError), match="current.csv"):
        loader.to_engine(loader.load_case(case))
    r = CliRunner().invoke(app, ["run", str(case), "--out", str(tmp_path / "runs")])
    assert r.exit_code == 1 and "refused:" in r.output and "current.csv" in r.output and "not found" in r.output, r.output
