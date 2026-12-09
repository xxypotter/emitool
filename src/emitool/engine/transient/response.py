"""Transient response by the frequency-domain method on the full-wave sweep (Phase 9d, item T).

Method (L. Grcev and F. Dawalibi, "An electromagnetic model for transients in grounding systems",
IEEE Trans. Power Delivery 5(4), pp. 1773-1781, 1990; L. Grcev, "Computer analysis of transient
voltages in large grounding systems", IEEE Trans. Power Delivery 11(2), 1996): the injected current
i(t) is transformed to the frequency domain, the harmonic response per ampere (the feed impedance,
every node potential, the potential at every probe point) is computed at a set of frequencies, and
the product is transformed back to the time domain. The harmonic impedance at the feed is the
Lorenz-gauge scalar potential of the feed node per ampere, as ``engine.fullwave.solve`` defines it.

Time grid: dt = ``time_step_s``, T = ``window_s``, N_fft the smallest power of two with
N_fft dt >= T, t_n = n dt (n = 0..N_fft-1), L = N_fft dt, f_k = k / L (k = 0..N_fft/2), df = 1 / L,
f_nyq = 1 / (2 dt). With i_n = i(t_n), I_k = dt sum_n i_n e^{-j 2 pi k n / N} (numpy ``rfft`` scaled
by dt) approximates the continuous transform at f_k, and v_n = irfft(H_k I_k) / dt is the response;
Hermitian symmetry (rfft / irfft) makes v real and the one-sided grid is enough.

Checks (every refusal is a ValueError naming the quantity and what to change):
1. tail: |i(t_last)| <= ``tail_cutoff`` x crest, else window_s is too short (the message names the
   time at which the current falls below the cutoff);
2. Nyquist: |I_{N/2}| <= ``spectrum_cutoff`` x max |I_k|, else time_step_s is too coarse;
3. the lowest sweep frequency f_1 <= df (the DC bin k = 0 takes the quasi-static value and nothing
   is interpolated below f_1);
4. the highest sweep frequency f_M >= f_need, the highest FFT frequency at which |I_k| still exceeds
   the cutoff; above f_M the transfer functions are held at their f_M value. Every bin there is
   below the cutoff by construction, bin by bin, but the band as a whole can still hold a few
   percent of sum |I_k| (2.5 % above f_need for the rod example's Heidler current, 8.9 % for the
   double exponential), so a sweep that ends at f_need still moves the crest by 0.5 to 1.2 % and
   the early waveform by more (docs/transients.md). The summary therefore also reports
   f_need_product, the highest FFT frequency at which |Z_k I_k| with the held Z exceeds the cutoff
   of its own maximum, and a warning when f_need / f_M is above 0.5 or f_need_product lies above
   f_M;
5. the unwrapped phase of the feed impedance changes by less than 90 degrees between neighbouring
   sweep frequencies; the same rule is applied to every probe transfer function (a convention of
   this implementation: the probes are interpolated the same way and a surface point a few metres
   from the feed turns its phase by about Re k R per interval at the top of the sweep), while the
   node potentials only report their largest step: along an electrically long electrode the
   propagation phase Re k x of a node x metres from the feed turns by more than 90 degrees per
   interval at the top of the sweep (175 degrees over 5 to 10 MHz for the bottom of the 10 m rod
   with the 17-point sweep, Re k x predicting 177, while its |H| falls monotonically from 3.8 to
   1.3 V/A between 3 and 10 MHz, so it is propagation, not a zero crossing), where the current
   spectrum is already far below the cutoff; the measured
   sensitivity of the node crests to the sweep density is in docs/transients.md. The propagation
   turn (Re k(f_i+1) - Re k(f_i)) R of the farthest probe point and of the farthest node is
   reported beside the steps, because a true turn beyond 180 degrees per interval appears as a
   small step that the unwrapped-phase check cannot see (a warning names it for the probes).
The summary reports every ratio the checks used and the DC mismatch |Z(f_1) - R_LF| / R_LF.

The response of the Lorenz-gauge impedance carries an algebraic tail: its uniform first-order term
c(f) = -j k (1 + Gamma) / (4 pi sigma_c) is -K (j omega)^(1/2) with K = sqrt(mu0 rho) / (2 pi) in
the conductive range, a half-derivative operator whose impulse response decays as t^(-3/2), so the
GPR of a pulse of charge Q settles as K Q t^(-3/2) / (2 sqrt(pi)) after the current has gone (15 V
at 0.655 ms for the rod example's 0.51 C, 1e-4 of the crest), and the periodic images of that tail
set a floor of a few 1e-4 of the crest before the onset (measured in the unit tests, falling as
L^(-3/2) with the window). The GPR's end value is reported beside the current's tail ratio. The
probe potentials carry the same uniform term (they are Lorenz-gauge potentials relative to remote
earth like the GPR), so a probe potential's crest and its time depend on that convention and are
reported for completeness only; touch and step are differences in which the term cancels and are
the quantities to use.

Transfer functions: the sweep gives H at f_1 < ... < f_M; the DC values are the quasi-static
``mom.solve_grounding`` in the uniform soil with the same electrodes and segmentation controls
(Z(0) = R_LF, every node R_LF, probes the quasi-static surface potential per ampere); between f_1
and f_M PCHIP of ln|H| and of the unwrapped phase against ln f through the sweep points
(``interpolate_transfer``, one implementation for a scalar or an array of transfer functions). The
interpolated transfer function is not exactly causal (the magnitude and phase are interpolated
separately, so the Kramers-Kronig relation holds only at the sweep points); the acausal leak is
measured in the unit tests and recorded in docs/transients.md.

Outputs (L. Grcev, "Impulse efficiency of ground electrodes", IEEE Trans. Power Delivery 24(1),
2009): impulse impedance Z_imp = v_max / i_max (crest of the GPR over crest of the current), impulse
coefficient A = Z_imp / R_LF, transient impedance z(t) = v(t) / i(t) where |i(t)| exceeds 1 % of its
crest (NaN elsewhere), crest values and times, the lag of the GPR crest behind the current crest,
the timing marks of the current (crest, 10 % and 90 % on the front, 50 % on the tail), per-node
crests (computed in chunks of nodes so the working set stays near ``NODE_CHUNK_BYTES``), full node
histories on request, probe potentials, touch = v_feed(t) - phi_p(t) and step = phi_p(t) - phi_q(t)
for a probe with a partner.

The pure signal-processing functions (``TimeGrid``, ``spectrum``, ``interpolate_transfer``, the
checks, ``transient_response``, ``timing_marks``) carry no electromagnetic engine so the tests can
drive them with closed-form transfer functions; ``solve_transient`` runs the sweep, the DC solve,
the probes and the response.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.interpolate import PchipInterpolator

from emitool.engine.fullwave import kernels
from emitool.engine.fullwave import solve as fws
from emitool.engine.grounding import mom
from emitool.engine.models import SoilModel

TAIL_CUTOFF = 1.0e-3  # numerical control: |i(t_last)| / crest allowed at the end of the window
SPECTRUM_CUTOFF = 1.0e-3  # numerical control: |I_k| / max |I_k| counted as negligible (Nyquist, f_need)
PHASE_STEP_MAX_DEG = 90.0  # the interpolation needs less than this between neighbouring sweep points
TRANSIENT_IMPEDANCE_CURRENT_FLOOR = 0.01  # z(t) = v / i is reported where |i| exceeds this fraction of its crest
NODE_CHUNK_BYTES = 40.0e6  # nominal working set of a node chunk (interpolated transfer, product, history); the traced peak is about 1.25 x this: 50 MB for 441 nodes at N_fft = 65536, 48 MB at 131072
PROPAGATION_TURN_WARN_DEG = 180.0  # a true phase turn beyond this per interval appears as a small step to the unwrapped-phase check
F_NEED_MARGIN_WARN = 0.5  # f_need / f_M above this: the transfer functions held above f_M still shape the front
TAIL_SEARCH_FACTOR = 1.0e4  # the tail check looks for the cutoff crossing up to this multiple of the window
GRADE_TOL_M = 1.0e-9


# --------------------------------------------------------------------------------------
# Time grid and spectrum
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TimeGrid:
    """Uniform grid t_n = n dt, n = 0..N_fft-1, with N_fft the smallest power of two covering the
    window; one-sided FFT frequencies f_k = k / (N_fft dt)."""

    dt_s: float
    window_s: float
    n_fft: int

    @classmethod
    def build(cls, time_step_s: float, window_s: float) -> TimeGrid:
        dt, t_w = float(time_step_s), float(window_s)
        if not (dt > 0.0) or not np.isfinite(dt):
            raise ValueError("time_step_s must be a positive finite number of seconds")
        if not (t_w > dt) or not np.isfinite(t_w):
            raise ValueError(f"window_s = {t_w:g} s must exceed time_step_s = {dt:g} s")
        n = 1
        while n * dt < t_w * (1.0 - 1e-9):
            n *= 2
        return cls(dt, t_w, int(n))

    @property
    def length_s(self) -> float:
        return self.n_fft * self.dt_s

    @property
    def df_hz(self) -> float:
        return 1.0 / self.length_s

    @property
    def f_nyquist_hz(self) -> float:
        return 0.5 / self.dt_s

    @property
    def n_frequencies(self) -> int:
        return self.n_fft // 2 + 1

    @cached_property
    def time_s(self) -> np.ndarray:
        return np.arange(self.n_fft, dtype=float) * self.dt_s

    @cached_property
    def frequency_hz(self) -> np.ndarray:
        return np.fft.rfftfreq(self.n_fft, self.dt_s)

    def summary(self) -> dict:
        return {"time_step_s": self.dt_s, "window_s": self.window_s, "n_fft": self.n_fft, "length_s": self.length_s, "df_hz": self.df_hz, "f_nyquist_hz": self.f_nyquist_hz, "n_frequencies": self.n_frequencies}


def spectrum(current_a, dt_s: float) -> np.ndarray:
    """I_k = dt sum_n i_n e^{-j 2 pi k n / N}: the continuous transform at f_k in A s."""
    return float(dt_s) * np.fft.rfft(np.asarray(current_a, dtype=float))


def transient_response(h_grid, i_spectrum, grid: TimeGrid) -> np.ndarray:
    """v = irfft(H_k I_k, N_fft) / dt for a transfer function on the FFT grid, shape (K,) or (K, n)
    with K = N_fft / 2 + 1; returns (N_fft,) or (N_fft, n)."""
    h = np.asarray(h_grid, dtype=complex)
    spec = np.asarray(i_spectrum, dtype=complex)
    if h.shape[0] != grid.n_frequencies or spec.shape != (grid.n_frequencies,):
        raise ValueError(f"the transfer function and the spectrum must sit on the FFT grid of {grid.n_frequencies} frequencies")
    prod = h * spec if h.ndim == 1 else h * spec[:, None]
    return np.fft.irfft(prod, n=grid.n_fft, axis=0) / grid.dt_s


# --------------------------------------------------------------------------------------
# Interpolation of the harmonic transfer functions onto the FFT grid
# --------------------------------------------------------------------------------------
def interpolate_transfer(f_sweep, h_sweep, h_dc, f_grid) -> np.ndarray:
    """Transfer function(s) on ``f_grid`` from the sweep values at f_1 < ... < f_M (shape (M,) or
    (M, n)): PCHIP of ln|H| and of the unwrapped phase against ln f between f_1 and f_M, the DC bin
    (f = 0) takes ``h_dc`` (scalar or (n,)), frequencies above f_M hold the f_M value, and a positive
    frequency below f_1 is refused (nothing is extrapolated downwards)."""
    f_s = np.asarray(f_sweep, dtype=float).ravel()
    h = np.asarray(h_sweep, dtype=complex)
    f_g = np.asarray(f_grid, dtype=float).ravel()
    if f_s.size == 0 or np.any(f_s <= 0.0) or np.any(np.diff(f_s) <= 0.0):
        raise ValueError("f_sweep must be strictly increasing positive frequencies")
    if h.shape[0] != f_s.size or h.ndim not in (1, 2):
        raise ValueError(f"h_sweep must have shape (M,) or (M, n) with M = {f_s.size} sweep frequencies, got {h.shape}")
    if np.any(np.abs(h) == 0.0) or not np.all(np.isfinite(h)):
        raise ValueError("transfer functions must be finite and non-zero at every sweep frequency (ln|H| is interpolated)")
    dc = f_g == 0.0
    below = (f_g > 0.0) & (f_g < f_s[0] * (1.0 - 1e-12))
    if np.any(below):
        raise ValueError(
            f"the grid holds {int(np.count_nonzero(below))} positive frequencies below the lowest sweep frequency {f_s[0]:.4g} Hz "
            f"(down to {np.min(f_g[below]):.4g} Hz); nothing is interpolated there: add a sweep frequency at or below {np.min(f_g[below]):.4g} Hz"
        )
    above = f_g > f_s[-1] * (1.0 + 1e-12)
    inside = ~(dc | below | above)
    out = np.empty((f_g.size,) + h.shape[1:], dtype=complex)
    ln_mag = np.log(np.abs(h))
    phase = np.unwrap(np.angle(h), axis=0)
    if np.any(inside):
        x = np.clip(np.log(f_g[inside]), np.log(f_s[0]), np.log(f_s[-1]))
        if f_s.size >= 2:
            lm = PchipInterpolator(np.log(f_s), ln_mag, axis=0, extrapolate=False)(x)
            ph = PchipInterpolator(np.log(f_s), phase, axis=0, extrapolate=False)(x)
        else:
            lm = np.broadcast_to(ln_mag[0], (x.size,) + h.shape[1:])
            ph = np.broadcast_to(phase[0], (x.size,) + h.shape[1:])
        out[inside] = np.exp(lm) * np.exp(1j * ph)
    out[above] = h[-1]
    out[dc] = np.asarray(h_dc, dtype=complex)
    return out


def phase_step_max_deg(h_sweep) -> float:
    """Largest change of the unwrapped phase between neighbouring sweep points, over every column."""
    h = np.asarray(h_sweep, dtype=complex)
    if h.shape[0] < 2:
        return 0.0
    steps = np.abs(np.diff(np.degrees(np.unwrap(np.angle(h), axis=0)), axis=0))
    return float(np.max(steps))


# --------------------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------------------
def _time_below_cutoff(waveform, grid: TimeGrid, level_a: float) -> float | None:
    """First time after which |i| stays below ``level_a``, searched on a geometric grid from the
    end of the window up to ``TAIL_SEARCH_FACTOR`` windows and refined by bisection; None when the
    current has not fallen below the level by then (a sampled current held at its last value)."""
    t = grid.length_s * np.logspace(0.0, np.log10(TAIL_SEARCH_FACTOR), 4097)
    a = np.abs(np.asarray(waveform(t), dtype=float))
    over = np.nonzero(a > level_a)[0]
    if over.size == 0:
        return float(grid.length_s)
    k = int(over[-1])
    if k == a.size - 1:
        return None
    lo, hi = float(t[k]), float(t[k + 1])
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if abs(float(waveform(np.array([mid]))[0])) > level_a:
            lo = mid
        else:
            hi = mid
    return hi


def check_tail(waveform, grid: TimeGrid, current_a, tail_cutoff: float = TAIL_CUTOFF) -> float:
    """|i(t_last)| / crest, refused above ``tail_cutoff`` with the time at which the current falls
    below the cutoff (or the statement that it does not)."""
    i = np.asarray(current_a, dtype=float)
    crest = float(np.max(np.abs(i)))
    if crest == 0.0:
        raise ValueError("the current is zero on the whole time grid; check the waveform parameters and the delay against window_s")
    ratio = float(abs(i[-1]) / crest)
    if ratio > tail_cutoff:
        t_c = _time_below_cutoff(waveform, grid, tail_cutoff * crest)
        head = f"window_s too short: the current is still {ratio:.3g} of its crest at the end of the FFT window L = N_fft dt = {grid.length_s:.4g} s (window_s = {grid.window_s:g} s, N_fft = {grid.n_fft})"
        if t_c is None:
            raise ValueError(f"{head}; it does not fall below tail_cutoff = {tail_cutoff:g} of its crest within {TAIL_SEARCH_FACTOR:g} windows (a sampled current is held at its last value, {i[-1]:.4g} A here): extend the samples to where the current has decayed, or raise tail_cutoff")
        raise ValueError(f"{head}; it falls below tail_cutoff = {tail_cutoff:g} of its crest at t = {t_c:.4g} s, so set window_s to at least {t_c:.4g} s (the grid rounds up to the next power of two of samples)")
    return ratio


def check_nyquist(i_spectrum, grid: TimeGrid, spectrum_cutoff: float = SPECTRUM_CUTOFF) -> float:
    """|I_{N/2}| / max |I_k|, refused above ``spectrum_cutoff``."""
    mag = np.abs(np.asarray(i_spectrum, dtype=complex))
    ratio = float(mag[-1] / np.max(mag))
    if ratio > spectrum_cutoff:
        raise ValueError(f"time_step_s too coarse: the spectrum at the Nyquist frequency {grid.f_nyquist_hz:.4g} Hz is {ratio:.3g} of its maximum (spectrum_cutoff = {spectrum_cutoff:g}); halve the time step")
    return ratio


def f_need_hz(i_spectrum, grid: TimeGrid, spectrum_cutoff: float = SPECTRUM_CUTOFF) -> float:
    """The highest FFT frequency at which |I_k| still exceeds ``spectrum_cutoff`` x max |I_k|: above
    it every bin is below the cutoff."""
    mag = np.abs(np.asarray(i_spectrum, dtype=complex))
    above = np.nonzero(mag > spectrum_cutoff * np.max(mag))[0]
    return float(grid.frequency_hz[int(above[-1])])


def check_sweep_coverage(f_sweep, grid: TimeGrid, f_need: float, spectrum_cutoff: float = SPECTRUM_CUTOFF) -> dict:
    """f_1 <= df and f_M >= f_need; returns the two ratios."""
    f_s = np.asarray(f_sweep, dtype=float)
    f_1, f_m = float(f_s[0]), float(f_s[-1])
    df = grid.df_hz
    if f_1 > df * (1.0 + 1e-12):
        raise ValueError(
            f"the lowest sweep frequency {f_1:.4g} Hz lies above the FFT frequency step df = 1 / (N_fft dt) = {df:.4g} Hz; "
            f"add a sweep frequency at or below {df:.4g} Hz (the DC bin takes the quasi-static value and nothing is interpolated below the lowest sweep frequency)"
        )
    if f_m < f_need * (1.0 - 1e-12):
        raise ValueError(
            f"the highest sweep frequency {f_m:.4g} Hz lies below f_need = {f_need:.4g} Hz, the highest FFT frequency at which the current spectrum "
            f"still exceeds spectrum_cutoff = {spectrum_cutoff:g} of its maximum; add sweep frequencies up to at least {f_need:.4g} Hz"
        )
    return {"sweep_min_over_df": f_1 / df, "f_need_over_sweep_max": f_need / f_m}


def propagation_turn_max_deg(re_k_per_m, distance_m: float) -> tuple[float, int]:
    """Largest change of the propagation phase Re k R between neighbouring sweep frequencies for a
    point ``distance_m`` from the feed (degrees) and the index of that interval; the design rule
    for the sweep is that it stays below 90 degrees for the farthest probe and node, and beyond
    180 degrees a true turn appears as a small step that the unwrapped-phase check cannot see."""
    k = np.asarray(re_k_per_m, dtype=float)
    if k.size < 2 or distance_m <= 0.0:
        return 0.0, 0
    steps = np.abs(np.diff(k)) * float(distance_m)
    j = int(np.argmax(steps))
    return float(np.degrees(steps[j])), j


def check_phase_continuity(f_sweep, z_sweep, max_step_deg: float = PHASE_STEP_MAX_DEG, label: str = "the feed impedance") -> float:
    """Largest change of the unwrapped phase of a transfer function (the feed impedance, or a
    probe's potential per ampere) between neighbouring sweep frequencies, refused at or above
    ``max_step_deg``. The node potentials are not held to this rule: along an electrically long
    electrode the propagation phase Re k x of a node x metres from the feed legitimately turns by
    more than 90 degrees per interval at the top of the sweep (the bottom of the 10 m rod turns by
    175 degrees between 5 and 10 MHz with the 17-point sweep, Re k x predicting 177, while its |H|
    falls monotonically, so it is propagation delay, not a zero crossing), where the current
    spectrum is already far below the cutoff; their largest
    step is reported as information with a warning, and ``propagation_turn_max_deg`` gives the
    turn the rule cannot see once it exceeds 180 degrees."""
    f_s = np.asarray(f_sweep, dtype=float)
    z = np.asarray(z_sweep, dtype=complex)
    if z.size < 2:
        return 0.0
    steps = np.abs(np.diff(np.degrees(np.unwrap(np.angle(z)))))
    k = int(np.argmax(steps))
    if steps[k] >= max_step_deg:
        raise ValueError(
            f"the phase of {label} changes by {steps[k]:.3g} degrees between the sweep frequencies {f_s[k]:.4g} and {f_s[k + 1]:.4g} Hz "
            f"(the interpolation needs less than {max_step_deg:g} degrees per interval); add sweep frequencies between them"
        )
    return float(steps[k])


# --------------------------------------------------------------------------------------
# Timing marks
# --------------------------------------------------------------------------------------
def _crossing(t: np.ndarray, a: np.ndarray, j: int, k: int, level: float) -> float:
    """Linear interpolation of the time where ``a`` crosses ``level`` between samples j and k."""
    if a[k] == a[j]:
        return float(t[k])
    return float(t[j] + (level - a[j]) / (a[k] - a[j]) * (t[k] - t[j]))


def timing_marks(time_s, current_a) -> dict:
    """Crest (value and time), the 10 % and 90 % times on the front, the 50 % time on the tail and
    the 10 to 90 % front duration of |i(t)| (threshold crossings linearly interpolated between
    samples; NaN when the tail does not fall to half the crest within the grid)."""
    t = np.asarray(time_s, dtype=float)
    i = np.asarray(current_a, dtype=float)
    a = np.abs(i)
    k = int(np.argmax(a))
    crest = float(a[k])

    def before(level: float) -> float:
        j = k
        while j > 0 and a[j - 1] >= level:
            j -= 1
        return float(t[0]) if j == 0 else _crossing(t, a, j - 1, j, level)

    def after(level: float) -> float:
        m = np.nonzero(a[k:] < level)[0]
        if m.size == 0:
            return float("nan")
        j = k + int(m[0])
        return _crossing(t, a, j - 1, j, level)

    t10, t90 = before(0.1 * crest), before(0.9 * crest)
    return {
        "crest_a": crest,
        "polarity": 1 if i[k] >= 0.0 else -1,
        "crest_time_s": float(t[k]),
        "t10_s": t10,
        "t90_s": t90,
        "front_10_90_s": t90 - t10,
        "half_value_time_s": after(0.5 * crest),
    }


# --------------------------------------------------------------------------------------
# Probes and the solution
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class Probe:
    """A point at grade where the potential is followed in time; with ``step_to_m`` the step
    voltage to that partner point is reported too."""

    name: str
    point_m: np.ndarray
    step_to_m: np.ndarray | None = None

    def __post_init__(self) -> None:
        p = np.asarray(self.point_m, dtype=float).ravel()
        if p.shape != (3,) or abs(p[2]) > GRADE_TOL_M:
            raise ValueError(f"probe {self.name!r}: point_m must be [x, y, 0] at grade, got {np.asarray(self.point_m).tolist()}")
        object.__setattr__(self, "point_m", p)
        if self.step_to_m is not None:
            q = np.asarray(self.step_to_m, dtype=float).ravel()
            if q.shape != (3,) or abs(q[2]) > GRADE_TOL_M:
                raise ValueError(f"probe {self.name!r}: step_to_m must be [x, y, 0] at grade, got {np.asarray(self.step_to_m).tolist()}")
            object.__setattr__(self, "step_to_m", q)


def _check_probes(probes: tuple[Probe, ...]) -> None:
    names = [p.name for p in probes]
    if len(set(names)) != len(names):
        raise ValueError(f"probe names must be unique; got {names}")


def _node_chunk(n_fft: int) -> int:
    return max(1, int(NODE_CHUNK_BYTES // (32.0 * n_fft)))


def _node_response(f_sweep, h_nodes: np.ndarray, r_lf: float, i_spec: np.ndarray, grid: TimeGrid, store: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """Per-node crest |v_n(t)| (and the histories when ``store``), node chunks sized by
    ``NODE_CHUNK_BYTES``."""
    n = h_nodes.shape[1]
    crest = np.empty(n)
    hist = np.empty((grid.n_fft, n)) if store else None
    chunk = _node_chunk(grid.n_fft)
    for c0 in range(0, n, chunk):
        c1 = min(c0 + chunk, n)
        h = interpolate_transfer(f_sweep, h_nodes[:, c0:c1], np.full(c1 - c0, r_lf), grid.frequency_hz)
        v = transient_response(h, i_spec, grid)
        crest[c0:c1] = np.max(np.abs(v), axis=0)
        if hist is not None:
            hist[:, c0:c1] = v
    return crest, hist


@dataclass(frozen=True, eq=False)
class TransientSolution:
    waveform: object
    grid: TimeGrid
    sweep: fws.FullwaveSweep
    dc: mom.GroundingSolution
    probes: tuple[Probe, ...]
    tail_cutoff: float
    spectrum_cutoff: float
    current_a: np.ndarray
    current_spectrum_a_s: np.ndarray
    impedance_grid_ohm: np.ndarray
    gpr_v: np.ndarray
    node_crest_v: np.ndarray
    node_potential_v: np.ndarray | None
    probe_transfer_v_per_a: np.ndarray
    probe_transfer_dc_v_per_a: np.ndarray
    probe_potential_v: np.ndarray
    step_partner_potential_v: np.ndarray
    touch_v: np.ndarray
    step_v: np.ndarray
    checks: dict
    timing: dict
    warnings: tuple[str, ...] = ()

    @property
    def frequencies_hz(self) -> np.ndarray:
        return self.sweep.frequencies_hz

    @property
    def injection_node(self) -> int:
        return self.sweep.solutions[0].injection_node

    @property
    def r_lf_ohm(self) -> float:
        return float(self.dc.resistance_ohm)

    @cached_property
    def current_marks(self) -> dict:
        return timing_marks(self.grid.time_s, self.current_a)

    @property
    def current_crest_a(self) -> float:
        return self.current_marks["crest_a"]

    @property
    def gpr_crest_index(self) -> int:
        return int(np.argmax(np.abs(self.gpr_v)))

    @property
    def gpr_crest_v(self) -> float:
        return float(abs(self.gpr_v[self.gpr_crest_index]))

    @property
    def gpr_crest_time_s(self) -> float:
        return float(self.grid.time_s[self.gpr_crest_index])

    @property
    def lag_s(self) -> float:
        return self.gpr_crest_time_s - self.current_marks["crest_time_s"]

    @property
    def impulse_impedance_ohm(self) -> float:
        """Z_imp = v_max / i_max (Grcev 2009)."""
        return self.gpr_crest_v / self.current_crest_a

    @property
    def impulse_coefficient(self) -> float:
        """A = Z_imp / R_LF (Grcev 2009)."""
        return self.impulse_impedance_ohm / self.r_lf_ohm

    @cached_property
    def transient_impedance_ohm(self) -> np.ndarray:
        """z(t) = v(t) / i(t) where |i| exceeds ``TRANSIENT_IMPEDANCE_CURRENT_FLOOR`` of its crest."""
        live = np.abs(self.current_a) > TRANSIENT_IMPEDANCE_CURRENT_FLOOR * self.current_crest_a
        z = np.full(self.current_a.shape, np.nan)
        z[live] = self.gpr_v[live] / self.current_a[live]
        return z

    def _crest(self, series: np.ndarray) -> tuple[float | None, float | None]:
        if np.all(np.isnan(series)):
            return None, None
        k = int(np.nanargmax(np.abs(series)))
        return float(abs(series[k])), float(self.grid.time_s[k])

    def probe_rows(self) -> list[dict]:
        rows = []
        for j, p in enumerate(self.probes):
            pot, t_pot = self._crest(self.probe_potential_v[:, j])
            touch, t_touch = self._crest(self.touch_v[:, j])
            step, t_step = self._crest(self.step_v[:, j])
            rows.append(
                {
                    "name": p.name,
                    "point_m": [float(v) for v in p.point_m],
                    "step_to_m": None if p.step_to_m is None else [float(v) for v in p.step_to_m],
                    "distance_to_feed_m": float(np.linalg.norm(p.point_m - self.sweep.segmentation.nodes[self.injection_node])),
                    "potential_crest_v": pot,
                    "potential_crest_time_s": t_pot,
                    "touch_crest_v": touch,
                    "touch_crest_time_s": t_touch,
                    "step_crest_v": step,
                    "step_crest_time_s": t_step,
                    "dc_transfer_v_per_a": float(self.probe_transfer_dc_v_per_a[j]),
                    "transfer_at_sweep_max_v_per_a": float(abs(self.probe_transfer_v_per_a[-1, j])),
                }
            )
        return rows

    def summary(self) -> dict:
        marks = self.current_marks
        z = self.sweep.impedance_ohm
        k_max = int(np.argmax(np.abs(z)))
        rows = self.probe_rows()
        touch = [r["touch_crest_v"] for r in rows if r["touch_crest_v"] is not None]
        step = [r["step_crest_v"] for r in rows if r["step_crest_v"] is not None]
        live = np.isfinite(self.transient_impedance_ohm)
        return {
            "method": "frequency-domain method (Grcev and Dawalibi 1990): I_k = dt rfft(i), V_k = H_k I_k, v = irfft(V) / dt; H from the full-wave sweep interpolated onto the FFT grid, DC bin from the quasi-static solve",
            "waveform": self.waveform.summary(),
            "grid": self.grid.summary(),
            "checks": dict(self.checks),
            "r_lf_ohm": self.r_lf_ohm,
            "impulse_impedance_ohm": self.impulse_impedance_ohm,
            "impulse_coefficient": self.impulse_coefficient,
            "harmonic_max_magnitude_ohm": float(abs(z[k_max])),
            "harmonic_max_frequency_hz": float(self.frequencies_hz[k_max]),
            "current": {
                "crest_a": marks["crest_a"],
                "polarity": marks["polarity"],
                "crest_time_s": marks["crest_time_s"],
                "t10_s": marks["t10_s"],
                "t90_s": marks["t90_s"],
                "front_10_90_s": marks["front_10_90_s"],
                "half_value_time_s": marks["half_value_time_s"],
                "charge_c": float(self.current_spectrum_a_s[0].real),
                "end_ratio": self.checks["tail_ratio"],
            },
            "gpr": {
                "crest_v": self.gpr_crest_v,
                "crest_time_s": self.gpr_crest_time_s,
                "lag_s": self.lag_s,
                "min_v": float(np.min(self.gpr_v)),
                "end_ratio": float(abs(self.gpr_v[-1]) / self.gpr_crest_v),
            },
            "transient_impedance": {
                "min_ohm": float(np.nanmin(self.transient_impedance_ohm)) if np.any(live) else None,
                "max_ohm": float(np.nanmax(self.transient_impedance_ohm)) if np.any(live) else None,
                "at_current_crest_ohm": float(self.transient_impedance_ohm[int(np.argmax(np.abs(self.current_a)))]),
                "current_floor": TRANSIENT_IMPEDANCE_CURRENT_FLOOR,
            },
            "node_crest_max_v": float(np.max(self.node_crest_v)),
            "node_crest_min_v": float(np.min(self.node_crest_v)),
            "node_crest_argmax": int(np.argmax(self.node_crest_v)),
            "n_nodes": int(self.node_crest_v.size),
            "store_node_potentials": self.node_potential_v is not None,
            "probes": rows,
            "n_probes": len(rows),
            "touch_crest_max_v": max(touch) if touch else None,
            "step_crest_max_v": max(step) if step else None,
            "injection": {"node": self.injection_node, "point_m": [float(v) for v in self.sweep.segmentation.nodes[self.injection_node]]},
            "timing": dict(self.timing),
            "warnings": list(self.warnings),
            "notes": [
                "frequency-domain method of Grcev and Dawalibi 1990 (Grcev 1996 for grids): the current is sampled on N_fft points, I_k = dt rfft(i), V_k = H_k I_k with H the harmonic transfer functions of the full-wave sweep interpolated onto the FFT grid (PCHIP of ln|H| and of the unwrapped phase against ln f), the DC bin from the quasi-static solve (R_LF at every node, the quasi-static surface potential at the probes), held above the highest sweep frequency where every bin of the current spectrum is below spectrum_cutoff; v = irfft(V) / dt",
                "impulse impedance Z_imp = v_max / i_max and impulse coefficient A = Z_imp / R_LF after Grcev 2009; z(t) = v(t) / i(t) where |i| exceeds 1 % of its crest, NaN elsewhere",
                "the GPR and the probe potentials are the Lorenz-gauge scalar potentials of em_fields relative to remote earth (the harmonic impedance of Grcev and Dawalibi 1990) and carry its uniform first-order term, a half-derivative of the current: the DC bin takes the quasi-static value and the DC mismatch |Z(f_1) - R_LF| / R_LF is reported; a probe potential's crest and its time depend on that convention and are reported for completeness only; touch and step are differences in which the term cancels and are the quantities to use",
                "linear system in a homogeneous earth with constant rho and eps_r: no soil ionisation, no frequency-dependent soil parameters, no layered earth; the one-sided grid assumes the response has decayed within the window (tail check); the interpolated transfer function is causal only at the sweep points, the acausal leak before the onset is a few 1e-4 of the crest on the rod example and falls with a denser sweep (docs/transients.md)",
            ],
        }


def solve_transient(
    electrodes: list[mom.Electrode],
    medium: kernels.Medium,
    frequencies_hz,
    waveform,
    time_step_s: float,
    window_s: float,
    injection_point=None,
    injection_node: int | None = None,
    probes=(),
    tail_cutoff: float = TAIL_CUTOFF,
    spectrum_cutoff: float = SPECTRUM_CUTOFF,
    store_node_potentials: bool = False,
    max_segment_m: float = 1.0,
    n_gauss: int = 4,
    segments_per_wavelength: int = fws.SEGMENTS_PER_WAVELENGTH,
    junction_tol_m: float = 0.0,
    connect_crossings: bool = True,
) -> TransientSolution:
    """Transient GPR, node crests and probe potentials of ``electrodes`` in ``medium`` for the
    current ``waveform`` (module docstring). The checks that need only the waveform and the sweep
    frequencies run before the sweep; the phase check runs on its result."""
    t0 = time.perf_counter()
    if medium.rho_ohm_m is None:
        raise ValueError("the transient mode needs an earth medium (Medium.earth with rho and eps_r); the quasi-static DC solve has no free-space form")
    freqs = np.unique(np.asarray(list(frequencies_hz), dtype=float))
    if freqs.size == 0 or np.any(freqs <= 0.0):
        raise ValueError("the sweep needs at least one positive frequency")
    probes = tuple(probes)
    _check_probes(probes)
    grid = TimeGrid.build(time_step_s, window_s)
    current = np.asarray(waveform(grid.time_s), dtype=float)
    if current.shape != grid.time_s.shape or not np.all(np.isfinite(current)):
        raise ValueError("the waveform must return one finite current per grid time")
    checks: dict = {"tail_cutoff": float(tail_cutoff), "spectrum_cutoff": float(spectrum_cutoff), "phase_step_max_deg_allowed": PHASE_STEP_MAX_DEG, "df_hz": grid.df_hz, "f_nyquist_hz": grid.f_nyquist_hz}
    checks["tail_ratio"] = check_tail(waveform, grid, current, tail_cutoff)
    spec = spectrum(current, grid.dt_s)
    checks["nyquist_ratio"] = check_nyquist(spec, grid, spectrum_cutoff)
    f_need = f_need_hz(spec, grid, spectrum_cutoff)
    checks.update({"f_need_hz": f_need, "sweep_min_hz": float(freqs[0]), "sweep_max_hz": float(freqs[-1]), "n_sweep": int(freqs.size)})
    checks.update(check_sweep_coverage(freqs, grid, f_need, spectrum_cutoff))
    # the harmonic solve, per ampere
    t1 = time.perf_counter()
    sweep = fws.sweep_fullwave(
        electrodes, medium, freqs, injection_a=1.0, injection_point=injection_point, injection_node=injection_node,
        max_segment_m=max_segment_m, n_gauss=n_gauss, segments_per_wavelength=segments_per_wavelength,
        junction_tol_m=junction_tol_m, connect_crossings=connect_crossings,
    )
    t_sweep = time.perf_counter() - t1
    z = sweep.impedance_ohm
    checks["phase_step_max_deg"] = check_phase_continuity(freqs, z)
    # the DC values from the quasi-static solve in the uniform soil
    t2 = time.perf_counter()
    dc = mom.solve_grounding(electrodes, SoilModel.uniform(medium.rho_ohm_m), injection_a=1.0, max_segment_m=max_segment_m, n_gauss=n_gauss, junction_tol_m=junction_tol_m, connect_crossings=connect_crossings)
    r_lf = float(dc.resistance_ohm)
    t_dc = time.perf_counter() - t2
    checks["r_lf_ohm"] = r_lf
    checks["z_first_sweep_ohm"] = {"real": float(z[0].real), "imag": float(z[0].imag), "magnitude": float(abs(z[0])), "angle_deg": float(np.degrees(np.angle(z[0])))}
    checks["dc_mismatch"] = float(abs(z[0] - r_lf) / r_lf)
    # the response at the feed, the nodes and the probes
    t3 = time.perf_counter()
    h_z = interpolate_transfer(freqs, z, r_lf, grid.frequency_hz)
    gpr = transient_response(h_z, spec, grid)
    # the product |Z_k I_k| with Z held above f_M: where the GPR spectrum itself falls below the cutoff
    f_need_prod = f_need_hz(h_z * spec, grid, spectrum_cutoff)
    checks.update({"f_need_product_hz": f_need_prod, "f_need_product_over_sweep_max": f_need_prod / float(freqs[-1])})
    warnings: list[str] = []
    if checks["f_need_over_sweep_max"] > F_NEED_MARGIN_WARN:
        warnings.append(
            f"f_need / f_M = {checks['f_need_over_sweep_max']:.2f}: the sweep ends close to f_need = {f_need:.4g} Hz and the transfer functions held above f_M = {freqs[-1]:.4g} Hz still shape the front "
            f"(on the rod example a sweep ending at f_need lowers the crest by 0.5 % for the Heidler current and 1.2 % for the double exponential, and moves the early waveform by up to 1.3 % and 17 % of the crest); extend the sweep to several times f_need"
        )
    if f_need_prod > float(freqs[-1]) * (1.0 + 1e-12):
        warnings.append(
            f"the GPR spectrum |Z_k I_k| (Z held above f_M) still exceeds spectrum_cutoff = {spectrum_cutoff:g} of its maximum up to f_need_product = {f_need_prod:.4g} Hz, above the highest sweep frequency {freqs[-1]:.4g} Hz: the held value shapes the response there; extend the sweep"
        )
    # propagation turn Re k R per sweep interval for the farthest node and probe point
    re_k = np.array([medium.wavenumber(f).real for f in freqs])
    feed_pt = sweep.segmentation.nodes[sweep.solutions[0].injection_node]
    r_nodes = float(np.max(np.linalg.norm(sweep.segmentation.nodes - feed_pt[None, :], axis=1)))
    turn_nodes, k_turn = propagation_turn_max_deg(re_k, r_nodes)
    checks.update({"farthest_node_m": r_nodes, "propagation_turn_max_deg_nodes": turn_nodes})
    h_nodes = np.stack([s.node_potentials / s.injection_a for s in sweep.solutions])
    checks["phase_step_max_deg_nodes"] = phase_step_max_deg(h_nodes)
    if checks["phase_step_max_deg_nodes"] >= PHASE_STEP_MAX_DEG and freqs.size >= 2:
        warnings.append(
            f"the node potentials turn by up to {checks['phase_step_max_deg_nodes']:.3g} degrees between neighbouring sweep frequencies (the propagation phase Re k x over the {r_nodes:.3g} m to the farthest node changes by about {turn_nodes:.3g} degrees between {freqs[k_turn]:.4g} and {freqs[k_turn + 1]:.4g} Hz): "
            f"the crests of the nodes far from the feed are reported with their high-frequency content under-resolved (they move by 9e-4 on the 10 m rod between a 17-point and an 86-point sweep and by up to 4e-3 on the 20 m grid between 17 and 43 points, docs/transients.md); add sweep frequencies at the top of the sweep when the node crests matter"
        )
    node_crest, node_hist = _node_response(freqs, h_nodes, r_lf, spec, grid, bool(store_node_potentials))
    n_p = len(probes)
    partners = [j for j, p in enumerate(probes) if p.step_to_m is not None]
    if n_p:
        pts = np.concatenate([np.stack([p.point_m for p in probes]), np.stack([probes[j].step_to_m for j in partners])] if partners else [np.stack([p.point_m for p in probes])])
        r_probes = float(np.max(np.linalg.norm(pts - feed_pt[None, :], axis=1)))
        turn_probes, k_p = propagation_turn_max_deg(re_k, r_probes)
        checks.update({"farthest_probe_m": r_probes, "propagation_turn_max_deg_probes": turn_probes})
        if turn_probes >= PROPAGATION_TURN_WARN_DEG:
            warnings.append(
                f"the propagation phase Re k R of the farthest probe point (R = {r_probes:.3g} m from the feed) changes by about {turn_probes:.3g} degrees between the sweep frequencies {freqs[k_p]:.4g} and {freqs[k_p + 1]:.4g} Hz, "
                f"beyond the 180 degrees the unwrapped-phase check can resolve, so a phase step there may be aliased; add sweep frequencies between them"
            )
        h_p = np.stack([s.surface_potential(pts) / s.injection_a for s in sweep.solutions])
        h_p_dc = np.asarray(dc.surface_potential(pts), dtype=float) / dc.injection_a
        labels = [f"the potential at probe {p.name!r}" for p in probes] + [f"the potential at the step partner of probe {probes[j].name!r}" for j in partners]
        checks["phase_step_max_deg_probes"] = max(check_phase_continuity(freqs, h_p[:, col], label=lab) for col, lab in enumerate(labels))
        phi = transient_response(interpolate_transfer(freqs, h_p, h_p_dc, grid.frequency_hz), spec, grid)
        probe_pot = phi[:, :n_p]
        partner_pot = np.full((grid.n_fft, n_p), np.nan)
        for col, j in enumerate(partners):
            partner_pot[:, j] = phi[:, n_p + col]
        probe_transfer = h_p[:, :n_p]
        probe_dc = h_p_dc[:n_p]
    else:
        checks.update({"farthest_probe_m": 0.0, "propagation_turn_max_deg_probes": 0.0, "phase_step_max_deg_probes": 0.0})
        probe_pot = partner_pot = np.zeros((grid.n_fft, 0))
        probe_transfer = np.zeros((freqs.size, 0), dtype=complex)
        probe_dc = np.zeros(0)
    touch = gpr[:, None] - probe_pot
    step = probe_pot - partner_pot
    t_resp = time.perf_counter() - t3
    timing = {"sweep_s": t_sweep, "dc_s": t_dc, "response_s": t_resp, "total_s": time.perf_counter() - t0, "node_chunk": _node_chunk(grid.n_fft)}
    return TransientSolution(
        waveform, grid, sweep, dc, probes, float(tail_cutoff), float(spectrum_cutoff), current, spec, h_z, gpr, node_crest, node_hist,
        probe_transfer, probe_dc, probe_pot, partner_pot, touch, step, checks, timing, tuple(warnings),
    )
