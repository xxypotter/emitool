"""Current waveforms of the transient mode (Phase 9d).

Each waveform is callable on an array of times in seconds and returns the current in amperes, zero
before its onset ``delay_s``; ``summary()`` records its parameters. The parametric waveforms carry
the closed-form ``derivative``; the double exponential also its Fourier transform ``spectrum``.

Heidler function (F. Heidler, "Analytische Blitzstromfunktion zur LEMP-Berechnung", 18th ICLP,
Munich 1985; the form adopted by IEC 62305-1), with x = (t - d) / tau1:

    i(t) = (I0 / eta) x^n / (1 + x^n) exp(-(t - d) / tau2),   eta = exp(-(tau1 / tau2) (n tau2 / tau1)^(1/n))

eta is the crest correction, so the crest of i sits close to I0 (0.15 % below it for n = 10,
tau1 = 1 us, tau2 = 50 us, unit test). The onset is smooth (i grows as x^n), which keeps the
band-limited reconstruction of the response free of ringing. x^n / (1 + x^n) is evaluated as the
logistic function of n ln x, which neither overflows nor loses the onset.

Double exponential:

    i(t) = I0 (exp(-alpha (t - d)) - exp(-beta (t - d))),   beta > alpha > 0
    crest at t - d = ln(beta / alpha) / (beta - alpha)
    I(f) = I0 [1 / (alpha + j omega) - 1 / (beta + j omega)] exp(-j omega d),   omega = 2 pi f

Its derivative jumps from 0 to I0 (beta - alpha) at the onset, so the inductive part of a response
has a step there and the band-limited reconstruction rings (docs/transients.md, acceptance b2).

Sampled current: linear interpolation between the samples, zero before the first sample and held
at the last value after the last one (the tail check of the response then bounds that value).

No standard waveform parameters are typed here: every waveform is an engineering input of the case
(traceability rule).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

WAVEFORM_KINDS = ("double_exponential", "heidler", "sampled")


def _times(t, delay_s: float, closed: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Times from the onset and the mask of the instants at which the waveform is evaluated: after
    the onset, or from the onset itself (``closed``, the double exponential, whose derivative takes
    its right-limit value I0 (beta - alpha) at t = d)."""
    tt = np.asarray(t, dtype=float) - float(delay_s)
    return tt, (tt >= 0.0) if closed else (tt > 0.0)


@dataclass(frozen=True)
class DoubleExponential:
    i0_a: float
    alpha_per_s: float
    beta_per_s: float
    delay_s: float = 0.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.i0_a) or self.i0_a == 0.0:
            raise ValueError("double exponential: i0_a must be a non-zero finite current")
        if not (0.0 < self.alpha_per_s < self.beta_per_s):
            raise ValueError(f"double exponential: needs beta_per_s > alpha_per_s > 0, got alpha = {self.alpha_per_s:g}, beta = {self.beta_per_s:g} 1/s")
        if self.delay_s < 0.0:
            raise ValueError("delay_s must be >= 0")

    def __call__(self, t) -> np.ndarray:
        tt, on = _times(t, self.delay_s, closed=True)
        out = np.zeros_like(tt)
        out[on] = self.i0_a * (np.exp(-self.alpha_per_s * tt[on]) - np.exp(-self.beta_per_s * tt[on]))
        return out

    def derivative(self, t) -> np.ndarray:
        """di/dt for t >= d, I0 (beta - alpha) at the onset itself (the right limit)."""
        tt, on = _times(t, self.delay_s, closed=True)
        out = np.zeros_like(tt)
        out[on] = self.i0_a * (-self.alpha_per_s * np.exp(-self.alpha_per_s * tt[on]) + self.beta_per_s * np.exp(-self.beta_per_s * tt[on]))
        return out

    def spectrum(self, f) -> np.ndarray:
        """Continuous Fourier transform I(f) in A s (e^{j omega t} convention)."""
        w = 2.0 * np.pi * np.asarray(f, dtype=float)
        return self.i0_a * (1.0 / (self.alpha_per_s + 1j * w) - 1.0 / (self.beta_per_s + 1j * w)) * np.exp(-1j * w * self.delay_s)

    @property
    def crest_time_s(self) -> float:
        return self.delay_s + float(np.log(self.beta_per_s / self.alpha_per_s) / (self.beta_per_s - self.alpha_per_s))

    @property
    def crest_a(self) -> float:
        return float(self(np.array([self.crest_time_s]))[0])

    def summary(self) -> dict:
        return {"kind": "double_exponential", "i0_a": self.i0_a, "alpha_per_s": self.alpha_per_s, "beta_per_s": self.beta_per_s, "delay_s": self.delay_s, "crest_time_s": self.crest_time_s, "crest_a": self.crest_a}


@dataclass(frozen=True)
class Heidler:
    i0_a: float
    tau1_s: float
    tau2_s: float
    n: int
    delay_s: float = 0.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.i0_a) or self.i0_a == 0.0:
            raise ValueError("Heidler: i0_a must be a non-zero finite current")
        if self.tau1_s <= 0.0 or self.tau2_s <= 0.0:
            raise ValueError("Heidler: tau1_s and tau2_s must be > 0")
        if int(self.n) != self.n or self.n < 2:
            raise ValueError(f"Heidler: n must be an integer >= 2, got {self.n!r}")
        if self.delay_s < 0.0:
            raise ValueError("delay_s must be >= 0")
        object.__setattr__(self, "n", int(self.n))

    @property
    def eta(self) -> float:
        return float(np.exp(-(self.tau1_s / self.tau2_s) * (self.n * self.tau2_s / self.tau1_s) ** (1.0 / self.n)))

    def _shape(self, tt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(g, g (1 - g), exp(-t / tau2)) for tt > 0 with g = x^n / (1 + x^n) as the logistic
        function of n ln x; g (1 - g) is formed from two logistic values so neither factor loses
        precision far from x = 1."""
        z = self.n * np.log(tt / self.tau1_s)
        g = expit(z)
        return g, g * expit(-z), np.exp(-tt / self.tau2_s)

    def __call__(self, t) -> np.ndarray:
        tt, on = _times(t, self.delay_s)
        out = np.zeros_like(tt)
        g, _, decay = self._shape(tt[on])
        out[on] = (self.i0_a / self.eta) * g * decay
        return out

    def derivative(self, t) -> np.ndarray:
        """di/dt = (I0 / eta) e^{-t/tau2} [n g (1 - g) / t - g / tau2] with g = x^n / (1 + x^n)
        (d/dt of g is n x^(n-1) / (tau1 (1 + x^n)^2) = n g (1 - g) / t)."""
        tt, on = _times(t, self.delay_s)
        out = np.zeros_like(tt)
        g, g1g, decay = self._shape(tt[on])
        out[on] = (self.i0_a / self.eta) * decay * (self.n * g1g / tt[on] - g / self.tau2_s)
        return out

    def summary(self) -> dict:
        return {"kind": "heidler", "i0_a": self.i0_a, "tau1_s": self.tau1_s, "tau2_s": self.tau2_s, "n": self.n, "delay_s": self.delay_s, "eta": self.eta}


@dataclass(frozen=True, eq=False)
class Sampled:
    time_s: np.ndarray
    current_a: np.ndarray
    file: str = ""

    def __post_init__(self) -> None:
        t = np.asarray(self.time_s, dtype=float).ravel()
        i = np.asarray(self.current_a, dtype=float).ravel()
        if t.size != i.size or t.size < 2:
            raise ValueError(f"sampled current: time_s and current_a need the same length of at least 2, got {t.size} and {i.size}")
        if np.any(np.diff(t) <= 0.0):
            raise ValueError("sampled current: time_s must be strictly increasing")
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(i))):
            raise ValueError("sampled current: time_s and current_a must be finite")
        object.__setattr__(self, "time_s", t)
        object.__setattr__(self, "current_a", i)

    def __call__(self, t) -> np.ndarray:
        return np.interp(np.asarray(t, dtype=float), self.time_s, self.current_a, left=0.0, right=float(self.current_a[-1]))

    def summary(self) -> dict:
        return {
            "kind": "sampled",
            "file": self.file,
            "n_samples": int(self.time_s.size),
            "time_start_s": float(self.time_s[0]),
            "time_end_s": float(self.time_s[-1]),
            "sample_step_min_s": float(np.min(np.diff(self.time_s))),
            "current_max_a": float(np.max(np.abs(self.current_a))),
            "current_last_a": float(self.current_a[-1]),
        }


def waveform_from_spec(spec: dict):
    """Build a waveform from the loader's ``extras["transient"]["source"]`` dict (``kind`` plus the
    parameters of that kind; a sampled source carries ``time_s`` and ``current_a`` arrays)."""
    kind = spec.get("kind")
    if kind not in WAVEFORM_KINDS:
        raise ValueError(f"unknown waveform kind {kind!r}; one of {', '.join(WAVEFORM_KINDS)}")
    delay = float(spec.get("delay_s") or 0.0)
    if kind == "double_exponential":
        return DoubleExponential(float(spec["i0_a"]), float(spec["alpha_per_s"]), float(spec["beta_per_s"]), delay)
    if kind == "heidler":
        return Heidler(float(spec["i0_a"]), float(spec["tau1_s"]), float(spec["tau2_s"]), int(spec["n"]), delay)
    return Sampled(np.asarray(spec["time_s"], dtype=float), np.asarray(spec["current_a"], dtype=float), str(spec.get("file") or ""))
