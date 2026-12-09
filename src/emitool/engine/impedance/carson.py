"""Carson (1926) earth-return impedance of overhead conductors (design 4.2).

Reference engine: Carson's exact integral, evaluated by adaptive quadrature (no series
coefficient tables are needed, so nothing is transcribed from memory)::

    Z_ij = j (omega mu0 / 2 pi) ln(D'_ij / d_ij) + (j omega mu0 / pi) J(h_i + h_j, x_ij)
    J(a, x) = int_0^inf exp(-a lambda) cos(lambda x) / (lambda + sqrt(lambda^2 + j omega mu0 / rho)) dlambda

with d_ij the direct distance (the conductor radius for the self term), D'_ij the distance to the
ideal image. Low-frequency closed form (modified Carson / Carson-Clem, Kersting, Glover-Sarma)::

    Z_self = R_ac + R_e + j (omega mu0 / 2 pi) ln(D_e / GMR)
    Z_mut  =        R_e + j (omega mu0 / 2 pi) ln(D_e / d)
    R_e = omega mu0 / 8 = pi^2 f 1e-7 Ohm/m,   D_e = 658.37 sqrt(rho / f) m
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.integrate import IntegrationWarning, quad

from emitool.engine.units import MU0


def earth_resistance_ohm_per_m(frequency_hz: float) -> float:
    """R_e = omega mu0 / 8 = pi^2 f 1e-7 (geometry- and soil-independent)."""
    return 2.0 * np.pi * frequency_hz * MU0 / 8.0


def reactance_factor_ohm_per_m(frequency_hz: float) -> float:
    """omega mu0 / (2 pi) = f mu0, the multiplier of every ln() term."""
    return frequency_hz * MU0


def equivalent_depth_m(rho_ohm_m: float, frequency_hz: float) -> float:
    """Modified-Carson equivalent return depth D_e = 658.37 sqrt(rho / f) metres."""
    return 658.37 * np.sqrt(rho_ohm_m / frequency_hz)


def modified_carson_self(frequency_hz: float, rho_ohm_m: float, gmr_m: float, r_ac_ohm_per_m: float = 0.0) -> complex:
    x = reactance_factor_ohm_per_m(frequency_hz) * np.log(equivalent_depth_m(rho_ohm_m, frequency_hz) / gmr_m)
    return complex(r_ac_ohm_per_m + earth_resistance_ohm_per_m(frequency_hz), x)


def modified_carson_mutual(frequency_hz: float, rho_ohm_m: float, d_m) -> complex:
    x = reactance_factor_ohm_per_m(frequency_hz) * np.log(equivalent_depth_m(rho_ohm_m, frequency_hz) / np.asarray(d_m, float))
    out = earth_resistance_ohm_per_m(frequency_hz) + 1j * x
    return complex(out) if np.ndim(out) == 0 else out


# --------------------------------------------------------------------------------------
# Exact integral
# --------------------------------------------------------------------------------------
def _earth_integral(a: float, b: float, x: float, frequency_hz: float, rho_ohm_m: float, rel_tol: float = 1e-9) -> complex:
    """int_0^inf exp(-a l) exp(-b sqrt(l^2 + m^2)) cos(l x) / (l + sqrt(l^2 + m^2)) dl, m^2 = j omega mu0 / rho.

    ``a`` is the overhead height sum, ``b`` the buried depth sum (Pollaczek / mixed cases).

    For ``a + b > 0`` the integrand dies off like exp(-(a + b) l) / (2 l); when that happens within a
    few oscillations of cos(l x) the integral is taken on a finite interval with the cosine inside
    the integrand (adaptive Gauss-Kronrod with breakpoints at the kernel scales). Only a genuinely
    oscillatory tail (interface case ``a + b -> 0`` or very large ``x``) uses the Fourier rule (QAWF),
    which misbehaves when the integrand decays within its first cycle.
    """
    omega = 2.0 * np.pi * frequency_hz
    m2 = 1j * omega * MU0 / rho_ohm_m
    m_abs = float(np.sqrt(abs(m2)))

    def g(lam: float) -> complex:
        s = np.sqrt(lam * lam + m2)
        return np.exp(-a * lam - b * s) / (lam + s)

    decay = a + b
    if decay <= 0.0 and x <= 0.0:
        raise ValueError("earth-return integral diverges for coincident conductors at the interface")
    if decay > 0.0:
        lam_max = 40.0 / decay  # exp(-40) relative truncation
        n_osc = x * lam_max / (2.0 * np.pi)
        if n_osc <= 60.0:
            pts = sorted({p for p in (m_abs, 10.0 * m_abs, 1.0 / decay, 10.0 / decay) if 0.0 < p < lam_max})
            kw = dict(points=pts, limit=2000, epsabs=1e-13, epsrel=rel_tol)
            re, _ = quad(lambda lam: (g(lam) * np.cos(lam * x)).real, 0.0, lam_max, **kw)
            im, _ = quad(lambda lam: (g(lam) * np.cos(lam * x)).imag, 0.0, lam_max, **kw)
            return complex(re, im)
    kw = dict(limit=500, limlst=500, epsabs=1e-13, epsrel=rel_tol)
    with warnings.catch_warnings():
        # QAWF reports "bad integrand behaviour within a cycle" for the 1/(2 l) tail even when the
        # extrapolated result is converged (checked against Carson at the interface in the tests).
        warnings.simplefilter("ignore", IntegrationWarning)
        re, _ = quad(lambda lam: g(lam).real, 0.0, np.inf, weight="cos", wvar=x, **kw)
        im, _ = quad(lambda lam: g(lam).imag, 0.0, np.inf, weight="cos", wvar=x, **kw)
    return complex(re, im)


def carson_correction(frequency_hz: float, rho_ohm_m: float, h_sum_m: float, x_m: float) -> complex:
    """(j omega mu0 / pi) J(h_i + h_j, x): the finite-conductivity earth correction, Ohm/m."""
    if h_sum_m < 0.0:
        raise ValueError("Carson's overhead integral needs h_i + h_j >= 0 (use Pollaczek for buried conductors)")
    omega = 2.0 * np.pi * frequency_hz
    return 1j * omega * MU0 / np.pi * _earth_integral(h_sum_m, 0.0, abs(x_m), frequency_hz, rho_ohm_m)


def carson_self(frequency_hz: float, rho_ohm_m: float, h_m: float, radius_m: float, z_int_ohm_per_m: complex = 0j) -> complex:
    """Exact Carson self impedance of an overhead conductor at height h (h > 0), Ohm/m."""
    if h_m <= 0.0:
        raise ValueError("overhead self impedance needs h > 0")
    ideal = 1j * reactance_factor_ohm_per_m(frequency_hz) * np.log(2.0 * h_m / radius_m)
    return complex(z_int_ohm_per_m + ideal + carson_correction(frequency_hz, rho_ohm_m, 2.0 * h_m, 0.0))


def carson_mutual(frequency_hz: float, rho_ohm_m: float, h_i_m: float, h_j_m: float, x_m: float) -> complex:
    """Exact Carson mutual impedance between overhead conductors (h_i, h_j >= 0), Ohm/m."""
    d = np.hypot(h_i_m - h_j_m, x_m)
    d_image = np.hypot(h_i_m + h_j_m, x_m)
    ideal = 1j * reactance_factor_ohm_per_m(frequency_hz) * np.log(d_image / d)
    return complex(ideal + carson_correction(frequency_hz, rho_ohm_m, h_i_m + h_j_m, x_m))
