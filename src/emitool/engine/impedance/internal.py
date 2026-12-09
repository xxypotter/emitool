"""Conductor internal impedance with skin effect (design 4.2).

Solid round conductor (exact)::

    Z_int = (m / (2 pi r sigma)) I0(m r) / I1(m r),   m = (1 + j) / delta,   delta = sqrt(2 / (omega mu sigma))

Tubular conductor (Schelkunoff 1934), inner radius a, outer radius b, with the return current on
the outer side (the pipeline case) or the inner side::

    Z_outer = (m / (2 pi b sigma)) [I0(mb) K1(ma) + K0(mb) I1(ma)] / [I1(mb) K1(ma) - I1(ma) K1(mb)]
    Z_inner = (m / (2 pi a sigma)) [I0(ma) K1(mb) + K0(ma) I1(mb)] / [I1(mb) K1(ma) - I1(ma) K1(mb)]

Exponentially scaled Bessel functions (``ive``, ``kve``) are used so that the ratios stay finite
at large |m r|; the exponential factors are combined analytically. Limits: Z -> R_dc as f -> 0 with
L_int -> mu/(8 pi) (solid), and Z -> (1 + j) / (2 pi r sigma delta) as f -> inf.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ive, kve

from emitool.engine.units import MU0


def skin_depth_m(frequency_hz: float, sigma_s_per_m: float, mu_r: float = 1.0) -> float:
    omega = 2.0 * np.pi * frequency_hz
    return float(np.sqrt(2.0 / (omega * MU0 * mu_r * sigma_s_per_m)))


def _m(frequency_hz: float, sigma_s_per_m: float, mu_r: float) -> complex:
    return (1.0 + 1.0j) / skin_depth_m(frequency_hz, sigma_s_per_m, mu_r)


def dc_resistance_solid(radius_m: float, sigma_s_per_m: float) -> float:
    return 1.0 / (sigma_s_per_m * np.pi * radius_m**2)


def dc_resistance_tubular(inner_radius_m: float, outer_radius_m: float, sigma_s_per_m: float) -> float:
    return 1.0 / (sigma_s_per_m * np.pi * (outer_radius_m**2 - inner_radius_m**2))


def solid_round(radius_m: float, sigma_s_per_m: float, mu_r: float, frequency_hz: float) -> complex:
    """Exact Bessel internal impedance of a solid round conductor, Ohm/m."""
    r_dc = dc_resistance_solid(radius_m, sigma_s_per_m)
    if frequency_hz <= 0.0:
        return complex(r_dc)
    m = _m(frequency_hz, sigma_s_per_m, mu_r)
    z = m * radius_m
    if abs(z) < 1e-4:  # series: R_dc (1 + (m r)^2 / 8) = R_dc + j omega mu / (8 pi)
        return r_dc * (1.0 + z * z / 8.0)
    return (m / (2.0 * np.pi * radius_m * sigma_s_per_m)) * ive(0, z) / ive(1, z)


def surface_impedance_asymptote(radius_m: float, sigma_s_per_m: float, mu_r: float, frequency_hz: float) -> complex:
    """High-frequency limit (1 + j) / (2 pi r sigma delta), Ohm/m."""
    delta = skin_depth_m(frequency_hz, sigma_s_per_m, mu_r)
    return (1.0 + 1.0j) / (2.0 * np.pi * radius_m * sigma_s_per_m * delta)


def pipe_thin_skin(outer_diameter_m: float, sigma_s_per_m: float, mu_r: float, frequency_hz: float) -> complex:
    """Design 4.3.1: Z_int ~= (1 / (pi D)) sqrt(j omega mu / sigma) for a thick-walled steel pipe."""
    omega = 2.0 * np.pi * frequency_hz
    return np.sqrt(1j * omega * MU0 * mu_r / sigma_s_per_m) / (np.pi * outer_diameter_m)


def tubular(
    inner_radius_m: float,
    outer_radius_m: float,
    sigma_s_per_m: float,
    mu_r: float,
    frequency_hz: float,
    return_side: str = "outer",
) -> complex:
    """Schelkunoff tubular-conductor internal impedance, Ohm/m (see module docstring)."""
    a, b = float(inner_radius_m), float(outer_radius_m)
    if not 0.0 <= a < b:
        raise ValueError("need 0 <= inner_radius < outer_radius")
    if frequency_hz <= 0.0:
        return complex(dc_resistance_tubular(a, b, sigma_s_per_m))
    if a == 0.0:
        return solid_round(b, sigma_s_per_m, mu_r, frequency_hz)
    m = _m(frequency_hz, sigma_s_per_m, mu_r)
    za, zb = m * a, m * b
    i0a, i1a, k0a, k1a = ive(0, za), ive(1, za), kve(0, za), kve(1, za)
    i0b, i1b, k0b, k1b = ive(0, zb), ive(1, zb), kve(0, zb), kve(1, zb)
    # I_n(z) = ive_n(z) e^{Re z};  K_n(z) = kve_n(z) e^{-z}.  Common factor e^{Re zb - za} removed;
    # the remaining relative factor is eps = exp(-(b - a)(m + Re m)), |eps| < 1.
    eps = np.exp(-(b - a) * (m + m.real))
    den = i1b * k1a - i1a * k1b * eps
    if return_side == "outer":
        num = i0b * k1a + k0b * i1a * eps
        return complex((m / (2.0 * np.pi * b * sigma_s_per_m)) * num / den)
    if return_side == "inner":
        num = i0a * k1b * eps + k0a * i1b
        return complex((m / (2.0 * np.pi * a * sigma_s_per_m)) * num / den)
    raise ValueError("return_side must be 'outer' or 'inner'")
