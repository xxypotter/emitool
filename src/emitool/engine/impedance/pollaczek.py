"""Pollaczek (1926) earth-return impedances for buried and mixed overhead/buried pairs (design 4.2).

With ``m^2 = j omega mu0 / rho`` (``m = 1/p``), conductor depths ``d_i, d_j > 0`` and horizontal
separation ``x``::

    buried-buried:   Z = j (omega mu0 / 2 pi) [ K0(m d) - K0(m D) + 2 J(0, d_i + d_j, x) ]
    overhead-buried: Z = j (omega mu0 / pi) J(h, d, x)
    J(a, b, x) = int_0^inf exp(-a l) exp(-b sqrt(l^2 + m^2)) cos(l x) / (l + sqrt(l^2 + m^2)) dl

where ``d`` is the direct distance (the conductor radius for the self term) and ``D`` the distance
to the image across the surface. At the interface (depths and heights -> 0) all three expressions
reduce to Carson's; for |m d| << 1 the buried form tends to the Carson-Clem closed form. These
relations are the unit tests. Whether the literal convention follows the 1926 paper is not
confirmed against the original text; the numerical cross-checks above are what the implementation
relies on.
"""

from __future__ import annotations

import numpy as np
from scipy.special import kv

from emitool.engine.impedance import carson
from emitool.engine.units import MU0


def _m(frequency_hz: float, rho_ohm_m: float) -> complex:
    omega = 2.0 * np.pi * frequency_hz
    return complex(np.sqrt(1j * omega * MU0 / rho_ohm_m))


def pollaczek_mutual(frequency_hz: float, rho_ohm_m: float, depth_i_m: float, depth_j_m: float, x_m: float) -> complex:
    """Mutual impedance between two buried conductors, Ohm/m."""
    if depth_i_m < 0.0 or depth_j_m < 0.0:
        raise ValueError("depths must be >= 0 (below the surface)")
    m = _m(frequency_hz, rho_ohm_m)
    d = np.hypot(depth_i_m - depth_j_m, x_m)
    d_image = np.hypot(depth_i_m + depth_j_m, x_m)
    if d <= 0.0:
        raise ValueError("coincident conductors: use pollaczek_self with a radius")
    omega = 2.0 * np.pi * frequency_hz
    bessel = kv(0, m * d) - kv(0, m * d_image)
    integral = carson._earth_integral(0.0, depth_i_m + depth_j_m, abs(x_m), frequency_hz, rho_ohm_m)
    return complex(1j * omega * MU0 / (2.0 * np.pi) * (bessel + 2.0 * integral))


def pollaczek_self(frequency_hz: float, rho_ohm_m: float, depth_m: float, radius_m: float, z_int_ohm_per_m: complex = 0j) -> complex:
    """Self impedance of a buried conductor of radius r at depth d, Ohm/m."""
    m = _m(frequency_hz, rho_ohm_m)
    omega = 2.0 * np.pi * frequency_hz
    bessel = kv(0, m * radius_m) - kv(0, m * 2.0 * depth_m) if depth_m > 0 else kv(0, m * radius_m) - kv(0, m * radius_m)
    integral = carson._earth_integral(0.0, 2.0 * depth_m, 0.0, frequency_hz, rho_ohm_m)
    return complex(z_int_ohm_per_m + 1j * omega * MU0 / (2.0 * np.pi) * (bessel + 2.0 * integral))


def mixed_mutual(frequency_hz: float, rho_ohm_m: float, height_m: float, depth_m: float, x_m: float) -> complex:
    """Mutual impedance between an overhead conductor (height h) and a buried one (depth d), Ohm/m."""
    if height_m < 0.0 or depth_m < 0.0:
        raise ValueError("height and depth must be >= 0")
    omega = 2.0 * np.pi * frequency_hz
    integral = carson._earth_integral(height_m, depth_m, abs(x_m), frequency_hz, rho_ohm_m)
    return complex(1j * omega * MU0 / np.pi * integral)


def exact_mutual(frequency_hz: float, rho_ohm_m: float, z_i_m: float, z_j_m: float, x_m: float) -> complex:
    """Dispatch on signed heights: Carson (both overhead), Pollaczek (both buried) or mixed."""
    if z_i_m >= 0.0 and z_j_m >= 0.0:
        return carson.carson_mutual(frequency_hz, rho_ohm_m, z_i_m, z_j_m, x_m)
    if z_i_m <= 0.0 and z_j_m <= 0.0:
        return pollaczek_mutual(frequency_hz, rho_ohm_m, -z_i_m, -z_j_m, x_m)
    h, d = (z_i_m, -z_j_m) if z_i_m > 0.0 else (z_j_m, -z_i_m)
    return mixed_mutual(frequency_hz, rho_ohm_m, h, d, x_m)


def exact_self(frequency_hz: float, rho_ohm_m: float, z_m: float, radius_m: float, z_int_ohm_per_m: complex = 0j) -> complex:
    if z_m > 0.0:
        return carson.carson_self(frequency_hz, rho_ohm_m, z_m, radius_m, z_int_ohm_per_m)
    return pollaczek_self(frequency_hz, rho_ohm_m, -z_m, radius_m, z_int_ohm_per_m)
