"""Unit helpers: SI internally, imperial at the reporting boundary (design Section 4 conventions).

Only exact conversion constants are defined here. A ``pint`` registry is exposed lazily for
the reporting layer; the engine itself never depends on it.
"""

from __future__ import annotations

import math
from functools import lru_cache

M_PER_IN = 0.0254  # exact
M_PER_FT = 0.3048  # exact
M_PER_MILE = 1609.344  # exact
M_PER_KM = 1000.0

MU0 = 4.0e-7 * math.pi  # H/m, classical value used by the Carson / Deri formulations
EPS0 = 8.8541878128e-12  # F/m


def ft_to_m(x: float) -> float:
    return x * M_PER_FT


def m_to_ft(x: float) -> float:
    return x / M_PER_FT


def in_to_m(x: float) -> float:
    return x * M_PER_IN


def m_to_in(x: float) -> float:
    return x / M_PER_IN


def mile_to_m(x: float) -> float:
    return x * M_PER_MILE


def m_to_mile(x: float) -> float:
    return x / M_PER_MILE


def ohm_per_m_to_ohm_per_mile(z: complex) -> complex:
    return z * M_PER_MILE


def ohm_per_mile_to_ohm_per_m(z: complex) -> complex:
    return z / M_PER_MILE


def ohm_per_m_to_ohm_per_km(z: complex) -> complex:
    return z * M_PER_KM


def ohm_m_to_ohm_cm(rho: float) -> float:
    return rho * 100.0


def ohm_cm_to_ohm_m(rho: float) -> float:
    return rho / 100.0


def ohm_m_to_ohm_ft(rho: float) -> float:
    return rho / M_PER_FT


def ohm_ft_to_ohm_m(rho: float) -> float:
    return rho * M_PER_FT


@lru_cache(maxsize=1)
def registry():
    """Return a shared ``pint.UnitRegistry`` (imported lazily; reporting layer only)."""
    import pint

    return pint.UnitRegistry()


def to_si(value: float, unit: str) -> float:
    """Convert ``value`` expressed in ``unit`` (pint syntax) to SI base units."""
    q = registry().Quantity(value, unit)
    return float(q.to_base_units().magnitude)
