"""AC corrosion current density at a coating holiday (Phase 8).

A circular holiday of diameter ``d`` in soil of resistivity ``rho`` has the spread resistance of a
disc electrode, ``R_s = rho / (2 d)`` (a disc of radius ``a`` has ``R = rho / (4 a)``). With the
pipe at ``V_ac`` to remote earth the current through the holiday is ``I = V_ac / R_s`` and the
current density over the holiday area ``A = pi d^2 / 4`` is::

    i_ac = 8 V_ac / (pi rho d),    d = sqrt(4 A / pi)

the expression of AMPP SP21424 (formerly NACE SP21424), ISO 18086 and EN 15280. The holiday area
and the acceptance thresholds (the standards discuss 30 A/m2 and 100 A/m2 together with the
pipe-to-earth voltage and the cathodic-protection current density) are case data; nothing is
defaulted here. The assessment takes the steady-state pipe potential profile from the LEF engine
and the soil resistivity at pipe depth.
"""

from __future__ import annotations

import numpy as np

from emitool.engine.criteria.limits import CriterionResult, evaluate


def holiday_diameter_m(area_m2) -> np.ndarray:
    """Equivalent circular diameter of a holiday of area ``area_m2``."""
    a = np.asarray(area_m2, dtype=float)
    if np.any(a <= 0.0):
        raise ValueError("holiday area must be > 0")
    return np.sqrt(4.0 * a / np.pi)


def disc_spread_resistance_ohm(rho_ohm_m: float, diameter_m) -> np.ndarray:
    """Spread resistance of a disc of diameter ``d`` on a half-space: rho / (2 d)."""
    d = np.asarray(diameter_m, dtype=float)
    return rho_ohm_m / (2.0 * d)


def ac_current_density_a_per_m2(v_ac, rho_ohm_m, area_m2) -> np.ndarray:
    """``8 V / (pi rho d)`` for the pipe-to-earth AC voltage ``v_ac`` (magnitude, V)."""
    v = np.abs(np.asarray(v_ac, dtype=float))
    rho = np.asarray(rho_ohm_m, dtype=float)
    if np.any(rho <= 0.0):
        raise ValueError("soil resistivity must be > 0")
    d = holiday_diameter_m(area_m2)
    return 8.0 * v / (np.pi * rho * d)


def ac_corrosion_assessment(
    chainage_m,
    v_ac,
    rho_ohm_m,
    holiday_area_m2: float,
    current_density_limit_a_per_m2: float | None,
    voltage_limit_v: float | None = None,
    rho_source: str = "case soil model",
) -> tuple[np.ndarray, list[CriterionResult]]:
    """Current-density profile along the pipe and the criteria rows (density and, if given, voltage)."""
    x = np.asarray(chainage_m, dtype=float)
    j = ac_current_density_a_per_m2(v_ac, rho_ohm_m, holiday_area_m2)
    if j.shape != x.shape:
        j = np.broadcast_to(j, x.shape)
    k = int(np.argmax(j))
    values: dict[str, float] = {}
    limits: dict[str, float] = {}
    notes: dict[str, str] = {}
    d_mm = 1e3 * float(holiday_diameter_m(holiday_area_m2))
    if current_density_limit_a_per_m2 is not None:
        values["ac_corrosion_current_density_a_per_m2"] = float(j[k])
        limits["ac_corrosion_current_density_a_per_m2"] = float(current_density_limit_a_per_m2)
        notes["ac_corrosion_current_density_a_per_m2"] = f"i_ac = 8 V / (pi rho d), holiday {1e4 * holiday_area_m2:g} cm2 (d = {d_mm:.2f} mm), rho from {rho_source}, peak at chainage {x[k]:.1f} m"
    if voltage_limit_v is not None:
        vabs = np.abs(np.asarray(v_ac, dtype=float))
        kv = int(np.argmax(vabs))
        values["ac_corrosion_pipe_voltage_v"] = float(vabs[kv])
        limits["ac_corrosion_pipe_voltage_v"] = float(voltage_limit_v)
        notes["ac_corrosion_pipe_voltage_v"] = f"steady-state pipe-to-earth voltage, peak at chainage {x[kv]:.1f} m"
    return np.asarray(j, dtype=float), evaluate(values, limits, notes)
