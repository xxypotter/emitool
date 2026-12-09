"""Criteria evaluation against user-confirmed limits (design 4.3.5, 4.4(a)).

Limits are case data (NACE/AMPP SP0177 steady-state touch, coating stress and structural limits
under fault) and are never defaulted here. IEEE Std 80 tolerable voltages are computed from the
published body model::

    I_B = k / sqrt(t_s),  k = 0.116 (50 kg) or 0.157 (70 kg)
    E_touch = (1000 + 1.5 Cs rho_s) I_B,   E_step = (1000 + 6 Cs rho_s) I_B
    Cs = 1 - 0.09 (1 - rho / rho_s) / (2 h_s + 0.09)   (Cs = 1 and rho_s = rho without a surface layer)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BODY_K = {50: 0.116, 70: 0.157}
BODY_RESISTANCE_OHM = 1000.0


def ieee80_cs(rho: float, rho_s: float | None, h_s: float | None) -> float:
    if rho_s is None or h_s is None:
        return 1.0
    return 1.0 - 0.09 * (1.0 - rho / rho_s) / (2.0 * h_s + 0.09)


def ieee80_body_current_a(t_s: float, body_mass_kg: int = 70) -> float:
    if t_s <= 0.0:
        raise ValueError("shock duration must be > 0")
    return BODY_K[int(body_mass_kg)] / np.sqrt(t_s)


def _surface(rho: float | None, rho_s: float | None, h_s: float | None) -> tuple[float, float]:
    if rho_s is None or h_s is None:
        if rho is None:
            raise ValueError("need the soil resistivity (or a surface layer) for the foot resistance term")
        return 1.0, float(rho)
    return ieee80_cs(float(rho), rho_s, h_s), float(rho_s)


def ieee80_touch_limit_v(t_s: float, body_mass_kg: int = 70, rho: float | None = None, rho_s: float | None = None, h_s: float | None = None) -> float:
    cs, rs = _surface(rho, rho_s, h_s)
    return (BODY_RESISTANCE_OHM + 1.5 * cs * rs) * ieee80_body_current_a(t_s, body_mass_kg)


def ieee80_step_limit_v(t_s: float, body_mass_kg: int = 70, rho: float | None = None, rho_s: float | None = None, h_s: float | None = None) -> float:
    cs, rs = _surface(rho, rho_s, h_s)
    return (BODY_RESISTANCE_OHM + 6.0 * cs * rs) * ieee80_body_current_a(t_s, body_mass_kg)


@dataclass(frozen=True)
class CriterionResult:
    name: str
    value: float
    limit: float
    passed: bool
    note: str = ""

    @property
    def margin_pct(self) -> float:
        return 100.0 * (self.value / self.limit - 1.0)

    def as_dict(self) -> dict:
        return {"name": self.name, "value": self.value, "limit": self.limit, "passed": self.passed, "margin_pct": self.margin_pct, "note": self.note}


def lef_assessment(
    mode: str,
    v_max: float,
    limits: dict[str, float | None],
    t_s: float | None = None,
    body_mass_kg: int = 70,
    rho: float | None = None,
    rho_s: float | None = None,
    h_s: float | None = None,
) -> list[CriterionResult]:
    """Map the LEF result (peak pipe potential to remote earth) onto the applicable limits.

    Steady state: the pipe potential is compared with the steady-state touch limit. Fault: with the
    coating-stress and structural limits, and, when a clearing time is given, with the IEEE 80
    tolerable touch voltage (the pipe potential is taken as the touch voltage at an exposed
    appurtenance, a conservative convention that ignores the appurtenance's own grounding).
    """
    values: dict[str, float] = {}
    lim: dict[str, float] = {}
    notes: dict[str, str] = {}
    if mode == "steady_state":
        if limits.get("steady_state_touch_v") is not None:
            values["steady_state_touch_v"] = v_max
            lim["steady_state_touch_v"] = float(limits["steady_state_touch_v"])
    else:
        for key in ("fault_coating_stress_v", "fault_structural_v"):
            if limits.get(key) is not None:
                values[key] = v_max
                lim[key] = float(limits[key])
        if t_s is not None:
            values["fault_touch_v_ieee80"] = v_max
            lim["fault_touch_v_ieee80"] = ieee80_touch_limit_v(t_s, body_mass_kg, rho, rho_s, h_s)
            cs = ieee80_cs(rho, rho_s, h_s) if rho is not None else 1.0
            notes["fault_touch_v_ieee80"] = f"IEEE 80 touch limit, t_s={t_s:g} s, {body_mass_kg} kg, Cs={cs:.3f}; pipe potential taken as touch voltage"
    return evaluate(values, lim, notes)


def grounding_assessment(
    touch_max_v: float | None,
    step_max_v: float | None,
    t_s: float,
    body_mass_kg: int = 70,
    rho: float | None = None,
    rho_s: float | None = None,
    h_s: float | None = None,
) -> list[CriterionResult]:
    """Maximum touch and step voltages of a grounding solution against the IEEE 80 tolerable limits."""
    values: dict[str, float] = {}
    lim: dict[str, float] = {}
    notes: dict[str, str] = {}
    cs = ieee80_cs(rho, rho_s, h_s) if rho is not None else 1.0
    tag = f"IEEE 80, t_s={t_s:g} s, {body_mass_kg} kg, Cs={cs:.3f}"
    if touch_max_v is not None:
        values["touch_v_ieee80"] = float(touch_max_v)
        lim["touch_v_ieee80"] = ieee80_touch_limit_v(t_s, body_mass_kg, rho, rho_s, h_s)
        notes["touch_v_ieee80"] = tag
    if step_max_v is not None:
        values["step_v_ieee80"] = float(step_max_v)
        lim["step_v_ieee80"] = ieee80_step_limit_v(t_s, body_mass_kg, rho, rho_s, h_s)
        notes["step_v_ieee80"] = tag
    return evaluate(values, lim, notes)


def evaluate(values: dict[str, float], limits: dict[str, float], notes: dict[str, str] | None = None) -> list[CriterionResult]:
    """Compare each value with its limit (pass when value <= limit); limits without a value are skipped."""
    notes = notes or {}
    out = []
    for name, limit in limits.items():
        if limit is None or name not in values or values[name] is None:
            continue
        v = float(values[name])
        out.append(CriterionResult(name, v, float(limit), v <= float(limit), notes.get(name, "")))
    return out
