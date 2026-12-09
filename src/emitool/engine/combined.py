"""Combined fault case: inductive LEF plus conductive earth potential by superposition
(design Section 7, Phase 4).

The faulted structure's ground electrodes inject the earth-return portion of the fault current
(the ladder's footing current when the shield model is ``fault_ladder``, the case injections, or
``split_factor x total_fault_a``). The earth potential they produce along the pipe route, at pipe
depth and at grade, is a phasor in the frame of the fault current, the frame of the inductive
source (angle 0 for a given fault current, the solved angle with a source model). Coating stress
is ``|V_pipe - phi_earth(depth)|`` and the appurtenance touch voltage
``|V_pipe - phi_earth(grade)|``.

Limits of the superposition: the pipe does not collect current conductively and does not perturb
the electrode's field, and the earth potential uses the LF equipotential grounding solve.
``engine.coupled`` (Phase 9b item C, ``analysis.coupling = "coupled"``, the documented default)
removes these limits; the superposition is reported beside it as the comparison value and runs
alone with ``coupling = "superposition"``.

Appurtenances (``[[appurtenances]]``, ``mitigation.Appurtenance``) enter the superposition as
discrete grounds of their total resistance and report ``touch = |V_pipe(x) - phi_footing(grade)|``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from emitool.engine.grounding import mom
from emitool.engine.lines import lef
from emitool.engine.lines import mitigation as mit
from emitool.engine.lines.lef import SHIELD_KINDS, LefResult

ELECTRODE_KINDS = ("ground_electrode", "mitigation")


@dataclass(frozen=True, eq=False)
class AppurtenanceResult:
    """Touch comparison at one appurtenance: ``v_app_v`` the potential of its touchable metal
    (the pipe node potential at its chainage), ``i_app_a`` the current into its ground,
    ``v_electrode_v`` the electrode potential ``V_app - R I_app`` when it has an electrode in the
    field (``None`` for a lumped ground or an ungrounded appurtenance), ``touch_v`` =
    |V_app - phi(grade at x)|, ``touch_superposed_v`` the same quantity from the superposition."""

    name: str
    chainage_m: float
    v_app_v: complex
    i_app_a: complex
    touch_v: float
    touch_superposed_v: float
    phi_grade_v: complex
    resistance_ohm: float | None = None
    electrode_resistance_ohm: float | None = None
    v_electrode_v: complex | None = None
    ground: str = "none"  # none | lumped | electrode

    def summary(self) -> dict:
        return {
            "name": self.name,
            "chainage_m": self.chainage_m,
            "ground": self.ground,
            "resistance_ohm": self.resistance_ohm,
            "electrode_resistance_ohm": self.electrode_resistance_ohm,
            "v_app_v": float(abs(self.v_app_v)),
            "v_app_angle_deg": float(np.degrees(np.angle(self.v_app_v))),
            "i_app_a": float(abs(self.i_app_a)),
            "v_electrode_v": None if self.v_electrode_v is None else float(abs(self.v_electrode_v)),
            "phi_grade_v": float(abs(self.phi_grade_v)),
            "touch_v": self.touch_v,
            "touch_superposed_v": self.touch_superposed_v,
        }


def appurtenance_grounds(apps) -> list[tuple[float, float]]:
    """(chainage, R_ohm) of the grounded appurtenances for the inductive network."""
    return [(float(a.chainage_m), float(a.total_resistance_ohm)) for a in apps if a.total_resistance_ohm is not None]


@dataclass(frozen=True, eq=False)
class CombinedResult:
    lef: LefResult
    grounding: mom.GroundingSolution  # solved for 1 A, scaled by earth_current_a
    earth_current_a: complex
    earth_potential_v: np.ndarray  # at pipe depth along the profile (complex)
    surface_potential_v: np.ndarray  # at grade above the pipe (complex)
    coating_stress_v: np.ndarray
    touch_v: np.ndarray
    nearest_chainage_m: float
    notes: list[str] = field(default_factory=list)
    appurtenances: list[AppurtenanceResult] = field(default_factory=list)

    @property
    def coupling(self) -> str:
        return "superposition"

    @property
    def touch_appurtenance_max_v(self) -> float | None:
        return max((a.touch_v for a in self.appurtenances), default=None)

    @property
    def profile_x_m(self) -> np.ndarray:
        return self.lef.profile_x_m

    @property
    def gpr_v(self) -> float:
        return float(abs(self.earth_current_a) * self.grounding.gpr_v)

    @property
    def coating_stress_max_v(self) -> float:
        return float(np.max(self.coating_stress_v))

    @property
    def coating_stress_max_chainage_m(self) -> float:
        return float(self.profile_x_m[int(np.argmax(self.coating_stress_v))])

    @property
    def touch_max_v(self) -> float:
        return float(np.max(self.touch_v))

    def summary(self) -> dict:
        g = self.grounding.summary()
        g["gpr_v"] = self.gpr_v
        g["injection_a"] = float(abs(self.earth_current_a))
        return {
            "coupling": self.coupling,
            "inductive": self.lef.summary(),
            "grounding": g,
            "earth_current_a": float(abs(self.earth_current_a)),
            "earth_current_angle_deg": float(np.degrees(np.angle(self.earth_current_a))),
            "coating_stress_max_v": self.coating_stress_max_v,
            "coating_stress_max_chainage_m": self.coating_stress_max_chainage_m,
            "touch_max_v": self.touch_max_v,
            "touch_appurtenance_max_v": self.touch_appurtenance_max_v,
            "earth_potential_max_v": float(np.max(np.abs(self.earth_potential_v))),
            "nearest_chainage_m": self.nearest_chainage_m,
            "appurtenances": [a.summary() for a in self.appurtenances],
            "notes": list(self.notes),
        }


def case_parts(eng):
    """(pipe, energized conductors, electrode conductors, appurtenances, line rho, observation
    spacing) of a ``fault_combined`` engine case, with the checks both coupling modes share."""
    pipe = next(c for c in eng.conductors if c.kind == "pipe")
    energized = [c for c in eng.conductors if c.kind in ("phase", *SHIELD_KINDS)]
    electrodes = [c for c in eng.conductors if c.kind in ELECTRODE_KINDS]
    if not electrodes:
        raise ValueError("fault_combined needs at least one ground_electrode conductor (the faulted structure)")
    energization = eng.energization
    if energization is None or energization.mode != "fault" or energization.fault is None:
        raise ValueError("fault_combined needs energization.mode='fault' with a fault block")
    apps = list(eng.extras.get("appurtenances", ()) or ())
    mit.check_appurtenances(apps, pipe.geometry.length_m)
    rho_line = eng.extras.get("line_rho_ohm_m") or float(eng.soil.rho[0])
    spacing = next((o.spacing_m for o in eng.observations if o.along == pipe.name), None)
    return pipe, energized, electrodes, apps, rho_line, spacing


def run_lef(eng, pipe, energized, rho_line, spacing, apps):
    """The inductive LEF solve of the combined case (mitigation elements and appurtenance grounds included)."""
    return lef.run_inductive_lef(
        pipe,
        energized,
        rho_line,
        eng.energization,
        list(eng.terminations),
        shield_model=eng.extras.get("shield_model") or "given",
        earth_model=eng.extras["earth_return"],
        internal_model=eng.extras["internal_impedance"],
        max_separation_change_m=eng.extras["row_sectioning"]["max_separation_change_m"],
        min_segment_m=eng.extras["row_sectioning"]["min_segment_m"],
        observation_spacing_m=spacing,
        max_gamma_length=eng.extras["max_gamma_length"],
        fault_ladder_spec=eng.extras.get("fault_ladder"),
        mitigation=eng.extras.get("mitigation", ()),
        extra_grounds=appurtenance_grounds(apps),
    )


def earth_current(eng, res, injections, earth_current_scale: float, notes: list[str]) -> complex:
    """The conductive injection: the ladder's footing current, the case injections, or the fault
    current times the split factor (same phasor frame as the inductive part)."""
    energization = eng.energization
    if res.fault_ladder is not None:
        i_earth = complex(res.fault_ladder.footing_current)
        notes.append(f"earth current = current into the faulted footing from the ladder solve: {abs(i_earth):g} A (split factor {res.fault_ladder.split_factor:.3f})")
    elif injections:
        i_earth = complex(sum(i["current"] for i in injections))
        notes.append(f"earth current from [[energization.injections]]: {abs(i_earth):g} A")
    else:
        f = energization.fault
        i_earth = f.total_fault_a * f.split_factor * np.exp(1j * np.radians(f.angle_deg))
        notes.append(f"earth current = total fault {f.total_fault_a:g} A x split factor {f.split_factor:g} = {abs(i_earth):g} A into the ground electrodes")
    i_earth *= earth_current_scale
    if earth_current_scale != 1.0:
        notes.append(f"earth current scaled by {earth_current_scale:g}")
    return i_earth


def _interp_phasor(x: np.ndarray, y: np.ndarray, xq: float) -> complex:
    """Linear interpolation of the phasor profile ``y`` (over the increasing chainages ``x``) at
    ``xq``, real and imaginary parts separately; ``xq`` is clipped to the profile range."""
    y = np.asarray(y, dtype=complex)
    return complex(np.interp(xq, x, y.real) + 1j * np.interp(xq, x, y.imag))


def superposed_appurtenances(apps, x: np.ndarray, v_pipe: np.ndarray, phi_grade: np.ndarray) -> list[AppurtenanceResult]:
    """Appurtenance rows of the superposition, evaluated at the chainage: the pipe potential and
    the footing's grade potential interpolated linearly between the profile points (real and
    imaginary parts), the current into the lumped total ground, touch ``|V - phi(grade)|``. The
    coupled solve evaluates its touch value exactly at the chainage, so both columns of the
    appurtenance table refer to the same place."""
    out = []
    for a in apps:
        xq = float(a.chainage_m)
        v = _interp_phasor(x, v_pipe, xq)
        phi = _interp_phasor(x, phi_grade, xq)
        r_tot = a.total_resistance_ohm
        i_app = 0j if r_tot is None else v / r_tot
        ground = "electrode" if a.electrode is not None else ("lumped" if a.resistance_ohm is not None else "none")
        v_e = None if a.electrode is None else v - float(a.resistance_ohm or 0.0) * i_app
        touch = float(abs(v - phi))
        out.append(AppurtenanceResult(a.name, xq, v, complex(i_app), touch, touch, phi, a.resistance_ohm, a.electrode_resistance_ohm, v_e, ground))
    return out


def combined_fault(eng, inductive_scale: float = 1.0, earth_current_scale: float = 1.0) -> CombinedResult:
    """Run the inductive LEF solve and the grounding solve of ``eng`` and superpose them."""
    pipe, energized, electrodes, apps, rho_line, spacing = case_parts(eng)
    res = run_lef(eng, pipe, energized, rho_line, spacing, apps)
    notes = list(res.notes)
    if inductive_scale != 1.0:
        res = replace(res, profile_v=res.profile_v * inductive_scale, profile_i=res.profile_i * inductive_scale, profile_e=res.profile_e * inductive_scale)
        notes.append(f"inductive part scaled by {inductive_scale:g}")

    i_earth = earth_current(eng, res, eng.extras.get("injections") or [], earth_current_scale, notes)

    el = [mom.Electrode(c.name, c.geometry, c.radius_m, c.material.sigma_c_s_per_m, c.material.mu_r) for c in electrodes]
    ground = mom.solve_grounding(el, eng.soil, injection_a=1.0, max_segment_m=eng.extras["max_segment_m"], n_gauss=eng.extras["gauss_points"], junction_tol_m=eng.extras.get("junction_tol_m", 0.0), connect_crossings=eng.extras.get("connect_crossings", True))
    xyz = res.profile_xyz_m
    phi_depth = ground.surface_potential(xyz) * i_earth
    at_grade = xyz.copy()
    at_grade[:, 2] = 0.0
    phi_grade = ground.surface_potential(at_grade) * i_earth
    coating = np.abs(res.profile_v - phi_depth)
    touch = np.abs(res.profile_v - phi_grade)
    centroid = np.mean(ground.segmentation.mid, axis=0)
    nearest = float(res.profile_x_m[int(np.argmin(np.linalg.norm(xyz[:, :2] - centroid[None, :2], axis=1)))])
    notes.append("superposition: pipe does not collect current conductively; earth potential from the LF equipotential solve of the electrodes")
    app_rows = superposed_appurtenances(apps, res.profile_x_m, res.profile_v, phi_grade)
    if app_rows:
        notes.append(f"{len(app_rows)} appurtenance(s): grounded ones are discrete grounds of their total resistance; touch = |V_pipe(x) - phi_footing(grade)|")
    return CombinedResult(res, ground, i_earth, phi_depth, phi_grade, coating, touch, nearest, notes, app_rows)


__all__ = ["AppurtenanceResult", "CombinedResult", "combined_fault", "ELECTRODE_KINDS", "appurtenance_grounds", "case_parts", "earth_current", "run_lef"]
