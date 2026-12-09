"""Literature-anchored transient asserts awaiting transcription (non-strict xfail).

The published transient GPR curves of Grcev and co-workers are the natural benchmark of the
Phase 9d frequency-domain transient solver. Their values must be read from the papers by hand
(the figures are plots, so a tolerance of several percent is expected); each placeholder names what
to transcribe. Once filled, the test moves to tests/benchmark.

Sources
-------
* L. Grcev and F. Dawalibi, "An electromagnetic model for transients in grounding systems",
  IEEE Trans. Power Delivery 5(4), pp. 1773-1781, 1990: transient GPR of a vertical rod for a
  double-exponential current (the figure with the current and the GPR against time; rod length
  and radius, soil, I0, alpha and beta, crest GPR and its time, to transcribe).
* L. Grcev, "Impulse efficiency of ground electrodes", IEEE Trans. Power Delivery 24(1), 2009:
  impulse coefficient A = Z_imp / R_LF of one electrode for one of the paper's currents (the
  electrode, soil, current parameters and A, to transcribe).
* L. Grcev, "Computer analysis of transient voltages in large grounding systems", IEEE Trans.
  Power Delivery 11(2), 1996: transient GPR crest of the 60 m x 60 m grid with 10 m meshes in
  1000 ohm m soil for the paper's current (depth, radius, injection point, current parameters,
  crest GPR, to transcribe).
"""

from __future__ import annotations

import numpy as np
import pytest

from emitool.engine.fullwave import kernels as fwk
from emitool.engine.fullwave import solve as fws
from emitool.engine.geometry import Polyline
from emitool.engine.grounding import mom
from emitool.engine.transient import response as tr
from emitool.engine.transient import waveforms as wf

COPPER = {"sigma_s_per_m": 5.8e7, "mu_r": 1.0}

# Grcev and Dawalibi 1990: transient GPR crest of a vertical rod for their double-exponential current.
GRCEV_DAWALIBI_1990_ROD_TRANSIENT = {
    "figure": None,  # transcribe the figure number
    "rho_ohm_m": None,
    "eps_r": None,
    "rod_length_m": None,
    "rod_radius_m": None,
    "i0_a": None,
    "alpha_per_s": None,
    "beta_per_s": None,
    "gpr_crest_v": None,
    "gpr_crest_time_s": None,
}

# Grcev 2009: impulse coefficient of one electrode for one current of the paper.
GRCEV_2009_IMPULSE_COEFFICIENT = {
    "figure": None,
    "rho_ohm_m": None,
    "eps_r": None,
    "electrode": None,  # "rod" or "wire"; the geometry fields below
    "length_m": None,
    "radius_m": None,
    "depth_m": None,  # wire only; a rod is driven from grade
    "current_kind": None,  # "double_exponential" or "heidler"
    "current": None,  # the parameters of the current as a dict for waveform_from_spec (i0_a, ...)
    "impulse_coefficient": None,
}

# Grcev 1996: transient GPR crest of the 60 m x 60 m grid, 10 m meshes, 1000 ohm m soil.
GRCEV_1996_GRID_TRANSIENT = {
    "figure": None,
    "rho_ohm_m": 1000.0,
    "eps_r": None,
    "side_m": 60.0,
    "mesh_m": 10.0,
    "depth_m": None,
    "radius_m": None,
    "injection": None,  # "corner" or "centre"
    "current_kind": None,
    "current": None,
    "gpr_crest_v": None,
}

# Time grid and sweep used by every placeholder once filled (numerical controls, stated here).
TIME_STEP_S = 1.0e-8
WINDOW_S = 4.0e-4
SWEEP_HZ = [50.0, 100.0, 200.0, 500.0, 1e3, 2e3, 5e3, 1e4, 2e4, 5e4, 1e5, 2e5, 5e5, 1e6, 2e6, 5e6, 1e7]


def _rod(length: float, radius: float) -> mom.Electrode:
    return mom.Electrode("rod", Polyline(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -length]])), radius, **COPPER)


def _wire(length: float, radius: float, depth: float) -> mom.Electrode:
    return mom.Electrode("wire", Polyline(np.array([[0.0, 0.0, -depth], [length, 0.0, -depth]])), radius, **COPPER)


def _grid(side: float, mesh: float, depth: float, radius: float) -> list[mom.Electrode]:
    n = int(round(side / mesh)) + 1
    els = []
    for i, x in enumerate(np.linspace(0.0, side, n)):
        els.append(mom.Electrode(f"x{i}", Polyline(np.array([[x, 0.0, -depth], [x, side, -depth]])), radius, **COPPER))
        els.append(mom.Electrode(f"y{i}", Polyline(np.array([[0.0, x, -depth], [side, x, -depth]])), radius, **COPPER))
    return els


def _segment(earth: fwk.Medium, cap: float) -> float:
    return min(cap, fws.max_segment_m(earth, SWEEP_HZ[-1], 10))


def test_grcev_dawalibi_1990_rod_transient_gpr_crest():
    d = GRCEV_DAWALIBI_1990_ROD_TRANSIENT
    if any(v is None for v in d.values()):
        pytest.fail("transcribe the rod transient of Grcev and Dawalibi 1990 (figure, soil, rod, double-exponential current, crest GPR and its time)")
    earth = fwk.Medium.earth(d["rho_ohm_m"], d["eps_r"])
    w = wf.DoubleExponential(d["i0_a"], d["alpha_per_s"], d["beta_per_s"])
    sol = tr.solve_transient([_rod(d["rod_length_m"], d["rod_radius_m"])], earth, SWEEP_HZ, w, TIME_STEP_S, WINDOW_S, injection_point=np.zeros(3), max_segment_m=_segment(earth, 0.5))
    s = sol.summary()
    assert s["gpr"]["crest_v"] == pytest.approx(d["gpr_crest_v"], rel=0.1)
    assert s["gpr"]["crest_time_s"] == pytest.approx(d["gpr_crest_time_s"], rel=0.2)


def test_grcev_2009_impulse_coefficient_of_one_electrode():
    d = GRCEV_2009_IMPULSE_COEFFICIENT
    needed = ("figure", "rho_ohm_m", "eps_r", "electrode", "length_m", "radius_m", "current_kind", "current", "impulse_coefficient")
    if any(d[k] is None for k in needed) or (d["electrode"] == "wire" and d["depth_m"] is None):
        pytest.fail("transcribe one impulse coefficient of Grcev 2009 (figure, soil, electrode, current parameters, A)")
    earth = fwk.Medium.earth(d["rho_ohm_m"], d["eps_r"])
    el = _rod(d["length_m"], d["radius_m"]) if d["electrode"] == "rod" else _wire(d["length_m"], d["radius_m"], d["depth_m"])
    w = wf.waveform_from_spec({"kind": d["current_kind"], **d["current"]})
    sol = tr.solve_transient([el], earth, SWEEP_HZ, w, TIME_STEP_S, WINDOW_S, injection_point=el.geometry.points_m[0], max_segment_m=_segment(earth, 0.5))
    assert sol.impulse_coefficient == pytest.approx(d["impulse_coefficient"], rel=0.1)


def test_grcev_1996_grid_transient_gpr_crest():
    d = GRCEV_1996_GRID_TRANSIENT
    if any(v is None for v in d.values()):
        pytest.fail("transcribe the 60 m grid transient of Grcev 1996 (figure, eps_r, depth, radius, injection point, current, crest GPR)")
    earth = fwk.Medium.earth(d["rho_ohm_m"], d["eps_r"])
    els = _grid(d["side_m"], d["mesh_m"], d["depth_m"], d["radius_m"])
    point = np.array([0.0, 0.0, -d["depth_m"]]) if d["injection"] == "corner" else np.array([d["side_m"] / 2.0, d["side_m"] / 2.0, -d["depth_m"]])
    w = wf.waveform_from_spec({"kind": d["current_kind"], **d["current"]})
    sol = tr.solve_transient(els, earth, SWEEP_HZ, w, TIME_STEP_S, WINDOW_S, injection_point=point, max_segment_m=_segment(earth, 2.0))
    assert sol.summary()["gpr"]["crest_v"] == pytest.approx(d["gpr_crest_v"], rel=0.1)
