"""Phase 9b item C acceptance: conductive coupling of the pipe, its mitigation elements and the
appurtenance grounds with the fault electrode (``engine.coupled``), closed forms and consistency
checks, documented tolerances.

(a) coating resistance to infinity (insulated pipe): the coupled solve returns the superposition
    (V_pipe from the LEF solve, phi from the footing alone) to 1e-9 on both profiles;
(b) no footing current and no EMF: everything zero;
(c) a bare short pipe (huge coating conductance) beside a footing, no EMF: equals an independent
    all-MoM LF solve of the two electrodes (pipe floating and equipotential, footing injected) to
    1e-6 on the pipe potential and the footing GPR;
(d) reciprocity: the raw Galerkin potential-coefficient matrix of all elements (no
    symmetrisation) is symmetric entrywise to 1e-6 (axis-to-axis kernel between bodies, composite
    testing rule on long pieces facing short near segments), where the plain fill is 3 %
    asymmetric, and the footing block is the grounding module's own; the potential the footing
    induces on a pipe segment equals the potential that segment, leaking the same current, induces
    at the footing;
(e) KCL: the injected current equals the sum of all leakage currents (the pipe system's currents
    to remote earth included) to 1e-12 relative;
(f) a distributed ribbon bonded to the pipe beside the footing collects conductive current, the
    coupled coating stress is below the superposed value, and a ribbon far from the footing
    collects a vanishing share of the footing's current;
(g) appurtenances: an ungrounded test station reports |V_pipe(x) - phi(grade)| (the
    superposition's touch convention), a directly bonded large electrode pulls the appurtenance
    to the local earth potential, the touch value falls monotonically with the ground resistance,
    the electrode potential is V_pipe(x) - R I_app, and the superposed value beside the coupled
    one is taken at the chainage (profiles interpolated), not at the nearest profile point;
(h) schema and loader: coupling switch, appurtenances (a rod needs its lead resistance stated),
    rod geometry, the distributed ribbon's position (whole or not at all beside a given
    conductance), clear messages.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from emitool.engine import coupled
from emitool.engine.combined import combined_fault
from emitool.engine.coupled import coupled_fault
from emitool.engine.geometry import Polyline
from emitool.engine.grounding import mom
from emitool.engine.lines import mitigation as mit
from emitool.io import loader, schema

RHO = 100.0


# --------------------------------------------------------------------------------------
# Helpers: a straight coated pipe beside one phase conductor and a square footing loop
# --------------------------------------------------------------------------------------
def _case_dict(
    length_m: float = 200.0,
    coating_r: float = 1.0e5,
    footing_offset_m: float = 12.5,
    footing_chainage_m: float = 100.0,
    frequency_hz: float = 60.0,
    fault_a: float = 1000.0,
    mitigation: list | None = None,
    appurtenances: list | None = None,
    soil: dict | None = None,
    pipe_radius_m: float = 0.4318,
    pipe_sigma: float = 5.8e6,
    pipe_mu_r: float = 300.0,
    eps_r: float = 5.0,
    coating_t: float = 0.003,
    max_segment_m: float = 0.5,
    pipe_segment_m: float = 5.0,
    coupling: str = "coupled",
    terminations: bool = True,
) -> dict:
    xf, yf = footing_chainage_m, footing_offset_m
    data = {
        "meta": {"name": "coupled-unit"},
        "soil": soil or {"model": "uniform", "rho_ohm_m": [RHO]},
        "frequency": {"fundamental_hz": frequency_hz},
        "conductors": [
            {"name": "phase_a", "kind": "phase", "radius_m": 0.0153, "gmr_m": 0.0122, "geometry": {"points_m": [[0, 15.0, 18.0], [length_m, 15.0, 18.0]]}, "material": {"sigma_c": 3.5e7, "mu_r": 1.0}},
            {"name": "pipe", "kind": "pipe", "radius_m": pipe_radius_m, "gmr_m": pipe_radius_m, "geometry": {"points_m": [[0, 0.0, -1.5], [length_m, 0.0, -1.5]]}, "material": {"sigma_c": pipe_sigma, "mu_r": pipe_mu_r}, "coating": {"resistance_ohm_m2": coating_r, "thickness_m": coating_t, "eps_r": eps_r}},
            {"name": "footing", "kind": "ground_electrode", "radius_m": 0.01, "gmr_m": 0.01, "geometry": {"points_m": [[xf - 2.5, yf - 2.5, -1.0], [xf + 2.5, yf - 2.5, -1.0], [xf + 2.5, yf + 2.5, -1.0], [xf - 2.5, yf + 2.5, -1.0], [xf - 2.5, yf - 2.5, -1.0]]}, "material": {"sigma_c": 5.8e7, "mu_r": 1.0}},
        ],
        "energization": {"mode": "fault", "fault": {"faulted_phase": "phase_a", "total_fault_a": fault_a, "split_factor": 1.0}},
        "analysis": {"mode": "fault_combined", "max_segment_m": max_segment_m, "coupling": coupling, "pipe_segment_m": pipe_segment_m},
        "observation": [{"name": "p", "along": "pipe", "spacing_m": 5.0}],
    }
    if terminations:
        data["terminations"] = [{"conductor": "pipe", "at": "start", "type": "ground", "shunt_resistance_ohm": 1.0e9}, {"conductor": "pipe", "at": "end", "type": "ground", "shunt_resistance_ohm": 1.0e9}]
    if mitigation:
        data["mitigation"] = mitigation
    if appurtenances:
        data["appurtenances"] = appurtenances
    return data


def _engine(data: dict):
    case = schema.validate_case_dict(data)
    return loader.to_engine(loader.LoadedCase(case=case, path=Path("coupled-unit.toml"), sha256=""))


def _rel(a, b) -> float:
    a = np.asarray(a)
    b = np.asarray(b)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


# --------------------------------------------------------------------------------------
# (a) insulated pipe: the coupled solve is the superposition
# --------------------------------------------------------------------------------------
def test_insulated_pipe_returns_the_superposition():
    eng = _engine(_case_dict(coating_r=1.0e30))
    sup = combined_fault(eng)
    res = coupled_fault(eng)
    assert res.profile_x_m.shape == sup.profile_x_m.shape
    assert _rel(res.profile_v, sup.lef.profile_v) < 1e-9
    assert _rel(res.earth_potential_v, sup.earth_potential_v) < 1e-9
    assert _rel(res.surface_potential_v, sup.surface_potential_v) < 1e-9
    assert _rel(res.coating_stress_v, sup.coating_stress_v) < 1e-9
    assert _rel(res.touch_v, sup.touch_v) < 1e-9
    assert abs(res.gpr_v - sup.gpr_v) <= 1e-9 * sup.gpr_v
    # the insulated pipe leaks nothing: every pipe leakage current is negligible against the injection
    assert np.max(np.abs(res.pipe_leakage_a)) < 1e-20 * abs(res.earth_current_a)
    # the superposition is carried along for the comparison tables
    assert res.superposition is sup or _rel(res.superposition.coating_stress_v, sup.coating_stress_v) < 1e-12
    # the solve does something: with a real coating the coupled profile differs from the superposition
    eng2 = _engine(_case_dict(coating_r=1.0e3))
    res2 = coupled_fault(eng2)
    assert _rel(res2.coating_stress_v, res2.superposition.coating_stress_v) > 1e-4


# --------------------------------------------------------------------------------------
# (b) nothing drives: everything zero
# --------------------------------------------------------------------------------------
def test_no_sources_gives_zero():
    eng = _engine(_case_dict(mitigation=[{"name": "zn", "kind": "ribbon", "model": "distributed", "start_m": 80.0, "end_m": 120.0, "radius_m": 0.008, "depth_m": 1.2, "offset_m": 1.0}]))
    res = coupled_fault(eng, inductive_scale=0.0, earth_current_scale=0.0)
    for arr in (res.profile_v, res.profile_i, res.earth_potential_v, res.surface_potential_v, res.coating_stress_v, res.touch_v, res.leakage_a, res.pipe_leakage_a):
        assert np.max(np.abs(arr)) == 0.0
    assert res.gpr_v == 0.0 and res.earth_current_a == 0
    assert all(abs(r.current_to_earth_a) == 0.0 for r in res.ribbons)


# --------------------------------------------------------------------------------------
# (c) bare short pipe beside the footing, no EMF: the all-MoM two-electrode LF solve
# --------------------------------------------------------------------------------------
def _two_electrode_lf(pipe_poly: Polyline, pipe_radius: float, footing_poly: Polyline, footing_radius: float, soil, max_segment_m: float, n_gauss: int, bonded=()):
    """Independent reference: Galerkin P of all electrodes, the pipe (with every ``bonded``
    (polyline, radius) body at its potential) floating (net current 0) and equipotential, footing
    equipotential and injected with 1 A: [P, -e_f, -e_p; e_f^T; e_p^T]. P is the engine's fill
    (``coupled.galerkin_potential_matrix``, one body per electrode, the footing block plain), raw:
    the plain ``mom.potential_matrix`` differs from it by the source-radius kernel between the
    0.1 m pipe and the footing (1.4e-4 at 6 m), which would move the pipe potential far above the
    1e-6 of this comparison; the fill itself is checked in (d). What this test checks is the
    coupled system's assembly, not the matrix fill."""
    el = [mom.Electrode("footing", footing_poly, footing_radius), mom.Electrode("pipe", pipe_poly, pipe_radius)]
    el += [mom.Electrode(f"bonded{k}", poly, r) for k, (poly, r) in enumerate(bonded)]
    seg = mom.segment_electrodes(el, max_segment_m)
    green = mom._soil_for(seg, soil, 1e-9)
    p = coupled.galerkin_potential_matrix(seg, green, n_gauss, seg.electrode, plain=(seg.electrode == 0))
    n = seg.n
    e_f = (seg.electrode == 0).astype(float)
    e_p = (seg.electrode >= 1).astype(float)
    sys_ = np.zeros((n + 2, n + 2))
    sys_[:n, :n] = p
    sys_[:n, n] = -e_f
    sys_[:n, n + 1] = -e_p
    sys_[n, :n] = e_f
    sys_[n + 1, :n] = e_p
    rhs = np.zeros(n + 2)
    rhs[n] = 1.0
    x = np.linalg.solve(sys_, rhs)
    return float(x[n]), float(x[n + 1]), seg, x[:n]


_BARE = dict(length_m=40.0, coating_r=1.0e-5, eps_r=1.0e-6, coating_t=1.0e-3, footing_offset_m=6.0, footing_chainage_m=20.0, frequency_hz=1.0e-5, fault_a=1.0, pipe_radius_m=0.1, pipe_sigma=5.8e7, pipe_mu_r=1.0, max_segment_m=1.0, pipe_segment_m=1.0, terminations=False)


@pytest.mark.parametrize("with_ribbon", [False, True])
def test_bare_pipe_equals_two_electrode_mom(with_ribbon):
    """A 40 m bare pipe (coating resistance 1e-5 ohm m2, g L = 6.3e4 S per 1 m piece, negligible
    capacitance) at a frequency low enough for the series impedance to vanish (gamma l = 0.025): the
    metal is equipotential and sits at the earth potential of its own surface, the MoM electrode
    condition. With a bonded bare ribbon beside it (10 to 30 m, 1 m to the side) the pipe and the
    ribbon are one floating equipotential body of the reference. The remaining differences are
    the coating drop I_k / (g L) of about 1e-7 relative and the roundoff of the shunt current as
    the difference of the two large products g L V and g L phi (about 1e-16 g L V per node)."""
    mitigation = [{"name": "zn", "kind": "ribbon", "model": "distributed", "start_m": 10.0, "end_m": 30.0, "radius_m": 0.008, "depth_m": 1.2, "offset_m": 1.0}] if with_ribbon else None
    eng = _engine(_case_dict(mitigation=mitigation, **_BARE))
    res = coupled_fault(eng, inductive_scale=0.0)
    pipe = next(c for c in eng.conductors if c.kind == "pipe")
    foot = next(c for c in eng.conductors if c.kind == "ground_electrode")
    bonded = [(Polyline(np.array([[10.0, 1.0, -1.2], [30.0, 1.0, -1.2]])), 0.008)] if with_ribbon else []
    v_f, v_p, seg_ref, leak_ref = _two_electrode_lf(pipe.geometry, pipe.radius_m + pipe.coating.thickness_m, foot.geometry, foot.radius_m, eng.soil, 1.0, eng.extras["gauss_points"], bonded)
    assert v_f > v_p > 0.0
    i_inj = res.earth_current_a
    assert abs(i_inj - 1.0) < 1e-12
    # footing GPR and the pipe potential along the whole pipe
    assert abs(res.gpr_v - v_f) <= 1e-6 * v_f
    assert np.max(np.abs(res.profile_v - v_p)) <= 1e-6 * v_p
    # the same segmentation of the pipe (40 pieces of 1 m) and the same leakage distribution
    pipe_rows = res.element_kind == "pipe"
    assert int(pipe_rows.sum()) == 40
    ref_pipe = leak_ref[seg_ref.electrode == 1]
    mine = np.real(res.leakage_a[pipe_rows])
    assert np.allclose(np.sort(mine), np.sort(ref_pipe), rtol=1e-6, atol=1e-9)
    if with_ribbon:
        rib_rows = res.element_kind == "ribbon:zn"
        assert int(rib_rows.sum()) == 20
        ref_rib = leak_ref[seg_ref.electrode == 2]
        assert np.allclose(np.sort(np.real(res.leakage_a[rib_rows])), np.sort(ref_rib), rtol=1e-6, atol=1e-9)
        # the ribbon current is the body's share and it is reported
        assert abs(res.ribbons[0].current_to_earth_a - np.sum(ref_rib)) <= 1e-6 * np.sum(np.abs(ref_rib))
        mine = np.concatenate([mine, np.real(res.leakage_a[rib_rows])])
    assert abs(np.sum(mine)) < 1e-9  # floating body: zero net current (roundoff floor about 4e-10, see the docstring)
    # the hybrid stamp keeps the series current out of the nodal cancellation: the KCL residual
    # stays at the shunt-current roundoff although the pipe pieces are nearly short-circuited
    assert abs(res.current_balance["residual_a"]) < 1e-9


# --------------------------------------------------------------------------------------
# (d) reciprocity of the potential-coefficient matrix
# --------------------------------------------------------------------------------------
def _entrywise_asymmetry(p: np.ndarray, rows=None, cols=None) -> float:
    """max |P_ij - P_ji| / |P_ij| over the off-diagonal entries (of the block rows x cols)."""
    ent = np.abs(p - p.T) / np.abs(p)
    np.fill_diagonal(ent, 0.0)
    if rows is not None:
        ent = ent[np.ix_(rows, cols)]
    return float(np.max(ent))


def _bodies(kinds: np.ndarray) -> np.ndarray:
    ids = {"footing": 0, "pipe": 1}
    out = []
    for k in kinds:
        out.append(ids.setdefault(k, len(ids)))
    return np.array(out)


def test_segment_distance():
    a = np.array([[0.0, 0.0, 0.0], [10.0, 3.0, 0.0], [20.0, 0.0, 0.0], [5.0, 4.0, 1.0], [0.0, 1.0, -2.0]])
    b = np.array([[10.0, 0.0, 0.0], [12.0, 3.0, 0.0], [30.0, 0.0, 0.0], [5.0, 4.0, -3.0], [10.0, 1.0, -2.0]])
    d = coupled.segment_distance(a, b)
    assert d.shape == (5, 5) and np.allclose(np.diag(d), 0.0) and np.allclose(d, d.T)
    assert d[0, 1] == pytest.approx(3.0)  # parallel, overlapping in x: the perpendicular distance
    assert d[0, 2] == pytest.approx(10.0)  # collinear, 10 m gap end to end
    assert d[0, 3] == pytest.approx(4.0)  # vertical rod crossing the plane of the first segment at (5, 4)
    assert d[1, 3] == pytest.approx(np.hypot(5.0, 1.0))  # nearest end points (10, 3, 0) and (5, 4, 0)
    assert d[0, 4] == pytest.approx(np.hypot(1.0, 2.0))  # parallel, same x range, offset in y and z


def test_reciprocity_of_the_potential_matrix():
    """The engine's P is the raw Galerkin fill, used without symmetrisation, and it is symmetric
    entrywise (relative to each entry, not to max |P|) to 1e-6: the axis-to-axis kernel between
    bodies and the composite testing rule remove what the plain ``mom.potential_matrix`` fill gets
    wrong (3 % between the 0.43 m pipe and the ribbon 1 m away, 1 % between 10 m pipe pieces and
    the 0.5 m rod segments). Unequal touching pipe pieces and ribbon segments (the rod test station
    at 47 m cuts 40 to 47 and 47 to 50 m) are in the case. The footing's own block is the
    grounding module's plain fill, so the footing-alone solve and the coupled solve share it; the
    reciprocity statement holds on the solved footing distribution to 1e-6."""
    rod = {"length_m": 3.0, "radius_m": 0.008, "depth_m": 0.3, "offset_m": 1.5}
    ribbon = [{"name": "zn", "kind": "ribbon", "model": "distributed", "start_m": 20.0, "end_m": 80.0, "conductance_s_per_m": 2.0e-3, "radius_m": 0.008, "depth_m": 1.2, "offset_m": 1.0}]
    eng = _engine(_case_dict(coating_r=1.0e30, length_m=100.0, pipe_segment_m=10.0, mitigation=ribbon, appurtenances=[{"name": "ts", "chainage_m": 47.0, "resistance_ohm": 0.0, "rod": rod}]))
    res = coupled_fault(eng)
    seg, kinds = res.segmentation, res.element_kind
    p = res.potential_matrix
    assert p.shape == (seg.n, seg.n)
    lengths = seg.length[kinds == "pipe"]
    assert np.isclose(lengths.min(), 3.0) and np.isclose(lengths.max(), 10.0)  # unequal touching pieces are in the case
    n_gauss = eng.extras["gauss_points"]
    plain = mom.potential_matrix(seg, res.soil, n_gauss)
    assert _entrywise_asymmetry(plain) > 1e-2  # the defect of the plain fill: source-radius kernel, one Gauss rule per 10 m piece
    asym = coupled.potential_matrix_asymmetry(p)
    assert asym == pytest.approx(_entrywise_asymmetry(p))
    assert 1e-12 < asym < 1e-6  # raw, not symmetrised (the lower bound), and symmetric to the band the composite rule justifies
    assert f"{asym:.1e}" in " ".join(res.notes)
    foot = kinds == "footing"
    assert np.array_equal(p[np.ix_(foot, foot)], plain[np.ix_(foot, foot)])  # the grounding module's block, shared with the footing-alone solve
    assert _entrywise_asymmetry(p, ~foot, np.ones(seg.n, bool)) < 1e-7  # every pair with a pipe, ribbon or rod segment
    # the engine's matrix is the fill itself, nothing applied on top
    assert np.array_equal(p, coupled.galerkin_potential_matrix(seg, res.soil, n_gauss, _bodies(kinds), plain=foot))
    pipe = np.flatnonzero(kinds == "pipe")
    foot = np.flatnonzero(foot)
    i_f = res.leakage_a[foot]
    i_tot = np.sum(i_f)
    for k in pipe[::3]:
        # potential the footing induces on pipe segment k (Galerkin average), per ampere injected
        phi_k = np.sum(p[k, foot] * i_f) / i_tot
        # potential that segment k, leaking the same current distributed as the footing leaks, induces at the footing
        phi_f = np.sum(p[foot, k] * i_f) / i_tot
        assert abs(phi_k - phi_f) <= 1e-6 * abs(phi_k)
    # the same statement between the rod and the ribbon (both refined against each other)
    rod = np.flatnonzero(kinds == "rod:ts")
    rib = np.flatnonzero(kinds == "ribbon:zn")
    i_r = res.leakage_a[rod]
    for j in rib[::5]:
        assert abs(np.sum(p[j, rod] * i_r) - np.sum(p[rod, j] * i_r)) <= 1e-6 * abs(np.sum(p[j, rod] * i_r))


# --------------------------------------------------------------------------------------
# (e) KCL
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("with_elements", [False, True])
def test_kcl_injected_equals_leakage(with_elements):
    mitigation = None
    appurtenances = None
    if with_elements:
        mitigation = [
            {"name": "zn", "kind": "ribbon", "model": "distributed", "start_m": 60.0, "end_m": 140.0, "radius_m": 0.008, "depth_m": 1.2, "offset_m": 1.0},
            {"name": "ssd", "kind": "decoupler", "chainage_m": 0.0, "resistance_ohm": 2.0},
            {"name": "rod_dec", "kind": "decoupler", "chainage_m": 200.0, "resistance_ohm": 0.05, "rod": {"length_m": 3.0, "radius_m": 0.008, "depth_m": 0.5, "offset_m": 2.0}},
        ]
        appurtenances = [
            {"name": "ts_rod", "chainage_m": 110.0, "resistance_ohm": 0.0, "rod": {"length_m": 2.0, "radius_m": 0.008, "depth_m": 0.3, "offset_m": 1.5}},
            {"name": "ts_lumped", "chainage_m": 50.0, "resistance_ohm": 10.0},
            {"name": "ts_open", "chainage_m": 150.0},
        ]
    eng = _engine(_case_dict(mitigation=mitigation, appurtenances=appurtenances))
    res = coupled_fault(eng)
    bal = res.current_balance
    i_inj = res.earth_current_a
    assert abs(i_inj) > 0
    total = bal["leakage_total_a"] + bal["remote_earth_total_a"]
    assert abs(total - i_inj) <= 1e-12 * abs(i_inj)
    assert abs(bal["residual_a"]) <= 1e-12 * abs(i_inj)
    # the footing alone carries the injection; the pipe system is self-balanced
    foot = res.element_kind == "footing"
    assert abs(np.sum(res.leakage_a[foot]) - i_inj) <= 1e-12 * abs(i_inj)
    # without capacitance, grounds and resistive elements the earth-field leakage alone balances
    data = _case_dict(eps_r=1.0e-9, terminations=False)
    res2 = coupled_fault(_engine(data))
    assert abs(np.sum(res2.leakage_a) - res2.earth_current_a) <= 1e-12 * abs(res2.earth_current_a)


# --------------------------------------------------------------------------------------
# (f) a distributed ribbon bonded to the pipe beside the footing
# --------------------------------------------------------------------------------------
def _ribbon(offset_m: float) -> list:
    return [{"name": "zn", "kind": "ribbon", "model": "distributed", "start_m": 60.0, "end_m": 140.0, "radius_m": 0.008, "depth_m": 1.2, "offset_m": offset_m}]


def test_distributed_ribbon_collects_conductive_current():
    eng = _engine(_case_dict(mitigation=_ribbon(1.0)))
    res = coupled_fault(eng)
    assert len(res.ribbons) == 1
    rb = res.ribbons[0]
    assert rb.name == "zn" and rb.model == "distributed"
    # the ribbon exchanges current with the earth field; the part driven by the footing is the
    # difference against the solve without footing current (exact by linearity)
    no_foot = coupled_fault(eng, earth_current_scale=0.0)
    from_field = rb.current_to_earth_a - no_foot.ribbons[0].current_to_earth_a
    assert abs(from_field) > 1e-3 * abs(res.earth_current_a)
    # collected current flows from the soil into the ribbon near the footing: a negative leakage
    # (metal to soil) share on the ribbon segments nearest the footing
    rib = np.flatnonzero(res.element_kind == "ribbon:zn")
    mid = res.segmentation.mid[rib]
    near = rib[np.argsort(np.abs(mid[:, 0] - 100.0))[:4]]
    assert np.all(np.real(res.leakage_a[near] - no_foot.leakage_a[near]) < 0.0)
    # the coupled coating stress is below the superposed value where the ribbon lies
    inside = (res.profile_x_m >= 60.0) & (res.profile_x_m <= 140.0)
    assert np.max(res.coating_stress_v[inside]) < np.max(res.superposition.coating_stress_v[inside])
    assert res.coating_stress_max_v < res.superposition.coating_stress_max_v
    # the summary reports the ribbon conductive current and the pipe leakage profile
    s = res.summary()
    assert s["ribbons"][0]["current_to_earth_a"]["magnitude"] == pytest.approx(abs(rb.current_to_earth_a))
    assert len(s["pipe_leakage"]["start_m"]) == res.pipe_leakage_a.size


def _collected_a(res, res0, name: str) -> float:
    """Current the ribbon collects from the soil because of the footing: the footing-driven part
    of its leakage (difference against the solve without footing current, exact by linearity)
    summed where it flows from the soil into the metal (negative leakage)."""
    rows = res.element_kind == f"ribbon:{name}"
    d = np.real(res.leakage_a[rows] - res0.leakage_a[rows])
    return float(-np.sum(d[d < 0.0]))


def test_distributed_ribbon_far_from_the_footing_collects_nothing():
    """1 km away the ribbon sees a uniform earth potential and collects nothing from the footing
    (it only returns the pipe's own coating pick-up to the soil); the collected current beside
    the footing is the same ribbon's gross inflow there. A bonded ribbon keeps grounding the pipe
    wherever it lies, so the pipe potential does not return to the no-ribbon value; what vanishes
    is the conductive exchange with the footing's field."""
    near = coupled_fault(_engine(_case_dict(mitigation=_ribbon(1.0))))
    far = coupled_fault(_engine(_case_dict(mitigation=_ribbon(1000.0))))
    near0 = coupled_fault(_engine(_case_dict(mitigation=_ribbon(1.0))), earth_current_scale=0.0)
    far0 = coupled_fault(_engine(_case_dict(mitigation=_ribbon(1000.0))), earth_current_scale=0.0)
    c_near = _collected_a(near, near0, "zn")
    c_far = _collected_a(far, far0, "zn")
    assert c_near > 1e-2 * abs(near.earth_current_a)
    assert c_far < 1e-3 * c_near
    # the far ribbon's footing-driven current is the pipe's coating pick-up handed back to the
    # soil: KCL of the pipe system, the remainder being the footing-driven displacement current
    # through the coating capacitance and the end grounds (both to remote earth), to 1e-9
    rows = far.element_kind == "ribbon:zn"
    i_ribbon = np.sum(far.leakage_a[rows] - far0.leakage_a[rows])
    i_pipe = np.sum(far.pipe_leakage_a - far0.pipe_leakage_a)
    i_remote = far.current_balance["remote_earth_total_a"] - far0.current_balance["remote_earth_total_a"]
    assert abs(i_pipe) > 1e-4 * abs(far.earth_current_a)
    assert abs(i_ribbon + i_pipe + i_remote) <= 1e-9 * abs(i_pipe)
    assert abs(i_remote) < 0.1 * abs(i_pipe)  # omega C / G = 0.56 for this coating, but the footing-driven V is small against phi
    # the near ribbon relieves the coating under the footing, the far ribbon cannot
    k = int(np.argmin(np.abs(near.profile_x_m - 100.0)))
    assert near.coating_stress_v[k] < 0.5 * near.superposition.coating_stress_v[k]
    assert far.coating_stress_v[k] > 0.9 * far.superposition.coating_stress_v[k]


def test_distributed_ribbon_without_footing_matches_the_distributed_model():
    """With the footing current off, the bare ribbon of the coupled solve against the inductive
    distributed model when both use the same element resistance: the distributed model takes the
    lone ribbon's LF MoM resistance (``resistance_to_earth_ohm``), the coupled solve has the same
    ribbon as segments in the field. A 2 km exposure makes the ribbon matter (gamma' L > 1; the
    short symmetric exposure of the other tests has an antisymmetric profile that no uniform shunt
    changes). The two differ by a known physical effect, so the band is directional: the pipe
    potential profile is antisymmetric, the ribbon leaks on one half and collects on the other,
    and the far mutual terms that build the equipotential resistance R (its ln 2L) cancel, so the
    bare ribbon grounds the varying potential better than the uniform conductance 1 / (R L); the
    coupled |V|max lies below the distributed one, within 10 % here (5.7 % measured). The Sunde
    conductance of the same geometry lands within 10 % of the MoM value."""
    length = 2000.0
    rib_poly = Polyline(np.array([[0.0, 1.0, -1.2], [length, 1.0, -1.2]]))
    soil = _engine(_case_dict(length_m=length)).soil
    r_mom = mit.electrode_resistance_ohm(rib_poly, 0.008, soil, 5.0, 4)
    pos = {"radius_m": 0.008, "depth_m": 1.2, "offset_m": 1.0}
    by_mom = {"name": "zn", "kind": "ribbon", "model": "distributed", "start_m": 0.0, "end_m": length, "resistance_to_earth_ohm": r_mom, **pos}
    by_sunde = {"name": "zn", "kind": "ribbon", "model": "distributed", "start_m": 0.0, "end_m": length, **pos}
    res = coupled_fault(_engine(_case_dict(length_m=length, mitigation=[by_mom])), earth_current_scale=0.0)
    v_coupled = np.max(np.abs(res.profile_v))
    v_dist = res.superposition.lef.v_max
    v_bare = coupled_fault(_engine(_case_dict(length_m=length)), earth_current_scale=0.0).superposition.lef.v_max
    assert v_coupled < 0.75 * v_bare  # the ribbon grounds the pipe (274 V to about 190 V)
    assert 0.9 * v_dist < v_coupled < v_dist
    # the pipe system balances to 1e-9 of the ribbon's gross current (its net current cancels
    # for the antisymmetric profile, so the gross value is the reported duty)
    assert abs(res.ribbons[0].current_to_earth_a) < 1e-6 * res.ribbons[0].current_gross_a
    assert abs(res.current_balance["residual_a"]) <= 1e-9 * res.ribbons[0].current_gross_a
    # Sunde's formula against the MoM resistance of the same wire
    g_sunde = _engine(_case_dict(length_m=length, mitigation=[by_sunde])).extras["mitigation"][0].conductance_s_per_m
    assert abs(1.0 / (g_sunde * length) - r_mom) <= 0.1 * r_mom


# --------------------------------------------------------------------------------------
# (g) appurtenances
# --------------------------------------------------------------------------------------
def test_ungrounded_appurtenance_touch_is_pipe_minus_grade_potential():
    base = coupled_fault(_engine(_case_dict()))
    res = coupled_fault(_engine(_case_dict(appurtenances=[{"name": "ts", "chainage_m": 105.0}])))
    assert len(res.appurtenances) == 1
    a = res.appurtenances[0]
    k = int(np.argmin(np.abs(base.profile_x_m - 105.0)))
    assert base.profile_x_m[k] == 105.0
    assert a.i_app_a == 0 and a.resistance_ohm is None
    assert abs(a.v_app_v - base.profile_v[k]) <= 1e-9 * abs(base.profile_v[k])
    assert abs(a.touch_v - abs(base.profile_v[k] - base.surface_potential_v[k])) <= 1e-9 * a.touch_v
    assert abs(a.touch_v - base.touch_v[k]) <= 1e-9 * a.touch_v
    # the superposed touch at the appurtenance is reported beside the coupled one
    sup = res.superposition
    ks = int(np.argmin(np.abs(sup.profile_x_m - 105.0)))
    assert abs(a.touch_superposed_v - sup.touch_v[ks]) <= 1e-9 * a.touch_superposed_v


def test_superposed_appurtenance_value_is_taken_at_the_chainage():
    """The superposed touch value beside the coupled one is evaluated at the appurtenance's
    chainage, the profiles interpolated linearly between the 5 m profile points, so both columns
    refer to the same place (the coupled solve has a pipe node and the grade potential exactly
    there); the nearest profile point (102 m lies between 100 and 105 m) gives a different value."""
    res = coupled_fault(_engine(_case_dict(appurtenances=[{"name": "ts", "chainage_m": 102.0}])))
    sup = res.superposition
    a = sup.appurtenances[0]
    x = sup.profile_x_m
    assert 102.0 not in x and a.chainage_m == 102.0 and res.appurtenances[0].chainage_m == 102.0

    def interp(y):
        return np.interp(102.0, x, np.real(y)) + 1j * np.interp(102.0, x, np.imag(y))

    v = interp(sup.lef.profile_v)
    phi = interp(sup.surface_potential_v)
    assert abs(a.v_app_v - v) <= 1e-12 * abs(v)
    assert abs(a.phi_grade_v - phi) <= 1e-12 * abs(phi)
    assert abs(a.touch_v - abs(v - phi)) <= 1e-12 * a.touch_v
    assert res.appurtenances[0].touch_superposed_v == a.touch_v
    k = int(np.argmin(np.abs(x - 102.0)))
    assert x[k] == 100.0
    assert abs(a.touch_v - sup.touch_v[k]) > 1e-4 * a.touch_v  # the nearest point is another place
    # a grounded appurtenance's current follows the interpolated potential
    res2 = coupled_fault(_engine(_case_dict(appurtenances=[{"name": "ts", "chainage_m": 102.0, "resistance_ohm": 5.0}])))
    a2 = res2.superposition.appurtenances[0]
    assert abs(a2.i_app_a - a2.v_app_v / 5.0) <= 1e-12 * abs(a2.i_app_a)


def test_bonded_large_electrode_pulls_the_appurtenance_to_the_earth_potential():
    """A 20 m bare wire 0.3 m under grade beside the pipe at the appurtenance, bonded directly
    (R = 0): the appurtenance potential equals the electrode potential (merged node) and moves
    most of the way from the ungrounded pipe potential to the earth potential at grade above the
    pipe. The remaining gap is the Thevenin ratio Z_pipe / (Z_pipe + R_electrode) and the
    electrode's own averaging of the field, so the limit V_app -> phi is approached, not met."""
    wire = Polyline(np.array([[95.0, 0.3, -0.3], [115.0, 0.3, -0.3]]))
    eng = _engine(_case_dict())
    app = mit.Appurtenance("big", 105.0, resistance_ohm=0.0, electrode=wire, electrode_radius_m=0.01, electrode_resistance_ohm=mit.electrode_resistance_ohm(wire, 0.01, eng.soil, 1.0, eng.extras["gauss_points"]))
    eng = replace(eng, extras={**eng.extras, "appurtenances": (app,)})
    res = coupled_fault(eng)
    a = res.appurtenances[0]
    assert a.v_electrode_v == a.v_app_v  # merged node
    ungrounded = coupled_fault(_engine(_case_dict(appurtenances=[{"name": "ts", "chainage_m": 105.0}]))).appurtenances[0]
    k = int(np.argmin(np.abs(res.profile_x_m - 105.0)))
    phi = res.surface_potential_v[k]
    moved = abs(a.v_app_v - ungrounded.v_app_v) / abs(phi - ungrounded.v_app_v)
    assert moved >= 0.85
    assert a.touch_v <= 0.15 * ungrounded.touch_v
    # the appurtenance current is the wire's leakage and it raises the electrode's resistance
    # above the lone-wire value by nothing: the resolved electrode resistance is the lone-wire MoM value
    rows = res.element_kind == "rod:big"
    assert abs(np.sum(res.leakage_a[rows]) - a.i_app_a) <= 1e-9 * abs(a.i_app_a)
    assert a.electrode_resistance_ohm == pytest.approx(mit.electrode_resistance_ohm(wire, 0.01, eng.soil, 1.0, eng.extras["gauss_points"]))


def test_appurtenance_touch_falls_with_the_ground_resistance_and_reports_the_electrode_potential():
    rod = {"length_m": 3.0, "radius_m": 0.008, "depth_m": 0.3, "offset_m": 1.5}
    touches = []
    for r in (1.0e6, 100.0, 1.0, 0.0):
        res = coupled_fault(_engine(_case_dict(appurtenances=[{"name": "ts", "chainage_m": 105.0, "resistance_ohm": r, "rod": rod}])))
        a = res.appurtenances[0]
        touches.append(a.touch_v)
        # the electrode potential is V_pipe(x) - R I_app, the touch value |V_app - phi(grade at x)|
        assert abs(a.v_electrode_v - (a.v_app_v - r * a.i_app_a)) <= 1e-9 * max(abs(a.v_app_v), 1.0)
        k = int(np.argmin(np.abs(res.profile_x_m - 105.0)))
        assert abs(a.v_app_v - res.profile_v[k]) <= 1e-9 * abs(res.profile_v[k])
        assert abs(a.touch_v - abs(a.v_app_v - res.surface_potential_v[k])) <= 1e-9 * a.touch_v
        # the rod is a leaking element whose current is the appurtenance current
        rod_rows = res.element_kind == "rod:ts"
        assert rod_rows.any()
        assert abs(np.sum(res.leakage_a[rod_rows]) - a.i_app_a) <= 1e-9 * max(abs(a.i_app_a), 1e-12)
        assert a.electrode_resistance_ohm is not None and a.electrode_resistance_ohm > 0
    assert touches[0] > touches[1] > touches[2] > touches[3]
    # the lumped ground (resistance to remote earth, no electrode in the field): I_app = V_app / R
    res = coupled_fault(_engine(_case_dict(appurtenances=[{"name": "ts", "chainage_m": 105.0, "resistance_ohm": 5.0}])))
    a = res.appurtenances[0]
    assert abs(a.i_app_a - a.v_app_v / 5.0) <= 1e-12 * abs(a.i_app_a)
    assert a.v_electrode_v is None


def test_rod_resistance_against_dwight():
    """The electrode resistance resolved for rods (used by the inductive part) is the LF MoM
    value, within 3 % of Dwight's closed form for a surface-driven rod."""
    from emitool.engine.grounding.greens import rod_resistance_dwight
    from emitool.engine.models import SoilModel

    rod = Polyline(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -3.0]]))
    r = mit.electrode_resistance_ohm(rod, 0.008, SoilModel.uniform(100.0), 0.25, 4)
    assert abs(r - rod_resistance_dwight(100.0, 3.0, 0.008)) < 0.03 * r


# --------------------------------------------------------------------------------------
# (h) schema and loader
# --------------------------------------------------------------------------------------
def _errors(data) -> str:
    return " | ".join(f"{e['loc']}: {e['msg']}" for e in schema.validation_errors(data))


def test_schema_coupling_appurtenances_and_rods(examples_dir):
    base = loader.read_toml(examples_dir / "fault_combined_demo.toml")
    assert schema.validation_errors(base) == []
    c = schema.validate_case_dict(base)
    assert c.analysis.coupling == "coupled"  # documented default: the complete model
    sup = {**base, "analysis": {**base["analysis"], "coupling": "superposition"}}
    assert schema.validation_errors(sup) == []
    bad = {**base, "analysis": {**base["analysis"], "coupling": "iterated"}}
    assert "coupling" in _errors(bad)
    other_mode = loader.read_toml(examples_dir / "row_fault_demo.toml")
    wrong = {**other_mode, "analysis": {**other_mode["analysis"], "coupling": "coupled"}}
    assert "fault_combined" in _errors(wrong)
    # appurtenances: name and chainage, optional resistance or rod; rods need all four numbers
    ok = {**base, "appurtenances": [{"name": "ts", "chainage_m": 250.0}, {"name": "ts2", "chainage_m": 100.0, "resistance_ohm": 5.0}, {"name": "ts3", "chainage_m": 300.0, "resistance_ohm": 0.0, "rod": {"length_m": 3.0, "radius_m": 0.008, "depth_m": 0.3, "offset_m": 1.5}}]}
    assert schema.validation_errors(ok) == []
    zero_lumped = {**base, "appurtenances": [{"name": "ts", "chainage_m": 250.0, "resistance_ohm": 0.0}]}
    assert "resistance_ohm" in _errors(zero_lumped)
    half_rod = {**base, "appurtenances": [{"name": "ts", "chainage_m": 250.0, "rod": {"length_m": 3.0, "radius_m": 0.008, "depth_m": 0.3}}]}
    assert "offset_m" in _errors(half_rod)
    zero_off = {**base, "appurtenances": [{"name": "ts", "chainage_m": 250.0, "resistance_ohm": 0.0, "rod": {"length_m": 3.0, "radius_m": 0.008, "depth_m": 0.3, "offset_m": 0.0}}]}
    assert "offset_m" in _errors(zero_off)
    # a rod needs its lead and device resistance stated (0 = direct bond); nothing is assumed
    rod_no_r = {**base, "appurtenances": [{"name": "ts", "chainage_m": 250.0, "rod": {"length_m": 3.0, "radius_m": 0.008, "depth_m": 0.3, "offset_m": 1.5}}]}
    assert "resistance_ohm" in _errors(rod_no_r) and "direct bond" in _errors(rod_no_r)
    dup = {**base, "appurtenances": [{"name": "ts", "chainage_m": 250.0}, {"name": "ts", "chainage_m": 100.0}]}
    assert "unique" in _errors(dup)
    wrong_mode = {**other_mode, "appurtenances": [{"name": "ts", "chainage_m": 100.0}]}
    assert "fault_combined" in _errors(wrong_mode)
    # a rod decoupler: resistance_ohm becomes the device resistance (may be 0) and the rod is the electrode
    rod_dec = {**base, "mitigation": [{"name": "d", "kind": "decoupler", "chainage_m": 0.0, "rod": {"length_m": 3.0, "radius_m": 0.008, "depth_m": 0.3, "offset_m": 1.5}}]}
    assert schema.validation_errors(rod_dec) == []
    # a distributed ribbon may state its position (radius, depth, offset) beside a given conductance
    rib = {**base, "mitigation": [{"name": "zn", "kind": "ribbon", "model": "distributed", "start_m": 200.0, "end_m": 300.0, "conductance_s_per_m": 2e-3, "radius_m": 0.008, "depth_m": 1.2, "offset_m": 1.0}]}
    assert schema.validation_errors(rib) == []
    rib_no_pos = {**base, "mitigation": [{"name": "zn", "kind": "ribbon", "model": "distributed", "start_m": 200.0, "end_m": 300.0, "conductance_s_per_m": 2e-3}]}
    assert schema.validation_errors(rib_no_pos) == []  # valid for the inductive part ...
    eng = _engine(rib_no_pos)
    with pytest.raises(ValueError, match="offset_m"):  # ... but the coupled solve needs the position
        coupled_fault(eng)
    # a half-stated position beside a given conductance is refused, not dropped
    rib_half = {**rib_no_pos, "mitigation": [{**rib_no_pos["mitigation"][0], "radius_m": 0.008, "depth_m": 1.2}]}
    assert "offset_m" in _errors(rib_half) and "together" in _errors(rib_half)
    rib_half2 = {**rib_no_pos, "mitigation": [{**rib_no_pos["mitigation"][0], "offset_m": 1.0, "radius_m": 0.008}]}
    assert "depth_m" in _errors(rib_half2)
    rib_half3 = {**rib_no_pos, "mitigation": [{"name": "zn", "kind": "ribbon", "model": "distributed", "start_m": 200.0, "end_m": 300.0, "resistance_to_earth_ohm": 2.0, "offset_m": 1.0}]}
    assert "radius_m" in _errors(rib_half3) and "depth_m" in _errors(rib_half3)
    # the Sunde source keeps its rules: radius and depth are the conductance source, offset optional
    sunde = {**rib_no_pos, "mitigation": [{"name": "zn", "kind": "ribbon", "model": "distributed", "start_m": 200.0, "end_m": 300.0, "radius_m": 0.008, "depth_m": 1.2}]}
    assert schema.validation_errors(sunde) == []
    sunde_half = {**rib_no_pos, "mitigation": [{"name": "zn", "kind": "ribbon", "model": "distributed", "start_m": 200.0, "end_m": 300.0, "radius_m": 0.008}]}
    assert "depth_m" in _errors(sunde_half)
    # the loader resolves the appurtenances and the rod resistances
    eng = _engine(ok)
    apps = eng.extras["appurtenances"]
    assert [a.name for a in apps] == ["ts", "ts2", "ts3"]
    assert apps[0].total_resistance_ohm is None and apps[1].total_resistance_ohm == 5.0
    assert apps[2].electrode is not None and apps[2].electrode_resistance_ohm > 0 and apps[2].total_resistance_ohm == apps[2].electrode_resistance_ohm
    eng = _engine(rod_dec)
    d = eng.extras["mitigation"][0]
    assert isinstance(d, mit.Decoupler) and d.electrode is not None and d.resistance_ohm == pytest.approx(d.electrode_resistance_ohm)
    # the rod sits at the pipe chainage, offset to the left of the pipe direction, from its depth down its length
    pts = d.electrode.points_m
    assert pts[0].tolist() == pytest.approx([0.0, 1.5, -0.3]) and pts[-1].tolist() == pytest.approx([0.0, 1.5, -3.3])
    out_of_range = {**base, "appurtenances": [{"name": "ts", "chainage_m": 900.0}]}
    with pytest.raises(ValueError, match="pipe"):
        _engine(out_of_range)
    # the loader does not assume a lead resistance either (a schema object built past validation)
    c = schema.validate_case_dict(ok)
    bare_rod = schema.Appurtenance.model_construct(name="ts", chainage_m=250.0, resistance_ohm=None, rod=c.appurtenances[2].rod)
    with pytest.raises(ValueError, match="resistance_ohm"):
        loader.to_appurtenances(c.model_copy(update={"appurtenances": [bare_rod]}), eng.conductors, eng.soil)


def test_coupled_ribbons_are_refused_in_the_coupled_solve():
    data = _case_dict(mitigation=[{"name": "zn", "kind": "ribbon", "model": "coupled", "start_m": 60.0, "end_m": 140.0, "radius_m": 0.008, "depth_m": 1.2, "offset_m": 1.0, "material": {"sigma_c": 1.67e7, "mu_r": 1.0}, "bond_resistance_ohm": 0.05, "bond_spacing_m": 40.0}])
    eng = _engine(data)
    combined_fault(eng)  # the superposition takes the coupled ribbon
    with pytest.raises(ValueError, match="model = 'distributed'"):
        coupled_fault(eng)


def test_coupled_module_exports():
    assert set(coupled.__all__) >= {"CoupledResult", "coupled_fault"}
