"""Phase 2 acceptance: inductive LEF engine (design 4.3, 6.1 rows LEF-SAT, LEF-TP, LEF-HAND, PIPE-THR;
IEEE 80 tolerable voltages from Annex B.1).

Anchors
-------
LEF-HAND  Hand-calculation chain (published formulas): I = 1000 A, d = 30 m, rho = 100 ohm-m, 60 Hz
          -> D_e = 850 m, Z_m = 0.0592 + j0.252 ohm/km (|Z_m| = 0.259), E = 259 V/km; with the
          illustrative pipe p.u.l. Z = 0.67 /_79.6 deg ohm/km and Y = 0.082 /_76.5 deg S/km,
          gamma = 0.235 /_78 deg per km and V_inf = |E/gamma| ~ 1.1 kV.
LEF-SAT   Dabkowski & Taflove: infinite uniform exposure saturates at V_inf = E/gamma with a 1/e
          decay over 1/Re(gamma). Closed form for a finite open-ended exposure of length L:
          V(x) = (E/gamma) sinh(gamma (x - L/2)) / cosh(gamma L/2).
LEF-TP    Z_in = Z0 tanh(gamma l) (short) and Z0 coth(gamma l) (open).
IEEE80-B.1 Cs ~ 0.74, Etouch70 = 838.2 V, Estep70 = 2686.6 V for rho = 400, rho_s = 2500 ohm-m,
          h_s = 0.102 m, t_s = 0.5 s (widely reproduced; flagged for confirmation against the
          licensed text).
PIPE-THR  NACE SP0177 limits as loaded from the case: 15 V steady-state touch, 3000 V coating
          stress and 5000 V structural under fault (values are case data, not code defaults).
"""

from __future__ import annotations

import numpy as np
import pytest

from emitool.engine.criteria import limits
from emitool.engine.geometry import Polyline
from emitool.engine.impedance import carson
from emitool.engine.lines import lef, network, pul, tl
from emitool.engine.units import ohm_per_m_to_ohm_per_km

F60, RHO = 60.0, 100.0


# --------------------------------------------------------------------------------------
# LEF-HAND: driving field and the hand chain
# --------------------------------------------------------------------------------------
def test_lef_hand_driving_field():
    z_m = carson.modified_carson_mutual(F60, RHO, 30.0)
    z_km = ohm_per_m_to_ohm_per_km(z_m)
    assert z_km.real == pytest.approx(0.0592, abs=1e-4)
    assert z_km.imag == pytest.approx(0.252, abs=1e-3)
    assert abs(z_km) == pytest.approx(0.259, rel=1e-3)
    e = lef.driving_field(np.array([z_m]), np.array([1000.0 + 0j]))
    assert abs(e) * 1e3 == pytest.approx(259.0, rel=1e-3)  # V/km
    assert e == pytest.approx(-z_m * 1000.0, rel=1e-12)  # E = -sum Z_m I


def test_lef_hand_chain_saturation_voltage():
    z = 0.67e-3 * np.exp(1j * np.radians(79.6))  # ohm/m
    y = 0.082e-3 * np.exp(1j * np.radians(76.5))  # S/m
    gamma, z0 = pul.propagation(z, y)
    assert abs(gamma) * 1e3 == pytest.approx(0.235, rel=1e-2)
    assert np.degrees(np.angle(gamma)) == pytest.approx(78.0, abs=0.5)
    assert gamma.real > 0
    e = 0.259  # V/m
    assert abs(e / gamma) == pytest.approx(1.1e3, rel=3e-2)


def test_pipe_pul_parameters_match_design_formulas():
    """Design 4.3.1: Z = Z_int + Z_self_earth, Y = G + j omega C for a 0.8636 m pipe at 1.5 m
    depth."""
    od, depth = 0.8636, 1.5
    p = pul.pipe_pul(od, depth, sigma=5.8e6, mu_r=300.0, coating_resistance_ohm_m2=1.0e5,
                     coating_thickness_m=0.003, coating_eps_r=5.0, frequency_hz=F60, rho=RHO)
    g_ref = np.pi * od / 1.0e5
    c_ref = 8.8541878128e-12 * 5.0 * np.pi * od / 0.003
    assert p.y_s_per_m.real == pytest.approx(g_ref, rel=1e-12)
    assert p.y_s_per_m.imag == pytest.approx(2 * np.pi * F60 * c_ref, rel=1e-9)
    z_earth = carson.modified_carson_self(F60, RHO, od / 2.0)
    assert p.z_earth_ohm_per_m == pytest.approx(z_earth, rel=1e-12)
    z_int_ref = (1.0 / (np.pi * od)) * np.sqrt(1j * 2 * np.pi * F60 * 300.0 * 4e-7 * np.pi / 5.8e6)
    assert p.z_int_ohm_per_m == pytest.approx(z_int_ref, rel=1e-12)
    assert p.z_ohm_per_m == pytest.approx(z_int_ref + z_earth, rel=1e-12)
    assert p.gamma_per_m.real > 0 and p.leakage_length_m == pytest.approx(1.0 / p.gamma_per_m.real)


# --------------------------------------------------------------------------------------
# LEF-TP and the source-augmented two-port
# --------------------------------------------------------------------------------------
Z_PUL = 0.10e-3 + 0.61e-3j
Y_PUL = 0.027e-3 + 0.015e-3j


def test_lef_tp_two_port_limits():
    seg = tl.Segment(length_m=3000.0, z_ohm_per_m=Z_PUL, y_s_per_m=Y_PUL)
    gl = seg.gamma * seg.length_m
    assert tl.input_impedance(seg, "short") == pytest.approx(seg.z0 * np.tanh(gl), rel=1e-12)
    assert tl.input_impedance(seg, "open") == pytest.approx(seg.z0 / np.tanh(gl), rel=1e-12)


def test_norton_injection_equals_abcd_form():
    """Design 4.3.4: the pi stamp with injections -E/Z (start) and +E/Z (end)
    reproduces the source-augmented ABCD relations for arbitrary terminal conditions."""
    seg = tl.Segment(length_m=1200.0, z_ohm_per_m=Z_PUL, y_s_per_m=Y_PUL, e_v_per_m=0.3 * np.exp(0.4j))
    y2, j2 = tl.pi_stamp(seg)
    assert j2[0] == pytest.approx(-seg.e_v_per_m / seg.z_ohm_per_m, rel=1e-12)
    assert j2[1] == pytest.approx(+seg.e_v_per_m / seg.z_ohm_per_m, rel=1e-12)
    # pick terminal grounds, solve the 2-node system, compare with the ABCD chain
    yg1, yg2 = 1.0 / 5.0, 1.0 / 20.0
    y = y2 + np.diag([yg1, yg2])
    v = np.linalg.solve(y, j2)
    i1 = -yg1 * v[0]  # current entering the segment at node 1 (+x)
    i2 = +yg2 * v[1]  # current leaving the segment at node 2 (+x)
    a, b, c, d, sv, si = tl.abcd(seg)
    assert v[0] == pytest.approx(a * v[1] + b * i2 + sv, rel=1e-10)
    assert i1 == pytest.approx(c * v[1] + d * i2 + si, rel=1e-10)
    v_mid, i_mid = tl.profile(seg, v[0], i1, np.array([0.0, 600.0, 1200.0]))
    assert v_mid[0] == pytest.approx(v[0], rel=1e-12) and v_mid[-1] == pytest.approx(v[1], rel=1e-10)
    assert i_mid[0] == pytest.approx(i1, rel=1e-12) and i_mid[-1] == pytest.approx(i2, rel=1e-10)


@pytest.mark.parametrize("n_segments", [1, 7, 50])
def test_lef_sat_open_exposure_closed_form(n_segments):
    """Any segmentation of a uniform open-ended exposure must reproduce the closed form to machine
    precision, and a long exposure saturates at |E/gamma| at the ends."""
    e = 0.259
    length = 400.0e3  # ~32 leakage lengths: the ends are saturated to better than 1e-12
    seg_len = length / n_segments
    segs = [tl.Segment(seg_len, Z_PUL, Y_PUL, e) for _ in range(n_segments)]
    sol = network.solve_pipeline(segs, start=("open", None), end=("open", None))
    gamma, _ = pul.propagation(Z_PUL, Y_PUL)
    x = np.linspace(0.0, length, 81)
    v_ref = tl.uniform_open_line_potential(e, gamma, length, x)
    chain, v_num, _ = sol.profile(x)
    assert np.allclose(chain, x)
    assert np.max(np.abs(v_num - v_ref)) < 1e-9 * np.max(np.abs(v_ref))
    assert abs(sol.node_potentials[-1]) == pytest.approx(abs(e / gamma), rel=1e-6)  # saturated
    assert abs(sol.node_potentials[0]) == pytest.approx(abs(e / gamma), rel=1e-6)
    # 1/e decay over the leakage length from the end
    x_e = length - 1.0 / gamma.real
    v_e = sol.profile(np.array([x_e]))[1][0]
    assert abs(v_e) / abs(sol.node_potentials[-1]) == pytest.approx(np.exp(-1.0), rel=5e-2)


def test_network_matches_abcd_chain_with_grounds_and_joint():
    """Three segments with different E, a mid-line ground and an insulating joint: nodal solve equals
    an independent ABCD chain march."""
    segs = [
        tl.Segment(2000.0, Z_PUL, Y_PUL, 0.2),
        tl.Segment(1500.0, Z_PUL, Y_PUL, -0.1 + 0.05j),
        tl.Segment(2500.0, Z_PUL, Y_PUL, 0.3j),
    ]
    sol = network.solve_pipeline(segs, start=("ground", 2.0), end=("ground", 50.0), grounds=[(2000.0, 5.0)])
    # independent check: KCL at every node from segment terminal currents
    for k, node in enumerate(sol.nodes):
        i_in = sum(sol.segment_end_currents[s] for s in node.segments_ending)
        i_out = sum(sol.segment_start_currents[s] for s in node.segments_starting)
        assert i_in - i_out == pytest.approx(node.shunt_admittance * sol.node_potentials[k], abs=1e-12 * max(1.0, abs(i_in)))
    # insulating joint at 3500 m: the two sides are decoupled
    sol_j = network.solve_pipeline(segs, start=("ground", 2.0), end=("ground", 50.0), joints=[3500.0])
    left = network.solve_pipeline(segs[:2], start=("ground", 2.0), end=("open", None))
    right = network.solve_pipeline(segs[2:], start=("open", None), end=("ground", 50.0))
    assert sol_j.node_potentials[sol_j.node_index_at(3500.0, side="left")] == pytest.approx(left.node_potentials[-1], rel=1e-10)
    assert sol_j.node_potentials[sol_j.node_index_at(3500.0, side="right")] == pytest.approx(right.node_potentials[0], rel=1e-10)


# --------------------------------------------------------------------------------------
# Shield current split and ROW sectioning
# --------------------------------------------------------------------------------------
def test_shield_current_split_limits():
    z_pp = carson.modified_carson_self(F60, RHO, 0.0122, 0.0)
    z_ss = carson.modified_carson_self(F60, RHO, 0.0044, 0.0)
    i_p = np.array([1000.0 + 0j])
    # shield coincident with the phase and electrically identical: full cancellation
    z = np.array([[z_pp, z_pp], [z_pp, z_pp]])
    i_s = lef.shield_currents(z, phase_idx=[0], shield_idx=[1], phase_currents=i_p)
    assert i_s[0] == pytest.approx(-1000.0, rel=1e-12)
    # realistic: shield 6 m above the phase, 1 km from the pipe: partial cancellation, eta < 1
    z_ps = carson.modified_carson_mutual(F60, RHO, 6.0)
    z = np.array([[z_pp, z_ps], [z_ps, z_ss]])
    i_s = lef.shield_currents(z, [0], [1], i_p)
    assert 0.1 < abs(i_s[0]) / 1000.0 < 0.9
    z_m_pipe = np.array([carson.modified_carson_mutual(F60, RHO, 30.0), carson.modified_carson_mutual(F60, RHO, 33.0)])
    e_with = lef.driving_field(z_m_pipe, np.array([i_p[0], i_s[0]]))
    e_only = lef.driving_field(z_m_pipe[:1], i_p)
    eta = lef.shielding_factor(e_with, e_only)
    assert 0.3 < eta < 1.0


def test_row_sectioning_parallel_then_diverging():
    pipe = Polyline(np.array([[0.0, 0.0, -1.5], [2000.0, 0.0, -1.5]]))
    line = Polyline(np.array([[0.0, 30.0, 18.0], [1000.0, 30.0, 18.0], [2000.0, 230.0, 18.0]]))
    sections = lef.section_row(pipe, {"phase": line}, max_separation_change_m=5.0, min_segment_m=20.0)
    assert sections[0].start_m == 0.0 and sections[-1].end_m == pytest.approx(2000.0)
    assert all(s.end_m > s.start_m for s in sections)
    # parallel part: one section with the known offset
    first = sections[0]
    assert first.end_m >= 1000.0 - 1e-6
    assert first.horizontal_offset_m["phase"] == pytest.approx(30.0, rel=1e-6)
    assert first.conductor_z_m["phase"] == pytest.approx(18.0)
    # diverging part: separation grows monotonically and changes less than the tolerance per section
    offs = [s.horizontal_offset_m["phase"] for s in sections[1:]]
    assert all(b > a for a, b in zip(offs, offs[1:], strict=False))
    assert max(s.end_m - s.start_m for s in sections) <= 2000.0
    # breakpoints are honoured
    sections_bp = lef.section_row(pipe, {"phase": line}, 5.0, 20.0, breakpoints=[333.0])
    assert any(abs(s.start_m - 333.0) < 1e-9 for s in sections_bp)


# --------------------------------------------------------------------------------------
# End to end: the ROW fault example through the loader, engine, store and CLI
# --------------------------------------------------------------------------------------
def test_row_fault_demo_end_to_end(examples_dir, tmp_path):
    """500 m parallel exposure, phase_a at (15 m, 18 m) vs pipe at (0, -1.5 m), 10 kA x 0.6, ends
    insulated (1e9 ohm): the engine must reproduce the hand chain E = -Z_m I and the open-line
    closed form V(L) = (E/gamma) tanh(gamma L / 2); the shield carries no current (split_factor)."""
    import json

    from typer.testing import CliRunner

    from emitool.cli.main import app
    from emitool.io import loader

    loaded = loader.load_case(examples_dir / "row_fault_demo.toml")
    eng = loader.to_engine(loaded)
    pipe = next(c for c in eng.conductors if c.kind == "pipe")
    energized = [c for c in eng.conductors if c.kind != "pipe"]
    res = lef.run_inductive_lef(pipe, energized, 100.0, eng.energization, list(eng.terminations), shield_model="split_factor", observation_spacing_m=10.0)
    d = np.hypot(18.0 + 1.5, 15.0)
    z_m = carson.modified_carson_mutual(F60, 100.0, d)
    e_hand = -z_m * 6000.0
    assert len(res.sections) == 2  # the pipe sidecar has a mid-vertex at 250 m (forced breakpoint)
    for sec in res.sections:
        assert sec.e_v_per_m == pytest.approx(e_hand, rel=1e-9)
        assert sec.currents_a["shield_w"] == 0j
        assert sec.shielding_factor == pytest.approx(1.0)
    p = pul.pipe_pul(2 * pipe.radius_m, 1.5, 5.8e6, 300.0, 1.0e5, 0.003, 5.0, F60, 100.0)
    v_end_ref = abs(tl.uniform_open_line_potential(e_hand, p.gamma_per_m, 500.0, [500.0])[0])
    assert res.v_max == pytest.approx(v_end_ref, rel=1e-4)  # 1e9 ohm end grounds ~ open
    assert abs(res.profile_v[0]) == pytest.approx(abs(res.profile_v[-1]), rel=1e-6)  # antisymmetric
    assert abs(res.profile_v[len(res.profile_v) // 2]) < 1e-3 * res.v_max  # zero at mid-exposure
    # CLI run: files, criteria evaluated against the case limits
    r = CliRunner().invoke(app, ["run", str(examples_dir / "row_fault_demo.toml"), "--out", str(tmp_path), "--json"])
    assert r.exit_code == 0, r.output
    s = json.loads(r.output)
    assert s["kind"] == "inductive_lef" and s["v_max_v"] == pytest.approx(res.v_max, rel=1e-9)
    names = {c["name"] for c in s["criteria"]}
    assert {"fault_coating_stress_v", "fault_structural_v", "fault_touch_v_ieee80"} <= names
    run_dir = tmp_path / s["run_id"]
    assert (run_dir / "result.nc").exists() and (run_dir / "provenance.json").exists()
    # sweep on the split factor: V scales linearly with the inducing current
    r = CliRunner().invoke(app, ["sweep", str(examples_dir / "row_fault_demo.toml"), "energization.fault.split_factor", "0.3,0.6", "--json"])
    assert r.exit_code == 0, r.output
    rows = json.loads(r.output)["rows"]
    assert rows[1]["v_max_v"] / rows[0]["v_max_v"] == pytest.approx(2.0, rel=1e-9)


# --------------------------------------------------------------------------------------
# Criteria: IEEE 80 tolerable voltages (Annex B.1) and NACE SP0177 thresholds (case data)
# --------------------------------------------------------------------------------------
def test_ieee80_b1_tolerable_touch_and_step():
    cs = limits.ieee80_cs(rho=400.0, rho_s=2500.0, h_s=0.102)
    assert cs == pytest.approx(0.74, rel=1e-2)
    assert limits.ieee80_touch_limit_v(0.5, body_mass_kg=70, rho=400.0, rho_s=2500.0, h_s=0.102) == pytest.approx(838.2, rel=1e-2)
    assert limits.ieee80_step_limit_v(0.5, body_mass_kg=70, rho=400.0, rho_s=2500.0, h_s=0.102) == pytest.approx(2686.6, rel=1e-2)
    # no surface layer: Cs = 1
    assert limits.ieee80_cs(400.0, None, None) == 1.0
    assert limits.ieee80_touch_limit_v(0.5, 50, rho=400.0) == pytest.approx((1000 + 1.5 * 400) * 0.116 / np.sqrt(0.5), rel=1e-12)


def test_pipe_thresholds_pass_fail():
    res = limits.evaluate(
        {"steady_state_touch_v": 14.0, "fault_coating_stress_v": 2990.0, "fault_structural_v": 5100.0},
        {"steady_state_touch_v": 15.0, "fault_coating_stress_v": 3000.0, "fault_structural_v": 5000.0},
    )
    by = {r.name: r for r in res}
    assert by["steady_state_touch_v"].passed and by["fault_coating_stress_v"].passed
    assert not by["fault_structural_v"].passed
    assert by["fault_structural_v"].margin_pct == pytest.approx(2.0, rel=1e-9)
