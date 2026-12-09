"""Phase 8 part 2 acceptance: mitigation elements in the inductive LEF engine (closed forms and
consistency checks, documented tolerances).

(a) a distributed ribbon over the whole length of a uniform open line equals the open-line closed
    form with gamma' = sqrt(Z (Y + g_m)); g_m = 0 reduces to the unmitigated case;
(b) a ribbon over the first half equals a hand-built ABCD cascade of two uniform segments, KCL at
    the junction;
(c) a decoupler at the pipe end equals a Termination ground of the same resistance; a mid-length
    decoupler satisfies KCL (pipe current jump = V/R) and lowers |V| there;
(d) coupled ribbon: exact two-conductor pi stamp against the scalar stamps and an independent
    scalar assembly when the mutual is zero; bonds opened give the unmitigated pipe; many zero
    resistance bonds approach the distributed model; KCL at every bond; open ribbon ends;
(e) schema: one conductance source, chainages inside the pipe, unique names, a coupled ribbon
    outside the pipe steel (centre distance > pipe radius + ribbon radius) with a stated mu_r,
    clear messages.
"""

from __future__ import annotations

import numpy as np
import pytest

from emitool.engine import models as em
from emitool.engine.geometry import Polyline
from emitool.engine.lines import lef, network, pul, tl
from emitool.engine.lines import mitigation as mit
from emitool.io import loader, schema

Z_PUL = 0.10e-3 + 0.61e-3j
Y_PUL = 0.027e-3 + 0.015e-3j
F60 = 60.0


# --------------------------------------------------------------------------------------
# Helpers: a straight pipe beside one phase conductor (one ROW section, uniform E)
# --------------------------------------------------------------------------------------
def _straight_case(length_m: float = 2000.0, offset_m: float = 15.0):
    steel = em.Material(5.8e6, 300.0)
    pipe = em.Conductor(
        "pipe", "pipe", Polyline(np.array([[0.0, 0.0, -1.5], [length_m, 0.0, -1.5]])), 0.4318, 0.4318, steel,
        coating=em.Coating(1.0e5, 0.003, 5.0),
    )
    phase = em.Conductor("phase_a", "phase", Polyline(np.array([[0.0, offset_m, 18.0], [length_m, offset_m, 18.0]])), 0.0153, 0.0122, em.Material(3.5e7, 1.0))
    energization = em.EnergizationCase("steady_state", F60, (em.PhasorCurrent("phase_a", 1000.0, 0.0),))
    return pipe, [phase], energization


def _run(pipe, energized, energization, terminations=(), **kw):
    return lef.run_inductive_lef(pipe, energized, 100.0, energization, list(terminations), shield_model="given", observation_spacing_m=kw.pop("spacing", 25.0), **kw)


def _pipe_pul(pipe):
    return pul.pipe_pul(2 * pipe.radius_m, 1.5, 5.8e6, 300.0, 1.0e5, 0.003, 5.0, F60, 100.0)


# --------------------------------------------------------------------------------------
# (a) distributed ribbon over the whole length: closed form with gamma' = sqrt(Z (Y + g))
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("g_m", [0.0, 5.0e-4])
def test_distributed_ribbon_full_length_closed_form(g_m):
    pipe, energized, energization = _straight_case(2000.0)
    ribbon = mit.DistributedRibbon("zn", 0.0, 2000.0, g_m, "conductance_s_per_m")
    res = _run(pipe, energized, energization, mitigation=[ribbon])
    assert len(res.sections) == 1
    p = _pipe_pul(pipe)
    gamma_p, _ = pul.propagation(p.z_ohm_per_m, p.y_s_per_m + g_m)
    if g_m > 0:
        assert 0.5 < gamma_p.real * 2000.0 < 5.0  # leakage length comparable to L
    e = res.sections[0].e_v_per_m
    v_ref = tl.uniform_open_line_potential(e, gamma_p, 2000.0, res.profile_x_m)
    assert np.max(np.abs(res.profile_v - v_ref)) < 1e-9 * np.max(np.abs(v_ref))
    # g_m = 0 is the unmitigated solve
    if g_m == 0.0:
        base = _run(pipe, energized, energization)
        assert np.allclose(res.profile_v, base.profile_v, rtol=1e-12, atol=0.0)
    # element bookkeeping: the net ribbon current to earth is int g V dx, which cancels for the
    # antisymmetric open-line profile; ground the start to make it finite and check it by Simpson
    # on the engine's own 1 m profile (gross = sum of the piece magnitudes >= |net|)
    el = res.mitigation[0]
    assert el.name == "zn" and el.kind == "ribbon" and el.model == "distributed"
    assert abs(el.current_to_earth_a) < 1e-9 * max(1.0, el.current_to_earth_gross_a)
    from scipy.integrate import simpson

    res_g = _run(pipe, energized, energization, [em.Termination("pipe", "start", "ground", 1.0)], mitigation=[ribbon], spacing=1.0)
    i_ref = g_m * simpson(res_g.profile_v, x=res_g.profile_x_m)
    el_g = res_g.mitigation[0]
    assert el_g.current_to_earth_a == pytest.approx(i_ref, abs=1e-6 * max(1.0, abs(i_ref)))
    assert el_g.current_to_earth_gross_a >= abs(el_g.current_to_earth_a) - 1e-12
    if g_m > 0:
        assert abs(i_ref) > 1.0


# --------------------------------------------------------------------------------------
# (b) ribbon over the first half: hand-built ABCD cascade, KCL at the junction
# --------------------------------------------------------------------------------------
def test_distributed_ribbon_half_length_matches_abcd_cascade():
    e = 0.25 * np.exp(0.3j)
    g_m = 4.0e-4
    length = 3000.0
    seg = tl.Segment(length, Z_PUL, Y_PUL, e)
    ribbon = mit.DistributedRibbon("half", 0.0, 1500.0, g_m)
    segs = mit.apply_distributed_ribbons([seg], [ribbon])
    assert len(segs) == 2 and segs[0].y_s_per_m == pytest.approx(Y_PUL + g_m) and segs[1].y_s_per_m == Y_PUL
    assert segs[0].end_m == pytest.approx(1500.0) and segs[1].start_m == pytest.approx(1500.0)
    sol = network.solve_pipeline(segs)
    # hand cascade: unknowns V1, Vm, Im, V2 with I1 = 0 and I2 = 0
    a1, b1, c1, d1, sv1, si1 = tl.abcd(tl.Segment(1500.0, Z_PUL, Y_PUL + g_m, e))
    a2, b2, c2, d2, sv2, si2 = tl.abcd(tl.Segment(1500.0, Z_PUL, Y_PUL, e))
    m = np.array(
        [
            [1.0, -a1, -b1, 0.0],  # V1 = a1 Vm + b1 Im + sv1
            [0.0, c1, d1, 0.0],  # 0 = c1 Vm + d1 Im + si1
            [0.0, 1.0, 0.0, -a2],  # Vm = a2 V2 + sv2
            [0.0, 0.0, 1.0, -c2],  # Im = c2 V2 + si2
        ],
        dtype=complex,
    )
    rhs = np.array([sv1, -si1, sv2, si2], dtype=complex)
    v1, vm, im, v2 = np.linalg.solve(m, rhs)
    scale = max(abs(v1), abs(v2))
    assert sol.node_potentials[sol.node_index_at(0.0)] == pytest.approx(v1, abs=1e-10 * scale)
    assert sol.node_potentials[sol.node_index_at(1500.0)] == pytest.approx(vm, abs=1e-10 * scale)
    assert sol.node_potentials[sol.node_index_at(length)] == pytest.approx(v2, abs=1e-10 * scale)
    # KCL at the junction: the current leaving the first part equals the current entering the second
    k_mid = sol.node_index_at(1500.0)
    i_in = sum(sol.segment_end_currents[s] for s in sol.nodes[k_mid].segments_ending)
    i_out = sum(sol.segment_start_currents[s] for s in sol.nodes[k_mid].segments_starting)
    assert i_in == pytest.approx(i_out, abs=1e-12 * max(1.0, abs(i_in)))
    assert i_in == pytest.approx(im, abs=1e-10 * max(1.0, abs(im)))


# --------------------------------------------------------------------------------------
# (c) decouplers: equal to a Termination ground at the end; KCL at mid-length
# --------------------------------------------------------------------------------------
def test_decoupler_at_end_equals_termination_ground():
    pipe, energized, energization = _straight_case(1500.0)
    r = 2.5
    ref = _run(pipe, energized, energization, [em.Termination("pipe", "end", "ground", r)])
    dec = _run(pipe, energized, energization, [em.Termination("pipe", "end", "open")], mitigation=[mit.Decoupler("ssd", 1500.0, r)])
    assert np.allclose(dec.profile_v, ref.profile_v, rtol=1e-12, atol=0.0)
    assert np.allclose(dec.profile_i, ref.profile_i, rtol=1e-12, atol=0.0)
    el = dec.mitigation[0]
    assert el.kind == "decoupler" and el.resistance_ohm == r
    assert el.current_to_earth_a == pytest.approx(dec.profile_v[-1] / r, rel=1e-12)
    # start of the pipe as well (chainage 0 is allowed)
    ref0 = _run(pipe, energized, energization, [em.Termination("pipe", "start", "ground", r)])
    dec0 = _run(pipe, energized, energization, mitigation=[mit.Decoupler("ssd0", 0.0, r)])
    assert np.allclose(dec0.profile_v, ref0.profile_v, rtol=1e-12, atol=0.0)


def test_decoupler_mid_length_kcl_and_reduction():
    pipe, energized, energization = _straight_case(2000.0)
    base = _run(pipe, energized, energization)
    r = 1.0
    at = 1350.0
    res = _run(pipe, energized, energization, mitigation=[mit.Decoupler("mid", at, r)])
    sol = res.solution
    k = sol.node_index_at(at)
    v_node = sol.node_potentials[k]
    i_in = sum(sol.segment_end_currents[s] for s in sol.nodes[k].segments_ending)
    i_out = sum(sol.segment_start_currents[s] for s in sol.nodes[k].segments_starting)
    assert i_in - i_out == pytest.approx(v_node / r, rel=1e-10)
    assert res.mitigation[0].current_to_earth_a == pytest.approx(v_node / r, rel=1e-12)
    v_base_at = base.solution.profile(np.array([at]))[1][0]
    assert abs(v_node) < 0.2 * abs(v_base_at)
    # a single off-centre ground shifts the potential zero: |V| at the far end rises (physics, not a
    # defect), so only the local reduction is asserted here


# --------------------------------------------------------------------------------------
# (d) coupled ribbon: the exact two-conductor pi stamp and the two-line solve
# --------------------------------------------------------------------------------------
def _assert_raw_blocks_symmetric(cs: tl.CoupledSegment, yc: np.ndarray) -> None:
    """Rebuild Y_c coth(Gamma l) and -Y_c csch(Gamma l) from the modes without the averaging
    step of ``tl.coupled_pi_stamp`` (which makes the assembled matrix symmetric by construction)
    and check that they are symmetric on their own and are what the stamp holds."""
    gamma, t, tinv = tl._modes(cs.z_ohm_per_m, cs.y_s_per_m)
    gl = gamma * cs.length_m
    y_c = np.linalg.solve(cs.z_ohm_per_m, t @ np.diag(gamma) @ tinv)
    y11_raw = y_c @ (t @ np.diag(1.0 / np.tanh(gl)) @ tinv)
    y12_raw = -y_c @ (t @ np.diag(1.0 / np.sinh(gl)) @ tinv)
    scale = np.max(np.abs(y11_raw))
    assert np.max(np.abs(y11_raw - y11_raw.T)) < 1e-12 * scale
    assert np.max(np.abs(y12_raw - y12_raw.T)) < 1e-12 * scale
    n = cs.n
    assert np.allclose(yc[:n, :n], y11_raw, rtol=0.0, atol=1e-12 * scale)
    assert np.allclose(yc[:n, n:], y12_raw, rtol=0.0, atol=1e-12 * scale)
    assert np.allclose(yc[n:, :n], y12_raw, rtol=0.0, atol=1e-12 * scale)
    assert np.allclose(yc[n:, n:], y11_raw, rtol=0.0, atol=1e-12 * scale)


def test_coupled_pi_stamp_reduces_to_scalar_stamps_without_mutual():
    z = np.array([[Z_PUL, 0.0], [0.0, 0.3e-3 + 0.5e-3j]])
    y = np.diag([Y_PUL, 2.0e-3 + 0j])
    e = np.array([0.2 + 0.1j, 0.15 - 0.05j])
    cs = tl.CoupledSegment(800.0, z, y, e)
    yc, jc = tl.coupled_pi_stamp(cs)
    assert yc.shape == (4, 4)
    _assert_raw_blocks_symmetric(cs, yc)
    for c in range(2):
        ys, js = tl.pi_stamp(tl.Segment(800.0, z[c, c], y[c, c], e[c]))
        idx = [c, 2 + c]
        assert np.allclose(yc[np.ix_(idx, idx)], ys, rtol=1e-12, atol=0.0)
        assert np.allclose(jc[idx], js, rtol=1e-12, atol=0.0)
        other = [1 - c, 3 - c]
        assert np.allclose(yc[np.ix_(idx, other)], 0.0, atol=1e-18)
    # with a mutual: the raw products Y_c coth(Gamma l) and Y_c csch(Gamma l) are symmetric before
    # the stamp averages them (the stamp's symmetrisation is therefore a no-op), and the Norton
    # injection is Z^-1 E
    z[0, 1] = z[1, 0] = 0.05e-3 + 0.35e-3j
    cs = tl.CoupledSegment(800.0, z, y, e)
    yc, jc = tl.coupled_pi_stamp(cs)
    _assert_raw_blocks_symmetric(cs, yc)
    j = np.linalg.solve(z, e)
    assert np.allclose(jc, np.concatenate([-j, j]), rtol=1e-12, atol=0.0)
    # the profile reproduces the terminal state at both ends
    v1, v2 = np.array([3.0 + 1j, -2.0 + 0.5j]), np.array([-1.0 + 2j, 0.4 - 0.2j])
    i1, i2 = tl.coupled_terminal_currents(cs, v1, v2)
    vv, ii = tl.coupled_profile(cs, v1, i1, np.array([0.0, 800.0]))
    assert np.allclose(vv[0], v1, rtol=1e-12) and np.allclose(vv[1], v2, rtol=1e-9)
    assert np.allclose(ii[0], i1, rtol=1e-12) and np.allclose(ii[1], i2, rtol=1e-9)


def test_coupled_solve_without_mutual_equals_independent_scalar_assembly():
    """Z_m = 0: pipe and ribbon interact through the bonds only; an independent scalar nodal
    assembly (pipe pi stamps, ribbon pi stamps, bond conductances) must agree to 1e-10."""
    seg_len = 300.0
    e_p, e_r = 0.2 * np.exp(0.5j), 0.12 * np.exp(-0.2j)
    z_r, g_r = 0.25e-3 + 0.45e-3j, 3.0e-3
    segs = [tl.Segment(seg_len, Z_PUL, Y_PUL, e_p) for _ in range(4)]
    bonds = ((300.0, 0.5), (900.0, 2.0))
    line = network.CoupledLine(300.0, 900.0, z_r, 0j, g_r, ((300.0, 900.0, e_r),), bonds)
    sol = network.solve_coupled_lines(segs, [line], start=("ground", 4.0), end=("open", None), max_gamma_length=1e9)
    # independent assembly: pipe nodes 0..4 at 0, 300, ..., 1200; ribbon nodes 5, 6, 7 at 300, 600, 900
    n = 8
    yg = np.zeros((n, n), dtype=complex)
    jg = np.zeros(n, dtype=complex)
    for k in range(4):
        ys, js = tl.pi_stamp(tl.Segment(seg_len, Z_PUL, Y_PUL, e_p))
        idx = [k, k + 1]
        yg[np.ix_(idx, idx)] += ys
        jg[idx] += js
    for k in range(2):
        ys, js = tl.pi_stamp(tl.Segment(seg_len, z_r, g_r, e_r))
        idx = [5 + k, 6 + k]
        yg[np.ix_(idx, idx)] += ys
        jg[idx] += js
    yg[0, 0] += 1.0 / 4.0
    for (p, r), rb in zip([(1, 5), (3, 7)], [0.5, 2.0], strict=True):
        yg[p, p] += 1.0 / rb
        yg[r, r] += 1.0 / rb
        yg[p, r] -= 1.0 / rb
        yg[r, p] -= 1.0 / rb
    v = np.linalg.solve(yg, jg)
    scale = np.max(np.abs(v))
    for k, x in enumerate([0.0, 300.0, 600.0, 900.0, 1200.0]):
        assert sol.node_potentials[sol.node_index_at(x)] == pytest.approx(v[k], abs=1e-10 * scale)
    rib = sol.lines[0]
    assert np.allclose(rib.node_chainage_m, [300.0, 600.0, 900.0])
    assert np.allclose(rib.node_potentials, v[5:8], rtol=0.0, atol=1e-10 * scale)
    # bond currents (pipe to ribbon) and KCL at every bond node
    for b, (p, r) in enumerate([(1, 5), (3, 7)]):
        assert rib.bond_currents_a[b] == pytest.approx((v[p] - v[r]) / bonds[b][1], rel=1e-10)
    # the ribbon ends are open: the only current entering the first ribbon piece is the bond current
    # at that end, and the last piece delivers its current into the end bond
    assert rib.segment_start_currents[0] == pytest.approx(rib.bond_currents_a[0], rel=1e-10)
    assert rib.segment_end_currents[-1] == pytest.approx(-rib.bond_currents_a[1], rel=1e-10)
    # current to earth of the ribbon = sum of the segment shunt currents = int g V dx
    assert rib.current_to_earth_a == pytest.approx(np.sum(rib.segment_start_currents - rib.segment_end_currents), rel=1e-12)
    # profiles: the pipe profile at the nodes and the ribbon profile at its nodes
    xs, vp, _ = sol.profile(np.array([0.0, 450.0, 900.0]))
    assert vp[0] == pytest.approx(v[0], abs=1e-10 * scale) and vp[2] == pytest.approx(v[3], abs=1e-10 * scale)
    xr, vr, ir = sol.line_profile(0, np.array([300.0, 600.0, 900.0]))
    assert np.allclose(vr, v[5:8], atol=1e-10 * scale)


def test_coupled_kcl_at_bonds_with_mutual():
    """With the mutual impedance on, KCL must hold at every bond node on both lines and the ribbon
    ends must be open."""
    length = 2000.0
    segs = [tl.Segment(500.0, Z_PUL, Y_PUL, 0.2 + 0.05j) for _ in range(4)]
    z_r, z_m, g_r = 0.25e-3 + 0.45e-3j, 0.05e-3 + 0.33e-3j, 3.0e-3
    bonds = tuple((x, 0.8) for x in (750.0, 1000.0, 1250.0))  # strictly inside: the ribbon ends are free
    line = network.CoupledLine(500.0, 1500.0, z_r, z_m, g_r, ((500.0, 1500.0, 0.16 + 0.04j),), bonds)
    sol = network.solve_coupled_lines(segs, [line], start=("ground", 3.0), end=("ground", 10.0))
    rib = sol.lines[0]
    assert sol.length_m == pytest.approx(length)
    for b, xb in enumerate(rib.bond_chainage_m):
        k = sol.node_index_at(xb)
        node = sol.nodes[k]
        i_in = sum(sol.segment_end_currents[s] for s in node.segments_ending)
        i_out = sum(sol.segment_start_currents[s] for s in node.segments_starting)
        i_bond = rib.bond_currents_a[b]
        assert i_in - i_out == pytest.approx(i_bond + node.shunt_admittance * sol.node_potentials[k], abs=1e-12 * max(1.0, abs(i_in)))
        kr = int(np.argmin(np.abs(rib.node_chainage_m - xb)))
        v_r = rib.node_potentials[kr]
        assert i_bond == pytest.approx((sol.node_potentials[k] - v_r) / 0.8, rel=1e-10)
        r_in = sum(rib.segment_end_currents[s] for s in rib.segments_ending[kr])
        r_out = sum(rib.segment_start_currents[s] for s in rib.segments_starting[kr])
        assert r_in - r_out == pytest.approx(-i_bond, abs=1e-12 * max(1.0, abs(i_bond)))
    i_scale = np.max(np.abs(sol.segment_start_currents))
    assert abs(rib.segment_start_currents[0]) < 1e-10 * i_scale  # open ribbon ends
    assert abs(rib.segment_end_currents[-1]) < 1e-10 * i_scale
    # the two-line solve with the ribbon range split by extra breakpoints gives the same answer
    sol2 = network.solve_coupled_lines(segs, [line], start=("ground", 3.0), end=("ground", 10.0), grounds=[(750.0, 1e9)])
    x = np.linspace(0.0, length, 41)
    assert np.allclose(sol.profile(x)[1], sol2.profile(x)[1], rtol=1e-8)
    assert np.allclose(sol.line_profile(0, x)[1], sol2.line_profile(0, x)[1], rtol=1e-8)


def test_coupled_zero_resistance_bonds_approach_distributed_model():
    """The distributed model is the limit in which the ribbon carries no longitudinal current and
    sits at the pipe potential everywhere. Numerically: zero resistance bonds every 10 m and a
    ribbon whose series impedance is large against the pipe's (so no loop current circulates
    through pipe and ribbon) while gamma_r dx = sqrt(Z_r g) dx stays small (so the ribbon potential
    does not sag between bonds); no own EMF and no mutual. Stated band: 1 % (the sag error is
    O((gamma_r dx)^2 / 8) ~ 0.3 % here, the loop current ~ 0.1 %)."""
    length = 2000.0
    g_r = 4.0e-4
    e = 0.25
    segs = [tl.Segment(length, Z_PUL, Y_PUL, e)]
    dx = 10.0
    bonds = tuple((x, 0.0) for x in np.arange(0.0, length + 1e-9, dx))
    z_r = 1000.0 * Z_PUL
    assert abs(np.sqrt(z_r * g_r)) * dx < 0.2
    line = network.CoupledLine(0.0, length, z_r, 0j, g_r, ((0.0, length, 0j),), bonds)
    start = ("ground", 1.0)  # a start ground makes the net current to earth finite (not antisymmetric)
    sol = network.solve_coupled_lines(segs, [line], start=start)
    ref = network.solve_pipeline(mit.apply_distributed_ribbons(segs, [mit.DistributedRibbon("d", 0.0, length, g_r)]), start=start)
    x = np.linspace(0.0, length, 101)
    v_c = sol.profile(x)[1]
    v_d = ref.profile(x)[1]
    assert np.max(np.abs(v_c - v_d)) < 1e-2 * np.max(np.abs(v_d))
    # merged nodes: the ribbon potential equals the pipe potential at every bond
    rib = sol.lines[0]
    for xb in rib.bond_chainage_m:
        k = sol.node_index_at(xb)
        kr = int(np.argmin(np.abs(rib.node_chainage_m - xb)))
        assert rib.node_potentials[kr] == pytest.approx(sol.node_potentials[k], rel=1e-12)
    # the ribbon current to earth is the fraction g / (Y + g) of the whole shunt current within the band
    tot = np.sum(ref.segment_start_currents - ref.segment_end_currents) * g_r / (Y_PUL + g_r)
    assert abs(tot) > 1.0
    assert rib.current_to_earth_a == pytest.approx(tot, rel=2e-2)


def test_coupled_ribbon_engine_open_bonds_and_mutual_off_gives_unmitigated():
    """Engine level: bond resistance 1e12 ohm and the pipe-ribbon mutual switched off reproduce the
    unmitigated pipe to 1e-9; with the mutual on, the unbonded grounded ribbon still shields the
    pipe (it is a grounded parallel conductor), so |V|max drops and the ribbon carries current."""
    pipe, energized, energization = _straight_case(2000.0)
    base = _run(pipe, energized, energization)
    zinc = em.Material(1.67e7, 1.0)
    # ribbon 1.0 m beside the pipe axis at 1.2 m depth: centre distance hypot(1.0, 0.3) = 1.044 m,
    # outside the 0.4318 m pipe radius plus the 0.008 m ribbon radius
    common = dict(start_m=0.0, end_m=2000.0, conductance_s_per_m=2.0e-3, radius_m=0.008, depth_m=1.2, offset_m=1.0, sigma_c_s_per_m=zinc.sigma_c_s_per_m, mu_r=zinc.mu_r)
    rib_off = mit.CoupledRibbon("zn", bond_resistance_ohm=1e12, bond_chainages_m=(0.0, 1000.0, 2000.0), mutual_coupling=False, **common)
    res = _run(pipe, energized, energization, mitigation=[rib_off])
    assert np.max(np.abs(res.profile_v - base.profile_v)) < 1e-9 * base.v_max
    el = res.mitigation[0]
    assert el.model == "coupled" and el.ribbon_x_m is not None and el.ribbon_v is not None
    assert np.max(np.abs(el.bond_currents_a)) < 1e-9 * np.max(np.abs(res.profile_i))
    rib_on = mit.CoupledRibbon("zn", bond_resistance_ohm=1e12, bond_chainages_m=(0.0, 1000.0, 2000.0), mutual_coupling=True, **common)
    res_on = _run(pipe, energized, energization, mitigation=[rib_on])
    assert res_on.v_max < base.v_max
    assert abs(res_on.mitigation[0].current_to_earth_a) > 0.0
    # bonded ribbon (0.05 ohm every 100 m): |V|max drops below the unmitigated value and, for this
    # geometry (ribbon centre 1.04 m from the pipe axis, small against the Carson earth-return
    # depth of about 850 m at 100 ohm-m and 60 Hz, so its EMF and earth-return impedance are close
    # to the pipe's), lands within 3 % of the distributed model with the same conductance (stated
    # band; the computed difference is about 1.1 %, and it grows with the offset: 1.5 % at 2 m)
    rib_b = mit.CoupledRibbon("zn", bond_resistance_ohm=0.05, bond_spacing_m=100.0, mutual_coupling=True, **common)
    res_b = _run(pipe, energized, energization, mitigation=[rib_b])
    res_d = _run(pipe, energized, energization, mitigation=[mit.DistributedRibbon("d", 0.0, 2000.0, 2.0e-3)])
    assert res_b.v_max < base.v_max
    assert res_b.v_max == pytest.approx(res_d.v_max, rel=3e-2)
    assert res_b.v_max != pytest.approx(res_d.v_max, rel=1e-3)  # the two models are not the same solve
    s = res_b.mitigation[0].summary()
    assert len(s["bonds"]["chainage_m"]) == 21 and s["current_to_earth_gross_a"] > 0.0
    assert s["conductance_source"] == "conductance_s_per_m" and len(s["ribbon_profile"]["chainage_m"]) == len(res_b.mitigation[0].ribbon_x_m)


# --------------------------------------------------------------------------------------
# conductance sources and Sunde
# --------------------------------------------------------------------------------------
def test_ribbon_conductance_sources():
    from emitool.engine.grounding.greens import horizontal_wire_resistance_sunde

    g, src = mit.ribbon_conductance(500.0, conductance_s_per_m=2.0e-3)
    assert (g, src) == (2.0e-3, "conductance_s_per_m")
    g, src = mit.ribbon_conductance(500.0, resistance_to_earth_ohm=0.5)
    assert g == pytest.approx(1.0 / (0.5 * 500.0)) and src == "resistance_to_earth_ohm"
    g, src = mit.ribbon_conductance(500.0, radius_m=0.01, depth_m=1.0, rho_ohm_m=100.0)
    r = horizontal_wire_resistance_sunde(100.0, 500.0, 0.01, 1.0)
    assert g == pytest.approx(1.0 / (r * 500.0)) and src == "sunde"
    with pytest.raises(ValueError, match="exactly one"):
        mit.ribbon_conductance(500.0, conductance_s_per_m=1e-3, resistance_to_earth_ohm=1.0)
    with pytest.raises(ValueError, match="exactly one"):
        mit.ribbon_conductance(500.0)
    with pytest.raises(ValueError, match="rho"):
        mit.ribbon_conductance(500.0, radius_m=0.01, depth_m=1.0)
    soil = em.SoilModel((100.0, 300.0, 50.0), (2.5, 10.0))
    assert mit.rho_at_depth(soil, 1.0) == 100.0 and mit.rho_at_depth(soil, 2.5) == 300.0
    assert mit.rho_at_depth(soil, 5.0) == 300.0 and mit.rho_at_depth(soil, 50.0) == 50.0
    assert mit.bond_chainages(100.0, 400.0, 100.0) == (100.0, 200.0, 300.0, 400.0)
    assert mit.bond_chainages(0.0, 250.0, 100.0) == (0.0, 100.0, 200.0, 250.0)


def test_engine_checks_against_pipe_length():
    pipe, energized, energization = _straight_case(1000.0)
    with pytest.raises(ValueError, match="pipe"):
        _run(pipe, energized, energization, mitigation=[mit.Decoupler("d", 1200.0, 1.0)])
    with pytest.raises(ValueError, match="pipe"):
        _run(pipe, energized, energization, mitigation=[mit.DistributedRibbon("r", 500.0, 1500.0, 1e-3)])
    with pytest.raises(ValueError, match="start_m"):
        _run(pipe, energized, energization, mitigation=[mit.DistributedRibbon("r", 500.0, 400.0, 1e-3)])
    with pytest.raises(ValueError, match="unique"):
        _run(pipe, energized, energization, mitigation=[mit.Decoupler("d", 100.0, 1.0), mit.Decoupler("d", 200.0, 1.0)])


def test_engine_refuses_coupled_ribbon_inside_pipe_wall_and_zero_conductance():
    """The pipe of the straight case has radius 0.4318 m at 1.5 m depth. A ribbon at offset 0.3 m
    and depth 1.2 m has its centre hypot(0.3, 0.3) = 0.424 m from the pipe axis, inside the steel;
    the same ribbon at 1.0 m offset clears it. A coupled ribbon with g = 0 makes the 2 x 2
    admittance singular and is refused with a message instead of a ZeroDivisionError."""
    pipe, energized, energization = _straight_case(1000.0)
    kw = dict(start_m=0.0, end_m=1000.0, radius_m=0.008, depth_m=1.2, sigma_c_s_per_m=1.67e7, mu_r=1.0, bond_resistance_ohm=0.05, bond_spacing_m=100.0)
    inside = mit.CoupledRibbon("zn", conductance_s_per_m=2.0e-3, offset_m=0.3, **kw)
    with pytest.raises(ValueError, match=r"inside the pipe steel.*0\.4318 \+ 0\.008"):
        _run(pipe, energized, energization, mitigation=[inside])
    # the check is also available without the engine, with a scalar depth or a (chainage, depth) profile
    with pytest.raises(ValueError, match="0.4243"):
        mit.check_mitigation([inside], 1000.0, pipe_radius_m=0.4318, pipe_depth_m=1.5)
    with pytest.raises(ValueError, match="inside the pipe steel"):
        mit.check_mitigation([inside], 1000.0, pipe_radius_m=0.4318, pipe_depth_m=(np.array([0.0, 1000.0]), np.array([1.5, 1.5])))
    mit.check_mitigation([inside], 1000.0)  # without the pipe geometry only the chainages are checked
    assert mit.coupled_ribbon_clearance_m(inside, 1.5) == pytest.approx(np.hypot(0.3, 0.3))
    # a pipe that dips to 3 m between 400 and 600 m: the ribbon at 2.5 m depth beside it is checked
    # against the depths inside its own range only
    profile = (np.array([0.0, 400.0, 600.0, 1000.0]), np.array([1.5, 3.0, 3.0, 1.5]))
    assert np.allclose(mit.pipe_depths_in_range(*profile, 0.0, 200.0), [1.5, 2.25])
    assert np.allclose(mit.pipe_depths_in_range(*profile, 0.0, 1000.0), [1.5, 1.5, 3.0, 3.0])
    deep = mit.CoupledRibbon("deep", conductance_s_per_m=2.0e-3, offset_m=0.3, depth_m=2.9, radius_m=0.008, start_m=0.0, end_m=200.0, sigma_c_s_per_m=1.67e7, mu_r=1.0, bond_resistance_ohm=0.05, bond_spacing_m=100.0)
    mit.check_mitigation([deep], 1000.0, pipe_radius_m=0.4318, pipe_depth_m=profile)  # 1.43 m from the shallow pipe
    with pytest.raises(ValueError, match="inside the pipe steel"):
        mit.check_mitigation([mit.CoupledRibbon("deep", conductance_s_per_m=2.0e-3, offset_m=0.3, depth_m=2.9, radius_m=0.008, start_m=0.0, end_m=500.0, sigma_c_s_per_m=1.67e7, mu_r=1.0, bond_resistance_ohm=0.05, bond_spacing_m=100.0)], 1000.0, pipe_radius_m=0.4318, pipe_depth_m=profile)
    clear = mit.CoupledRibbon("zn", conductance_s_per_m=2.0e-3, offset_m=1.0, **kw)
    res = _run(pipe, energized, energization, mitigation=[clear])
    assert res.mitigation[0].model == "coupled"
    zero = mit.CoupledRibbon("zn", conductance_s_per_m=0.0, offset_m=1.0, **kw)
    with pytest.raises(ValueError, match="conductance_s_per_m > 0"):
        _run(pipe, energized, energization, mitigation=[zero])
    # the distributed model keeps g = 0 as the unmitigated limit
    _run(pipe, energized, energization, mitigation=[mit.DistributedRibbon("d", 0.0, 1000.0, 0.0)])


# --------------------------------------------------------------------------------------
# (e) schema and loader
# --------------------------------------------------------------------------------------
def _demo(examples_dir):
    return loader.read_toml(examples_dir / "row_steady_state_demo.toml")


def _errors(data) -> str:
    return " | ".join(e["msg"] for e in schema.validation_errors(data))


def test_schema_ribbon_conductance_sources_and_messages(examples_dir):
    base = _demo(examples_dir)
    ok = {**base, "mitigation": [{"name": "zn", "kind": "ribbon", "model": "distributed", "start_m": 0.0, "end_m": 250.0, "conductance_s_per_m": 2e-3}]}
    assert schema.validation_errors(ok) == []
    two = {**base, "mitigation": [{**ok["mitigation"][0], "resistance_to_earth_ohm": 1.0}]}
    assert "exactly one" in _errors(two)
    none = {**base, "mitigation": [{"name": "zn", "kind": "ribbon", "model": "distributed", "start_m": 0.0, "end_m": 250.0}]}
    assert "exactly one" in _errors(none)
    geom_half = {**base, "mitigation": [{"name": "zn", "kind": "ribbon", "model": "distributed", "start_m": 0.0, "end_m": 250.0, "radius_m": 0.01}]}
    assert "depth_m" in _errors(geom_half)
    bad_range = {**base, "mitigation": [{**ok["mitigation"][0], "start_m": 300.0}]}
    assert "end_m" in _errors(bad_range)
    dup = {**base, "mitigation": [ok["mitigation"][0], {"name": "zn", "kind": "decoupler", "chainage_m": 0.0, "resistance_ohm": 2.0}]}
    assert "unique" in _errors(dup)
    dec_bad = {**base, "mitigation": [{"name": "ssd", "kind": "decoupler", "chainage_m": 0.0}]}
    assert "resistance_ohm" in _errors(dec_bad)
    dec_ribbon_fields = {**base, "mitigation": [{"name": "ssd", "kind": "decoupler", "chainage_m": 0.0, "resistance_ohm": 2.0, "start_m": 0.0}]}
    assert "start_m" in _errors(dec_ribbon_fields)
    coupled_ok = {**base, "mitigation": [{"name": "zn", "kind": "ribbon", "model": "coupled", "start_m": 0.0, "end_m": 250.0, "radius_m": 0.008, "depth_m": 1.2, "offset_m": 1.0, "material": {"sigma_c": 1.67e7, "mu_r": 1.0}, "bond_resistance_ohm": 0.05, "bond_spacing_m": 50.0}]}
    assert schema.validation_errors(coupled_ok) == []
    both_bonds = {**base, "mitigation": [{**coupled_ok["mitigation"][0], "bond_chainages_m": [0.0, 250.0]}]}
    assert "bond" in _errors(both_bonds)
    no_offset = {**base, "mitigation": [{k: v for k, v in coupled_ok["mitigation"][0].items() if k != "offset_m"}]}
    assert "offset_m" in _errors(no_offset)
    # the ribbon metal is an engineering input: mu_r must be stated (no inherited default)
    no_mu = {**base, "mitigation": [{**coupled_ok["mitigation"][0], "material": {"sigma_c": 7.0e6}}]}
    errs = schema.validation_errors(no_mu)
    assert len(errs) == 1 and errs[0]["loc"] == "mitigation.0.material.mu_r" and errs[0]["type"] == "missing"
    # the demo pipe comes from a sidecar file, so the schema cannot place the ribbon against it;
    # with an inline pipe geometry (34-in pipe at 1.5 m) a ribbon 0.3 m beside the axis at 1.2 m
    # depth (centre distance 0.424 m) is refused with the pipe radius plus ribbon radius named
    inline_pipe = [dict(c, geometry={"points_m": [[0.0, 0.0, -1.5], [250.0, 0.0, -1.5], [500.0, 0.0, -1.5]]}, geometry_file=None) if c["kind"] == "pipe" else c for c in base["conductors"]]
    inline_pipe = [{k: v for k, v in c.items() if v is not None} for c in inline_pipe]
    inside = {**base, "conductors": inline_pipe, "mitigation": [{**coupled_ok["mitigation"][0], "offset_m": 0.3}]}
    msg = _errors(inside)
    assert "inside the pipe steel" in msg and "0.4318 + 0.008" in msg and "0.4243" in msg
    assert schema.validation_errors({**inside, "mitigation": coupled_ok["mitigation"]}) == []
    # a vertical offset alone counts as well: directly above the pipe at 0.9 m depth is 0.6 m away
    above = {**inside, "mitigation": [{**coupled_ok["mitigation"][0], "offset_m": 0.05, "depth_m": 0.9}]}
    assert schema.validation_errors(above) == []
    touching = {**inside, "mitigation": [{**coupled_ok["mitigation"][0], "offset_m": 0.05, "depth_m": 1.1}]}
    assert "inside the pipe steel" in _errors(touching)
    wrong_mode = {**base, "analysis": {**base["analysis"], "mode": "fault_distribution"}, "mitigation": ok["mitigation"]}
    assert "mitigation" in _errors(wrong_mode)


def test_loader_resolves_mitigation_and_checks_pipe_length(examples_dir, tmp_path):
    import shutil

    from emitool.io.tomlw import dump_toml

    base = _demo(examples_dir)
    shutil.copy(examples_dir / "row_fault_demo_pipe.csv", tmp_path / "row_fault_demo_pipe.csv")
    good = {**base, "mitigation": [
        {"name": "zn", "kind": "ribbon", "model": "distributed", "start_m": 100.0, "end_m": 400.0, "radius_m": 0.01, "depth_m": 1.0},
        {"name": "ssd_end", "kind": "decoupler", "chainage_m": 500.0, "resistance_ohm": 2.0},
    ]}
    p = tmp_path / "good.toml"
    p.write_text(dump_toml(good), encoding="utf-8")
    eng = loader.to_engine(loader.load_case(p))
    els = eng.extras["mitigation"]
    assert [type(e).__name__ for e in els] == ["DistributedRibbon", "Decoupler"]
    from emitool.engine.grounding.greens import horizontal_wire_resistance_sunde

    r_sunde = horizontal_wire_resistance_sunde(100.0, 300.0, 0.01, 1.0)  # top layer 100 ohm-m at 1 m depth
    assert els[0].conductance_s_per_m == pytest.approx(1.0 / (r_sunde * 300.0)) and els[0].conductance_source == "sunde"
    bad = {**good, "mitigation": [{"name": "ssd", "kind": "decoupler", "chainage_m": 600.0, "resistance_ohm": 2.0}]}
    pb = tmp_path / "bad.toml"
    pb.write_text(dump_toml(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="pipe"):
        loader.to_engine(loader.load_case(pb))
    from typer.testing import CliRunner

    from emitool.cli.main import app

    r = CliRunner().invoke(app, ["validate", str(pb)])
    assert r.exit_code == 1 and "500" in r.output
