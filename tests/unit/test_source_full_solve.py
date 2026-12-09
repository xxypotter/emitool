"""Source model (item S): full phase-domain fault solve and charging current.

Acceptance:
(a) radial unloaded line, far-terminal fault: the full solve equals the classical
    3 E / (Z0 + Z1 + Z2 + 3 Zf) built from the sequence impedances of the Kron-reduced line (an
    equilateral Carson-Clem geometry has an exactly balanced phase matrix, so its sequence matrix is
    diagonal with Z2 = Z1), and equals the frozen-pre-fault model there (no pre-fault current);
(b) loaded line, mid-line fault: KVL and KCL residuals of the full solution below 1e-12 relative,
    the frozen model differs by a few percent on I_f and the full solve moves the unfaulted phases
    away from their pre-fault currents;
(c) two-ended fault: I_1 + I_2 = I_f, an open second terminal reproduces the one-ended closed form,
    swapping the terminals mirrors the contributions exactly;
(d) charging: an open far end gives a terminal current equal to the nominal-pi closed form computed
    independently (V times the shunt admittance seen through the series impedance), charging = false
    reproduces the series-only numbers to 1e-12, and against the exact distributed-parameter two-port
    (gamma = sqrt(Z Y) per sequence on a transposed line) the nominal pi stays within the textbook
    error for 30 km at 60 Hz (measured ratio stated in the test);
(e) schema: ``fault_solve`` and ``charging`` validated, only in the source block, clear messages.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from emitool.engine.lines import pul, source

F60, RHO = 60.0, 100.0
V_LL_KV = 138.0
V_PH = V_LL_KV * 1e3 / np.sqrt(3.0)
SHIFT = {0: 0.0, 1: -120.0, 2: 120.0}
NAMES = ("a", "b", "c")


def _equilateral(d: float = 8.0, h: float = 20.0):
    s = d / np.sqrt(3.0)
    conds = [
        pul.LineConductor("a", -d / 2, h - s / 2, 0.0153, 0.0122, r_ac_ohm_per_m=1.0e-4),
        pul.LineConductor("b", d / 2, h - s / 2, 0.0153, 0.0122, r_ac_ohm_per_m=1.0e-4),
        pul.LineConductor("c", 0.0, h + s, 0.0153, 0.0122, r_ac_ohm_per_m=1.0e-4),
    ]
    return pul.line_constants(conds, F60, RHO, "carson_clem")


def _flat_with_shield():
    conds = [
        pul.LineConductor("a", -5.0, 18.0, 0.0153, 0.0122, r_ac_ohm_per_m=1.0e-4),
        pul.LineConductor("b", 0.0, 18.0, 0.0153, 0.0122, r_ac_ohm_per_m=1.0e-4),
        pul.LineConductor("c", 5.0, 18.0, 0.0153, 0.0122, r_ac_ohm_per_m=1.0e-4),
        pul.LineConductor("sw", 0.0, 24.0, 0.0056, 0.0044, r_ac_ohm_per_m=2.0e-3, kind="shield"),
    ]
    return pul.line_constants(conds, F60, RHO)


def _balanced(m: np.ndarray) -> np.ndarray:
    """Transposed-line equivalent: mean diagonal and mean off-diagonal entries."""
    n = m.shape[0]
    d = np.mean(np.diag(m))
    o = (np.sum(m) - np.trace(m)) / (n * (n - 1))
    return o * np.ones((n, n)) + (d - o) * np.eye(n)


def _transposed(lc: pul.LineConstants) -> pul.LineConstants:
    """The same cross-section with Z and P replaced by their transposed-line averages, so that Z
    and Y share the Fortescue eigenvectors and a positive-sequence excitation decouples exactly."""
    return pul.LineConstants(lc.conductors, lc.frequency_hz, lc.rho_ohm_m, lc.method, _balanced(lc.z_ohm_per_m), _balanced(lc.p_m_per_f), lc.phase_idx, lc.shield_idx)


def _src(angle=0.0, z1=0.5 + 5.0j, z0=1.0 + 10.0j):
    return source.Terminal("source", voltage_kv_ll=V_LL_KV, angle_deg=angle, z1_ohm=z1, z0_ohm=z0)


def _residuals(sol: source.SourceSolution) -> dict[str, float]:
    """KVL on both sections, KCL at the fault node and the fault-branch law, evaluated independently
    from the solution's section currents and fault-node voltages; relative to |E| and |I_f|."""
    m = sol.model
    z = sol.z_line_ohm / m.line_length_m
    z_a, z_b = z * m.fault_chainage_m, z * (m.line_length_m - m.fault_chainage_m)
    k = sol.faulted_index
    i1, i2, v_f = sol.i_section_1_a, sol.i_section_2_a, sol.v_fault_node_v
    scale_v = max(float(np.max(np.abs(sol.emf_1_v))), float(np.max(np.abs(sol.emf_2_v))))
    out = {}
    if sol.z_terminal_1_ohm is None:
        out["t1"] = float(np.max(np.abs(i1))) / abs(sol.i_fault_a)
    else:
        out["t1"] = float(np.max(np.abs(sol.emf_1_v - (sol.z_terminal_1_ohm + z_a) @ i1 - v_f))) / scale_v
    if sol.z_terminal_2_ohm is None:
        out["t2"] = float(np.max(np.abs(i2))) / abs(sol.i_fault_a)
    else:
        out["t2"] = float(np.max(np.abs(sol.emf_2_v - (sol.z_terminal_2_ohm + z_b) @ i2 - v_f))) / scale_v
    e_k = np.zeros(len(i1), dtype=complex)
    e_k[k] = 1.0
    out["kcl"] = float(np.max(np.abs(i1 + i2 - e_k * sol.i_fault_a))) / abs(sol.i_fault_a)
    out["fault"] = abs(v_f[k] - complex(m.fault_impedance_ohm) * sol.i_fault_a) / max(scale_v, 1.0)
    return out


# --------------------------------------------------------------------------------------
# (a) radial unloaded line: classical sequence formula
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("z_f", [0j, 3.0 + 0j, 0.5 + 1.0j])
def test_radial_far_terminal_fault_matches_the_sequence_formula(z_f):
    lc = _equilateral()
    z = lc.z_phase_ohm_per_m
    assert np.allclose(np.diag(z), z[0, 0], rtol=1e-13) and np.allclose([z[0, 1], z[0, 2], z[1, 2]], z[0, 1], rtol=1e-13)
    length = 35_000.0
    z1_s, z0_s = 0.8 + 6.0j, 1.5 + 12.0j
    z0_l, z1_l, z2_l = lc.sequence_impedances_ohm_per_m
    assert z2_l == pytest.approx(z1_l, rel=1e-12)
    z0, z1, z2 = z0_s + z0_l * length, z1_s + z1_l * length, z1_s + z2_l * length
    t1 = _src(z1=z1_s, z0=z0_s)
    for k, name in enumerate(NAMES):
        e_k = V_PH * np.exp(1j * np.radians(SHIFT[k]))
        i_ref = 3.0 * e_k / (z0 + z1 + z2 + 3.0 * z_f)
        full = source.solve_source(source.SourceModel(t1, source.Terminal("open"), line_length_m=length, faulted_phase=name, fault_chainage_m=length, fault_impedance_ohm=z_f, fault_solve="full", charging=False), lc, F60)
        assert full.i_fault_a == pytest.approx(i_ref, rel=1e-9)
        assert full.i_from_terminal_2_a == 0j
        assert full.v_fault_v == pytest.approx(z_f * i_ref, rel=1e-9, abs=1e-9)
        # radial and unloaded: the unfaulted phases carry nothing in the full solve either
        assert all(abs(full.lef_currents_a[n]) < 1e-9 * abs(i_ref) for n in NAMES if n != name)
        frozen = source.solve_source(source.SourceModel(t1, source.Terminal("open"), line_length_m=length, faulted_phase=name, fault_chainage_m=length, fault_impedance_ohm=z_f, fault_solve="frozen_prefault", charging=False), lc, F60)
        assert frozen.i_fault_a == pytest.approx(full.i_fault_a, rel=1e-9)
        res = _residuals(full)
        assert max(res.values()) < 1e-12, res
        assert full.summary()["fault_solve"] == "full" and frozen.summary()["fault_solve"] == "frozen_prefault"
        assert "fault solve full" in full.headline() and "fault solve frozen_prefault" in frozen.headline()


# --------------------------------------------------------------------------------------
# (b) loaded line, mid-line fault: residuals and the frozen model's error
# --------------------------------------------------------------------------------------
def test_loaded_mid_line_fault_full_solution_residuals_and_frozen_error():
    """Flat 138 kV line with a shield, grounded-wye load 60 + 40j ohm at terminal 2, bolted fault
    on phase a at 10 km of 30 km. The frozen model (unfaulted phases held at their pre-fault
    current) underestimates |I_f| here by between 1 and 4 % (measured 1.9 %) and the full solve
    moves the unfaulted phases by 3 to 30 degrees and more than 3 % in magnitude (measured 12 and
    6 degrees, 5 and 16 %)."""
    lc = _flat_with_shield()
    length, x_f = 30_000.0, 10_000.0
    t1, t2 = _src(), source.Terminal("load", load_impedance_ohm=60.0 + 40.0j)
    pre = source.solve_source(source.SourceModel(t1, t2, line_length_m=length, charging=False), lc, F60)
    full = source.solve_source(source.SourceModel(t1, t2, line_length_m=length, faulted_phase="a", fault_chainage_m=x_f, fault_impedance_ohm=0j, fault_solve="full", charging=False), lc, F60)
    frozen = source.solve_source(source.SourceModel(t1, t2, line_length_m=length, faulted_phase="a", fault_chainage_m=x_f, fault_impedance_ohm=0j, fault_solve="frozen_prefault", charging=False), lc, F60)
    res = _residuals(full)
    assert max(res.values()) < 1e-12, res
    # the frozen model violates KVL on the far side of the unfaulted phases (its approximation)
    assert _residuals(frozen)["t2"] > 1e-3
    # the frozen model keeps the pre-fault currents; the full model moves them
    for j in (1, 2):
        assert frozen.i_section_1_a[j] == pytest.approx(pre.phase_currents_a[j], rel=1e-12)
        move = full.i_section_1_a[j] / pre.phase_currents_a[j]
        ang = abs(np.degrees(np.angle(move)))
        assert 3.0 < ang < 30.0, ang
        assert abs(abs(move) - 1.0) > 0.03, move
        # with no charging the unfaulted phases carry one current through both sections
        assert full.i_section_1_a[j] == pytest.approx(-full.i_section_2_a[j], rel=1e-12)
    ratio = abs(frozen.i_fault_a) / abs(full.i_fault_a)
    assert 0.96 < ratio < 0.99, ratio
    # KCL against the independent Z_f branch unknown (i_fault_a is I_1 + I_2 by definition; charging off)
    assert full.i_from_terminal_1_a + full.i_from_terminal_2_a == pytest.approx(full.i_fault_branch_a, rel=1e-12)
    # the pre-fault currents stay reported, the engine receives section 1 and the total I_f
    assert np.allclose(full.phase_currents_a, pre.phase_currents_a, rtol=1e-12)
    assert full.lef_currents_a["b"] == pytest.approx(full.i_section_1_a[1], rel=1e-12)
    assert full.lef_currents_a["a"] == pytest.approx(full.i_fault_a, rel=1e-12)
    s = full.summary()
    assert s["fault"]["section_2_currents_a"]["b"]["magnitude"] == pytest.approx(abs(full.i_section_2_a[1]))
    assert any("re-solved" in n for n in full.notes) and any("pre-fault" in n for n in frozen.notes)


# --------------------------------------------------------------------------------------
# (c) two-ended fault
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize(("z_f", "coupling_band"), [(0j, (1e-6, 0.03)), (5.0 + 0j, (0.05, 0.25))])
def test_two_ended_fault_kcl_reduction_and_mirror(z_f, coupling_band):
    """Bolted: the two sides share only the unfaulted-phase coupling, so terminal 1's contribution
    moves by about 2 % when the second source is added (measured 2.1 %); through 5 ohm the shared
    fault voltage couples the sides and the second source lowers terminal 1's share by 17.5 %."""
    lc = _flat_with_shield()
    length, x_f = 30_000.0, 12_000.0
    t1 = _src(angle=5.0)
    t2 = _src(angle=0.0, z1=0.8 + 8.0j, z0=1.5 + 15.0j)
    two = source.solve_source(source.SourceModel(t1, t2, line_length_m=length, faulted_phase="b", fault_chainage_m=x_f, fault_impedance_ohm=z_f, charging=False), lc, F60)
    # KCL against the independent Z_f branch unknown (i_fault_a is I_1 + I_2 by definition; charging off)
    assert two.i_from_terminal_1_a + two.i_from_terminal_2_a == pytest.approx(two.i_fault_branch_a, rel=1e-12)
    assert max(_residuals(two).values()) < 1e-12
    assert abs(two.i_from_terminal_1_a) > abs(two.i_from_terminal_2_a) > 0.0
    # an open second terminal: the one-ended closed form with the Kron-reduced self impedance
    one = source.solve_source(source.SourceModel(t1, source.Terminal("open"), line_length_m=length, faulted_phase="b", fault_chainage_m=x_f, fault_impedance_ohm=z_f, charging=False), lc, F60)
    z_s_self = ((1.0 + 10.0j) + 2 * (0.5 + 5.0j)) / 3.0
    e_b = V_PH * np.exp(1j * np.radians(5.0 - 120.0))
    assert one.i_fault_a == pytest.approx(e_b / (z_s_self + complex(lc.z_phase_ohm_per_m[1, 1]) * x_f + z_f), rel=1e-12)
    assert one.i_from_terminal_2_a == 0j
    # the second source changes terminal 1's contribution through the coupled unfaulted phases
    # and the shared fault voltage (see the docstring for the measured values)
    rel = abs(two.i_from_terminal_1_a / one.i_fault_a - 1.0)
    assert coupling_band[0] < rel < coupling_band[1], rel
    # mirror: swapping the terminals and measuring the fault from the other end swaps I_1 and I_2
    mirror = source.solve_source(source.SourceModel(t2, t1, line_length_m=length, faulted_phase="b", fault_chainage_m=length - x_f, fault_impedance_ohm=z_f, charging=False), lc, F60)
    assert mirror.i_from_terminal_1_a == pytest.approx(two.i_from_terminal_2_a, rel=1e-12)
    assert mirror.i_from_terminal_2_a == pytest.approx(two.i_from_terminal_1_a, rel=1e-12)
    assert mirror.i_fault_a == pytest.approx(two.i_fault_a, rel=1e-12)
    assert np.allclose(mirror.i_section_1_a, two.i_section_2_a, rtol=1e-12)


# --------------------------------------------------------------------------------------
# (d) charging current
# --------------------------------------------------------------------------------------
def test_open_far_end_charging_equals_the_nominal_pi_closed_form():
    lc = _flat_with_shield()
    length = 60_000.0
    t1 = _src(z1=0.8 + 6.0j, z0=1.5 + 12.0j)
    sol = source.solve_source(source.SourceModel(t1, source.Terminal("open"), line_length_m=length, charging=True), lc, F60)
    n = 3
    z = lc.z_phase_ohm_per_m * length
    y2 = 0.5 * lc.y_phase_s_per_m * length
    assert np.allclose(sol.y_line_s, 2.0 * y2, rtol=1e-12)
    # nominal pi seen from terminal 1 with the far end open: Y_in = Y/2 + (Z + (Y/2)^-1)^-1
    y_in = y2 + np.linalg.inv(z + np.linalg.inv(y2))
    zt = t1.impedance_matrix(n)
    v1 = np.linalg.solve(np.eye(n) + zt @ y_in, t1.emf_v(n))
    i_t = y_in @ v1
    i_series = np.linalg.solve(z + np.linalg.inv(y2), v1)
    assert np.allclose(sol.i_terminal_1_a, i_t, rtol=1e-12, atol=0.0)
    assert np.allclose(sol.phase_currents_a, i_series, rtol=1e-12, atol=0.0)
    assert np.allclose(sol.v_terminal_1_v, v1, rtol=1e-12)
    assert np.allclose(sol.v_terminal_2_v, v1 - z @ i_series, rtol=1e-12)
    # the series current is the far half's charging current; the open terminal passes no current
    assert np.allclose(sol.i_charging_2_a, i_series, rtol=1e-12)
    assert np.all(sol.i_terminal_2_a == 0.0)  # exactly, not the dense solve's roundoff
    assert np.allclose(sol.i_terminal_1_a, sol.phase_currents_a + sol.i_charging_1_a, rtol=1e-12)
    # 60 km of 138 kV line draws tens of amps of charging current per phase
    assert 5.0 < abs(i_t[0]) < 100.0
    s = sol.summary()
    assert s["charging"] is True
    share = s["terminal_1"]["charging_share"]
    assert 0.3 < share["a"] < 0.7  # the near half of the pi is about half of an open line's charging
    assert s["terminal_1"]["charging_current_a"]["a"]["magnitude"] == pytest.approx(abs(sol.i_charging_1_a[0]))
    assert s["terminal_1"]["terminal_current_a"]["a"]["magnitude"] == pytest.approx(abs(i_t[0]))
    assert "charging on" in sol.headline()
    assert not any("nominal pi" in n for n in sol.notes)  # 60 km: inside the stated validity
    # the open terminal carries no current: its charging share is undefined (null), not |I_c| / roundoff
    assert all(v is None for v in s["terminal_2"]["charging_share"].values())
    assert all(p["magnitude"] == 0.0 for p in s["terminal_2"]["terminal_current_a"].values())
    assert 5.0 < s["terminal_2"]["charging_current_a"]["a"]["magnitude"] < 100.0
    assert any("terminal 2 is open" in n and "undefined" in n for n in s["notes"])
    assert "into terminal 2" in s["terminal_2"]["terminal_current_sign"] and "towards terminal 2" in s["terminal_1"]["terminal_current_sign"]
    # the same in fault mode, at either end
    f2 = source.solve_source(source.SourceModel(t1, source.Terminal("open"), line_length_m=30_000.0, faulted_phase="a", fault_chainage_m=12_000.0, fault_impedance_ohm=5.0 + 0j, charging=True), lc, F60).summary()
    f1 = source.solve_source(source.SourceModel(source.Terminal("open"), t1, line_length_m=30_000.0, faulted_phase="a", fault_chainage_m=12_000.0, fault_impedance_ohm=5.0 + 0j, charging=True), lc, F60).summary()
    assert all(v is None for v in f2["terminal_2"]["charging_share"].values()) and all(v is None for v in f1["terminal_1"]["charging_share"].values())
    assert all(p["magnitude"] == 0.0 for p in f2["terminal_2"]["terminal_current_a"].values())
    # finite shares at the fed end: tiny on the faulted phase (kiloamps), a fifth on the unfaulted
    # phases that carry only the coupling-driven few amps (measured 0.19), never the 1e12 of a roundoff divisor
    share_1 = f2["terminal_1"]["charging_share"]
    assert 0.0 < share_1["a"] < 0.001 and all(0.05 < share_1[nm] < 0.5 for nm in ("b", "c")), share_1
    assert "towards the fault" in f2["terminal_2"]["terminal_current_sign"]
    # with charging the current handed on can sit below the Z_f current (phasor sum): 1.1 A here
    assert f2["fault"]["i_fault_a"]["magnitude"] < f2["fault"]["i_fault_branch_a"]["magnitude"]
    assert 0.5 < f2["fault"]["i_fault_branch_a"]["magnitude"] - f2["fault"]["i_fault_a"]["magnitude"] < 2.0
    # a loaded line: the terminal current carries the load current plus the charging share
    load = source.solve_source(source.SourceModel(t1, source.Terminal("load", load_impedance_ohm=60.0 + 40.0j), line_length_m=length, charging=True), lc, F60)
    assert np.allclose(load.i_terminal_1_a, load.phase_currents_a + load.i_charging_1_a, rtol=1e-12)
    assert np.allclose(load.i_terminal_2_a, load.phase_currents_a - load.i_charging_2_a, rtol=1e-12)
    assert 0.0 < load.summary()["terminal_1"]["charging_share"]["a"] < 0.05


def test_charging_off_reproduces_the_series_solution():
    lc = _flat_with_shield()
    length = 30_000.0
    t1, t2 = _src(z1=0.8 + 6.0j, z0=1.5 + 12.0j), source.Terminal("load", load_impedance_ohm=60.0 + 40.0j)
    off = source.solve_source(source.SourceModel(t1, t2, line_length_m=length, charging=False), lc, F60)
    i_ref = np.linalg.solve(t1.impedance_matrix(3) + lc.z_phase_ohm_per_m * length + t2.impedance_matrix(3), t1.emf_v(3))
    assert np.allclose(off.phase_currents_a, i_ref, rtol=1e-12, atol=0.0)
    assert np.allclose(off.i_terminal_1_a, i_ref, rtol=1e-12) and np.allclose(off.i_terminal_2_a, i_ref, rtol=1e-12)
    assert np.all(off.i_charging_1_a == 0.0) and np.all(off.i_charging_2_a == 0.0)
    assert off.summary()["charging"] is False and "charging off" in off.headline()
    assert all(v == 0.0 for v in off.summary()["terminal_1"]["charging_share"].values())
    on = source.solve_source(source.SourceModel(t1, t2, line_length_m=length, charging=True), lc, F60)
    # charging changes the terminal currents by a small, nonzero amount on a loaded 30 km line
    rel = np.max(np.abs(on.i_terminal_1_a / off.i_terminal_1_a - 1.0))
    assert 1e-4 < rel < 0.05, rel
    # a fault with charging: the fault node carries both half-pi admittances and KCL closes with them
    flt = source.solve_source(source.SourceModel(t1, t2, line_length_m=length, faulted_phase="a", fault_chainage_m=10_000.0, fault_impedance_ohm=0j, charging=True), lc, F60)
    e_k = np.array([1.0, 0.0, 0.0])
    y = lc.y_phase_s_per_m
    i_cf = 0.5 * y * length @ flt.v_fault_node_v  # (Y_a + Y_b) / 2 = Y L / 2
    assert np.allclose(flt.i_section_1_a + flt.i_section_2_a, e_k * flt.i_fault_branch_a + i_cf, rtol=1e-12, atol=1e-9)
    assert np.allclose(flt.i_charging_fault_a, i_cf, rtol=1e-12)
    # the current handed on (I_1 + I_2) and the current through Z_f differ by the node's lumped
    # charging on the faulted phase: a fraction of an amp against kiloamps, recorded in a note
    assert flt.i_fault_a - flt.i_fault_branch_a == pytest.approx(i_cf[0], rel=1e-9)
    assert 0.0 < abs(i_cf[0]) < 1e-3 * abs(flt.i_fault_a)
    assert flt.v_fault_v == 0j and flt.v_fault_node_v[0] == pytest.approx(0.0, abs=1e-9)
    assert any("lumped charging at the fault node" in n for n in flt.notes)
    assert flt.summary()["fault"]["i_fault_branch_a"]["magnitude"] == pytest.approx(abs(flt.i_fault_branch_a))
    flt_off = source.solve_source(source.SourceModel(t1, t2, line_length_m=length, faulted_phase="a", fault_chainage_m=10_000.0, fault_impedance_ohm=0j, charging=False), lc, F60)
    rel_f = abs(flt.i_fault_a / flt_off.i_fault_a - 1.0)
    assert 1e-6 < rel_f < 1e-2, rel_f
    assert np.all(flt_off.i_charging_fault_a == 0.0)


def test_nominal_pi_against_the_exact_distributed_line_at_30_km():
    """Transposed (balanced) line, positive-sequence source, open far end: the exact two-port has
    Y_in = tanh(gamma L) / Zc with gamma = sqrt(z1 y1), Zc = sqrt(z1 / y1); the nominal pi has
    Y_in = y1 L / 2 + 1 / (z1 L + 2 / (y1 L)). Their expansions differ by (gamma L)^2 / 12 with
    (gamma L)^2 nearly negative real, about 1.2e-4 at 30 km and 60 Hz (gamma L = 0.0039 + 0.0387j;
    measured ratio |I_pi| / |I_exact| = 1 - 1.23e-4, the pi draws slightly less charging current),
    the textbook reason the nominal pi is the medium-line model (Grainger and Stevenson, chapter 6)."""
    lc = _transposed(_equilateral())
    length = 30_000.0
    t1 = _src(z1=0.8 + 6.0j, z0=1.5 + 12.0j)
    sol = source.solve_source(source.SourceModel(t1, source.Terminal("open"), line_length_m=length, charging=True), lc, F60)
    _, z1, _ = lc.sequence_impedances_ohm_per_m
    _, c1, _ = lc.sequence_capacitances_f_per_m
    y1 = 1j * 2.0 * np.pi * F60 * c1
    gamma = np.sqrt(z1 * y1)
    zc = np.sqrt(z1 / y1)
    y_exact = np.tanh(gamma * length) / zc
    y_pi = y1 * length / 2.0 + 1.0 / (z1 * length + 2.0 / (y1 * length))
    i_exact = V_PH / (0.8 + 6.0j + 1.0 / y_exact)
    i_pi = V_PH / (0.8 + 6.0j + 1.0 / y_pi)
    # the solver's terminal current is the scalar nominal pi (positive sequence decouples exactly)
    assert sol.i_terminal_1_a[0] == pytest.approx(i_pi, rel=1e-10)
    a = np.exp(2j * np.pi / 3.0)
    assert np.allclose(sol.i_terminal_1_a, i_pi * np.array([1.0, a * a, a]), rtol=1e-10)
    ratio = abs(i_pi) / abs(i_exact)
    assert -5e-4 < ratio - 1.0 < -5e-5, ratio
    assert abs(gamma * length) < 0.05  # well inside the medium-line regime
    assert abs(sol.i_terminal_1_a[0]) / abs(i_exact) == pytest.approx(ratio, rel=1e-9)
    # a line beyond the stated validity is not refused: it gets a recorded note
    long = source.solve_source(source.SourceModel(t1, source.Terminal("open"), line_length_m=120_000.0, charging=True), lc, F60)
    assert any("nominal pi" in n and "80 km" in n for n in long.notes)
    assert any("nominal pi" in n for n in long.summary()["notes"])


# --------------------------------------------------------------------------------------
# model validation
# --------------------------------------------------------------------------------------
def test_model_validation_of_fault_solve_and_charging():
    t = _src()
    with pytest.raises(ValueError, match="fault_solve"):
        source.SourceModel(t, source.Terminal("open"), line_length_m=100.0, fault_solve="exact")
    with pytest.raises(ValueError, match="charging = false"):
        source.SourceModel(t, source.Terminal("open"), line_length_m=100.0, fault_solve="frozen_prefault", charging=True)
    m = source.SourceModel(t, source.Terminal("open"), line_length_m=100.0)
    assert m.fault_solve == "full" and m.charging is True


# --------------------------------------------------------------------------------------
# (e) schema
# --------------------------------------------------------------------------------------
def test_schema_fault_solve_and_charging(examples_dir):
    from emitool.io import loader, schema

    def engine(data, name):
        cf = schema.validate_case_dict(data)
        return loader.to_engine(loader.LoadedCase(cf, examples_dir / name, schema.case_sha256(cf)))

    fault = loader.read_toml(examples_dir / "fault_source_model_demo.toml")
    steady = loader.read_toml(examples_dir / "row_source_model_demo.toml")
    assert fault["energization"]["source"]["fault_solve"] == "full" and fault["energization"]["source"]["charging"] is True
    assert steady["energization"]["source"]["charging"] is True
    assert not schema.validation_errors(fault) and not schema.validation_errors(steady)
    model = engine(fault, "fault_source_model_demo.toml").extras["source"]
    assert model.fault_solve == "full" and model.charging is True
    # defaults when the case omits them: full and charging on (documented, physically complete)
    bare = copy.deepcopy(fault)
    del bare["energization"]["source"]["fault_solve"]
    del bare["energization"]["source"]["charging"]
    assert not schema.validation_errors(bare)
    model = engine(bare, "fault_source_model_demo.toml").extras["source"]
    assert model.fault_solve == "full" and model.charging is True
    # the frozen comparison model needs charging = false, and is then passed through
    frozen = copy.deepcopy(fault)
    frozen["energization"]["source"]["fault_solve"] = "frozen_prefault"
    errs = schema.validation_errors(frozen)
    assert errs and any("frozen_prefault" in e["msg"] and "charging = false" in e["msg"] for e in errs)
    frozen["energization"]["source"]["charging"] = False
    assert not schema.validation_errors(frozen)
    model = engine(frozen, "fault_source_model_demo.toml").extras["source"]
    assert model.fault_solve == "frozen_prefault" and model.charging is False
    # unknown model name and a non-boolean switch
    bad = copy.deepcopy(fault)
    bad["energization"]["source"]["fault_solve"] = "exact"
    errs = schema.validation_errors(bad)
    assert errs and all(e["loc"] == "energization.source.fault_solve" for e in errs)
    for value in ("yes", 1, "true"):  # a strict boolean: no lax coercion of strings or integers
        bad = copy.deepcopy(steady)
        bad["energization"]["source"]["charging"] = value
        errs = schema.validation_errors(bad)
        assert errs and all(e["loc"] == "energization.source.charging" for e in errs), value
    # only in the source block
    for key, value in (("fault_solve", "full"), ("charging", True)):
        misplaced = copy.deepcopy(fault)
        misplaced["energization"][key] = value
        errs = schema.validation_errors(misplaced)
        assert errs and any(e["loc"] == f"energization.{key}" for e in errs), key
        misplaced = copy.deepcopy(fault)
        misplaced["energization"]["fault"][key] = value
        errs = schema.validation_errors(misplaced)
        assert errs and any(e["loc"] == f"energization.fault.{key}" for e in errs), key
    # fault_solve is a fault-mode field: stating it in steady state is an error, charging is not
    ss = copy.deepcopy(steady)
    ss["energization"]["source"]["fault_solve"] = "full"
    errs = schema.validation_errors(ss)
    assert errs and any("fault_solve" in e["msg"] and "mode='fault'" in e["msg"] for e in errs)
    ss = copy.deepcopy(steady)
    ss["energization"]["source"]["charging"] = False
    assert not schema.validation_errors(ss)
    assert engine(ss, "row_source_model_demo.toml").extras["source"].charging is False
