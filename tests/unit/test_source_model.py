"""Source model acceptance (Phase 5 follow-on): voltage-and-impedance energization of the LEF source.

Closed forms the general phase-domain solver must reproduce to machine precision:
* one conductor, source V behind Z_s, line z L, short at the far end: I = V / (Z_s + z L);
* balanced three-phase line with a balanced grounded-wye load: an equilateral untransposed
  geometry with the Carson-Clem earth return (mutual terms depend on the direct distance only, not
  on the heights) has an exactly balanced phase matrix (equal diagonals, equal off-diagonals), so a
  balanced current set is an eigenvector with eigenvalue Z1 = Zs - Zm and the phase currents equal
  V_phase / (Z_s1 + Z1 L + Z_load) with Z1 from ``sequence_impedances_ohm_per_m``; with a
  height-dependent earth model (deri, carson) the same geometry is balanced only to about 1e-3;
* fault hand-off: ``energization()`` carries the solved angle of I_f, so ``lef.energized_currents``
  rebuilds exactly the phasor set of the solve when the unfaulted phases carry pre-fault current;
* single-phase fault at the far terminal fed from the near terminal only, other phases open
  (zero current): the mutual terms multiply zero currents, so only the faulted phase's diagonal
  (self with earth return, Kron-reduced) survives: I_f = V_phase / (Z_s,kk + Z_kk L + Z_f);
* mid-line fault fed from both terminals: KCL at the fault (I_1 + I_2 = I_f) and reduction to the
  one-ended result when the second source is removed;
* Fortescue: Z_abc = A diag(Z0, Z1, Z1) A^-1 has (Z0 + 2 Z1) / 3 on the diagonal and (Z0 - Z1) / 3
  off it (Grainger and Stevenson, Power System Analysis, Section 11.6).

The closed forms are series-loop identities, so every model here is built with ``charging=False``
(``_series``); the charging current and the full fault solve have their own acceptance in
tests/unit/test_source_full_solve.py. Where the full fault solve (the default) legitimately
changes a number, the test says so and runs the frozen comparison model as
``fault_solve="frozen_prefault"``.
"""

from __future__ import annotations

import numpy as np
import pytest

from emitool.engine.lines import pul, source

F60, RHO = 60.0, 100.0
V_LL_KV = 138.0
V_PH = V_LL_KV * 1e3 / np.sqrt(3.0)


def _series(*args, **kwargs) -> source.SourceModel:
    """A source model without charging current: the series-loop closed forms of this file."""
    kwargs.setdefault("charging", False)
    return source.SourceModel(*args, **kwargs)


def _one_phase():
    return pul.line_constants([pul.LineConductor("a", 0.0, 18.0, 0.0153, 0.0122, r_ac_ohm_per_m=1.0e-4)], F60, RHO)


def _equilateral(d: float = 8.0, h: float = 20.0):
    """Equilateral triangle, no shield, Carson-Clem earth return: the one geometry and method pair
    whose untransposed phase matrix is balanced to machine precision (see test (b))."""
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


# --------------------------------------------------------------------------------------
# (a) single conductor
# --------------------------------------------------------------------------------------
def test_single_conductor_short_at_far_end_closed_form():
    lc = _one_phase()
    length = 12_000.0
    z_s = 1.5 + 4.0j
    t1 = source.Terminal("source", voltage_kv_ll=V_LL_KV, angle_deg=0.0, z_source_ohm=z_s)
    model = _series(t1, source.Terminal("load", load_impedance_ohm=0j), line_length_m=length)
    sol = source.solve_source(model, lc, F60)
    z_line = complex(lc.z_phase_ohm_per_m[0, 0]) * length
    i_ref = V_PH / (z_s + z_line)
    assert sol.phase_currents_a[0] == pytest.approx(i_ref, rel=1e-12)
    assert sol.lef_currents_a["a"] == pytest.approx(i_ref, rel=1e-12)
    assert sol.v_terminal_2_v[0] == pytest.approx(0.0, abs=1e-9 * V_PH)
    assert sol.v_terminal_1_v[0] == pytest.approx(V_PH - z_s * i_ref, rel=1e-12)
    # the same short expressed as a bolted fault at terminal 2 (one-sided feed)
    model_f = _series(t1, source.Terminal("open"), line_length_m=length, faulted_phase="a", fault_chainage_m=length, fault_impedance_ohm=0j)
    sol_f = source.solve_source(model_f, lc, F60)
    assert sol_f.i_fault_a == pytest.approx(i_ref, rel=1e-12)
    assert sol_f.i_from_terminal_2_a == 0j
    assert abs(sol_f.v_fault_v) == 0.0
    # a nonzero source angle rotates the current rigidly
    t1_rot = source.Terminal("source", voltage_kv_ll=V_LL_KV, angle_deg=30.0, z_source_ohm=z_s)
    sol_rot = source.solve_source(_series(t1_rot, source.Terminal("load", load_impedance_ohm=0j), line_length_m=length), lc, F60)
    assert sol_rot.phase_currents_a[0] == pytest.approx(i_ref * np.exp(1j * np.pi / 6), rel=1e-12)


# --------------------------------------------------------------------------------------
# (b) balanced three-phase with a balanced load
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("sequence_source", [True, False])
def test_balanced_load_sees_positive_sequence_impedance(sequence_source):
    """Equilateral untransposed geometry with the Carson-Clem earth return: the mutual impedance
    depends on the direct conductor distance only, so the three mutuals are equal and the phase
    matrix is balanced exactly (a height-dependent earth model such as deri breaks this at the
    1e-3 level and would need a transposed line for the same identity)."""
    lc = _equilateral()
    assert lc.method == "carson_clem"
    z = lc.z_phase_ohm_per_m
    assert np.allclose(np.diag(z), z[0, 0], rtol=1e-13) and np.allclose([z[0, 1], z[0, 2], z[1, 2]], z[0, 1], rtol=1e-13)
    length = 40_000.0
    z1_s, z0_s = 0.8 + 6.0j, 1.5 + 12.0j
    z_load = 60.0 + 40.0j
    if sequence_source:
        t1 = source.Terminal("source", voltage_kv_ll=V_LL_KV, angle_deg=0.0, z1_ohm=z1_s, z0_ohm=z0_s)
    else:
        t1 = source.Terminal("source", voltage_kv_ll=V_LL_KV, angle_deg=0.0, z_source_ohm=z1_s)
    model = _series(t1, source.Terminal("load", load_impedance_ohm=z_load), line_length_m=length)
    sol = source.solve_source(model, lc, F60)
    _, z1, _ = lc.sequence_impedances_ohm_per_m
    i_a = V_PH / (z1_s + z1 * length + z_load)
    a = np.exp(2j * np.pi / 3.0)
    i_ref = i_a * np.array([1.0, a * a, a])
    assert np.allclose(sol.phase_currents_a, i_ref, rtol=1e-9, atol=0.0)
    assert abs(np.sum(sol.phase_currents_a)) < 1e-9 * abs(i_a)  # balanced: no earth-return current
    # the load voltage is Z_load I and the terminal-2 voltage equals it
    assert np.allclose(sol.v_terminal_2_v, z_load * i_ref, rtol=1e-9)
    # the LEF currents are the phase currents in case order
    assert list(sol.lef_currents_a) == ["a", "b", "c"]
    assert sol.lef_currents_a["b"] == pytest.approx(i_ref[1], rel=1e-9)
    assert sol.shield_currents_a == {}


def test_two_sources_power_transfer_and_open_terminal():
    lc = _equilateral()
    length = 20_000.0
    t1 = source.Terminal("source", voltage_kv_ll=V_LL_KV, angle_deg=10.0, z1_ohm=1.0 + 8.0j, z0_ohm=2.0 + 15.0j)
    t2 = source.Terminal("source", voltage_kv_ll=V_LL_KV, angle_deg=0.0, z1_ohm=1.0 + 8.0j, z0_ohm=2.0 + 15.0j)
    sol = source.solve_source(_series(t1, t2, line_length_m=length), lc, F60)
    _, z1, _ = lc.sequence_impedances_ohm_per_m
    e1 = V_PH * np.exp(1j * np.radians(10.0))
    i_a = (e1 - V_PH) / (2 * (1.0 + 8.0j) + z1 * length)
    assert sol.phase_currents_a[0] == pytest.approx(i_a, rel=1e-9)
    # identical sources: no current
    sol0 = source.solve_source(_series(t2, t2, line_length_m=length), lc, F60)
    assert np.all(sol0.phase_currents_a == 0.0)
    # open far end: no steady-state current, terminal voltages equal the EMF
    sol_open = source.solve_source(_series(t2, source.Terminal("open"), line_length_m=length), lc, F60)
    assert np.all(sol_open.phase_currents_a == 0.0)
    assert np.allclose(sol_open.v_terminal_2_v, sol_open.emf_1_v)
    assert any("open" in n for n in sol_open.notes)


def test_shield_currents_follow_the_kron_factors():
    lc = _flat_with_shield()
    length = 10_000.0
    t1 = source.Terminal("source", voltage_kv_ll=V_LL_KV, angle_deg=0.0, z1_ohm=1.0 + 8.0j, z0_ohm=2.0 + 15.0j)
    sol = source.solve_source(_series(t1, source.Terminal("load", load_impedance_ohm=50.0 + 30.0j), line_length_m=length), lc, F60)
    i_p = np.array([sol.lef_currents_a[n] for n in ("a", "b", "c")])
    i_s = lc.shield_current_factors @ i_p
    assert sol.shield_currents_a["sw"] == pytest.approx(complex(i_s[0]), rel=1e-12)
    # the line impedance used is the Kron-reduced phase matrix times the length
    assert np.allclose(sol.z_line_ohm, lc.z_phase_ohm_per_m * length)
    # an untransposed flat line: the currents are not perfectly balanced
    assert abs(np.sum(i_p)) > 1e-6 * abs(i_p[0])


# --------------------------------------------------------------------------------------
# (d) faults
# --------------------------------------------------------------------------------------
def test_far_terminal_fault_one_sided_closed_form():
    """Other phases open, so their currents are zero and the mutual terms Z_kj I_j vanish; the
    faulted phase sees only its Kron-reduced self impedance (earth return inside) over the length."""
    lc = _flat_with_shield()
    length = 25_000.0
    z1_s, z0_s = 0.5 + 5.0j, 1.0 + 10.0j
    z_f = 2.0 + 0.0j
    t1 = source.Terminal("source", voltage_kv_ll=V_LL_KV, angle_deg=0.0, z1_ohm=z1_s, z0_ohm=z0_s)
    for k, name in enumerate(("a", "b", "c")):
        model = _series(t1, source.Terminal("open"), line_length_m=length, faulted_phase=name, fault_chainage_m=length, fault_impedance_ohm=z_f)
        sol = source.solve_source(model, lc, F60)
        z_s_self = (z0_s + 2 * z1_s) / 3.0
        z_self = complex(lc.z_phase_ohm_per_m[k, k]) * length
        i_ref = V_PH * np.exp(1j * np.radians([0.0, -120.0, 120.0][k])) / (z_s_self + z_self + z_f)
        assert sol.i_from_terminal_1_a == pytest.approx(i_ref, rel=1e-12)
        assert sol.i_fault_a == pytest.approx(i_ref, rel=1e-12)
        assert sol.i_from_terminal_2_a == 0j
        assert sol.v_fault_v == pytest.approx(z_f * i_ref, rel=1e-12)
        others = [n for n in ("a", "b", "c") if n != name]
        # radial and unloaded: the unfaulted phases carry nothing (roundoff of the full dense solve)
        assert all(abs(sol.lef_currents_a[n]) < 1e-12 * abs(i_ref) for n in others)
        assert sol.lef_currents_a[name] == pytest.approx(i_ref, rel=1e-12)
    # the same fault stated at terminal 2 by the loader convention (chainage = length)
    assert sol.model.fault_chainage_m == length


@pytest.mark.parametrize("fault_solve", ["frozen_prefault", "full"])
def test_mid_line_fault_two_sided_kcl_and_reduction(fault_solve):
    """Identical sources, bolted fault at 12 km of 30 km. In the frozen model (no pre-fault
    current, unfaulted phases at zero) the two sides are independent loops, so each contribution
    is its own side's closed form and removing the second source leaves terminal 1's share exactly.
    The full solve lets the unfaulted phases carry the small circulating current that the unequal
    mutual drops of the two sections drive through the two sources: the identities then
    hold to the percent, and exactly again with the second terminal open."""
    lc = _flat_with_shield()
    length = 30_000.0
    t = source.Terminal("source", voltage_kv_ll=V_LL_KV, angle_deg=0.0, z1_ohm=0.5 + 5.0j, z0_ohm=1.0 + 10.0j)
    x_f = 12_000.0
    frozen = fault_solve == "frozen_prefault"
    tol = 1e-12 if frozen else 0.03
    two = source.solve_source(_series(t, t, line_length_m=length, faulted_phase="b", fault_chainage_m=x_f, fault_impedance_ohm=0j, fault_solve=fault_solve), lc, F60)
    # KCL against the independent Z_f branch unknown of the solve (i_fault_a is I_1 + I_2 by definition);
    # charging is off, so no node charging separates the two
    assert two.i_from_terminal_1_a + two.i_from_terminal_2_a == pytest.approx(two.i_fault_branch_a, rel=1e-12)
    assert abs(two.i_from_terminal_1_a) > 0 and abs(two.i_from_terminal_2_a) > 0
    # the closer terminal feeds more
    assert abs(two.i_from_terminal_1_a) > abs(two.i_from_terminal_2_a)
    # identical sources: no pre-fault current; the frozen model keeps the unfaulted phases at zero,
    # the full solve gives them a circulating current well below the fault current
    if frozen:
        assert two.lef_currents_a["a"] == 0j and two.lef_currents_a["c"] == 0j
    else:
        assert 0.0 < abs(two.lef_currents_a["a"]) < 0.05 * abs(two.i_fault_a)
        assert 0.0 < abs(two.lef_currents_a["c"]) < 0.05 * abs(two.i_fault_a)
    assert np.all(two.phase_currents_a == 0.0)
    # both sides share the fault node voltage (zero here): each side is a loop of its own
    z_s_self = ((1.0 + 10.0j) + 2 * (0.5 + 5.0j)) / 3.0
    z_bb = complex(lc.z_phase_ohm_per_m[1, 1])
    e_b = V_PH * np.exp(-2j * np.pi / 3.0)
    assert two.i_from_terminal_1_a == pytest.approx(e_b / (z_s_self + z_bb * x_f), rel=tol)
    assert two.i_from_terminal_2_a == pytest.approx(e_b / (z_s_self + z_bb * (length - x_f)), rel=tol)
    # with a fault impedance the shared V_f couples the loops: KCL still holds and the total drops
    two_zf = source.solve_source(_series(t, t, line_length_m=length, faulted_phase="b", fault_chainage_m=x_f, fault_impedance_ohm=5.0 + 0j, fault_solve=fault_solve), lc, F60)
    # KCL against the independent Z_f branch unknown of the solve (i_fault_a is I_1 + I_2 by definition);
    # charging is off, so no node charging separates the two
    assert two_zf.i_from_terminal_1_a + two_zf.i_from_terminal_2_a == pytest.approx(two_zf.i_fault_branch_a, rel=1e-12)
    assert abs(two_zf.i_fault_a) < abs(two.i_fault_a)
    assert two_zf.v_fault_v == pytest.approx(5.0 * two_zf.i_fault_a, rel=1e-12)
    # removing the second source reduces to the one-ended result
    one = source.solve_source(_series(t, source.Terminal("open"), line_length_m=length, faulted_phase="b", fault_chainage_m=x_f, fault_impedance_ohm=0j, fault_solve=fault_solve), lc, F60)
    assert one.i_from_terminal_2_a == 0j
    assert one.i_fault_a == pytest.approx(two.i_from_terminal_1_a, rel=tol)
    assert one.i_fault_a == pytest.approx(e_b / (z_s_self + z_bb * x_f), rel=1e-12)
    # fault at terminal 1 with a source there: the near loop has only the source impedance
    at_t1 = source.solve_source(_series(t, source.Terminal("open"), line_length_m=length, faulted_phase="b", fault_chainage_m=0.0, fault_impedance_ohm=0j, fault_solve=fault_solve), lc, F60)
    assert at_t1.i_fault_a == pytest.approx(e_b / z_s_self, rel=1e-12)


def test_fault_with_load_keeps_pre_fault_current_on_unfaulted_phases_in_the_frozen_model():
    """The frozen comparison model, ``fault_solve = "frozen_prefault"``; the full solve's departure
    from it is measured in tests/unit/test_source_full_solve.py (b)."""
    lc = _flat_with_shield()
    length = 30_000.0
    t1 = source.Terminal("source", voltage_kv_ll=V_LL_KV, angle_deg=0.0, z1_ohm=0.5 + 5.0j, z0_ohm=1.0 + 10.0j)
    t2 = source.Terminal("load", load_impedance_ohm=60.0 + 40.0j)
    pre = source.solve_source(_series(t1, t2, line_length_m=length), lc, F60)
    flt = source.solve_source(_series(t1, t2, line_length_m=length, faulted_phase="a", fault_chainage_m=10_000.0, fault_impedance_ohm=0j, fault_solve="frozen_prefault"), lc, F60)
    assert flt.lef_currents_a["b"] == pytest.approx(pre.phase_currents_a[1], rel=1e-12)
    assert flt.lef_currents_a["c"] == pytest.approx(pre.phase_currents_a[2], rel=1e-12)
    assert abs(flt.i_fault_a) > 3 * abs(pre.phase_currents_a[0])
    # the load end has no source: it still returns a (small) share through the load impedance
    assert abs(flt.i_from_terminal_2_a) < 0.1 * abs(flt.i_from_terminal_1_a)
    # KCL against the independent Z_f branch unknown of the solve (i_fault_a is I_1 + I_2 by definition);
    # charging is off, so no node charging separates the two
    assert flt.i_from_terminal_1_a + flt.i_from_terminal_2_a == pytest.approx(flt.i_fault_branch_a, rel=1e-12)
    s = flt.summary()
    assert s["fault"]["faulted_phase"] == "a" and s["fault"]["chainage_m"] == 10_000.0
    assert s["fault"]["i_fault_a"]["magnitude"] == pytest.approx(abs(flt.i_fault_a))
    assert s["currents_a"]["a"]["magnitude"] == pytest.approx(abs(flt.i_fault_a))
    assert s["fault_solve"] == "frozen_prefault" and s["charging"] is False


def test_fault_energization_keeps_the_solved_phasors():
    """With pre-fault load currents the faulted-phase phasor handed to the LEF engine keeps its
    solved angle (``FaultSpec.angle_deg``): ``lef.energized_currents`` must rebuild exactly
    ``lef_currents_a``, not I_f rotated to 0 deg against the unfaulted phases. A given
    ``total_fault_a`` without an angle stays the reference phasor at 0 deg."""
    from types import SimpleNamespace

    from emitool.engine import models as em
    from emitool.engine.lines import lef

    lc = _flat_with_shield()
    t1 = source.Terminal("source", voltage_kv_ll=V_LL_KV, angle_deg=0.0, z1_ohm=0.8 + 6.0j, z0_ohm=1.5 + 12.0j)
    t2 = source.Terminal("load", load_impedance_ohm=60.0 + 40.0j)
    sol = source.solve_source(_series(t1, t2, line_length_m=30_000.0, faulted_phase="a", fault_chainage_m=15_000.0, fault_impedance_ohm=0j), lc, F60)
    ang_f = float(np.degrees(np.angle(sol.i_fault_a)))
    assert abs(ang_f) > 10.0 and abs(sol.lef_currents_a["b"]) > 100.0  # far from the reference, with pre-fault current
    e = sol.energization("fault", F60, split_factor=0.6)
    assert e.fault.total_fault_a == pytest.approx(abs(sol.i_fault_a), rel=1e-12)
    assert e.fault.angle_deg == pytest.approx(ang_f, abs=1e-12)
    assert {c.conductor for c in e.currents} == {"b", "c"}
    conds = [SimpleNamespace(name=n, kind="phase") for n in ("a", "b", "c")] + [SimpleNamespace(name="sw", kind="shield")]
    base, to_compute, _ = lef.energized_currents(e, conds, "computed")
    for nm, c in sol.lef_currents_a.items():
        assert base[nm] == pytest.approx(c, rel=1e-12)
    assert to_compute == ["sw"]
    # split_factor model: the same phasor scaled, angle kept
    base_s, _, notes_s = lef.energized_currents(e, conds, "split_factor")
    assert base_s["a"] == pytest.approx(0.6 * sol.i_fault_a, rel=1e-12)
    assert any("deg" in n for n in notes_s)
    # a given fault without an angle is the reference phasor at 0 deg
    given = em.EnergizationCase(mode="fault", frequency_hz=F60, fault=em.FaultSpec("a", 1000.0, 0.6))
    assert lef.energized_currents(given, conds, "computed")[0]["a"] == 1000.0 + 0j


# --------------------------------------------------------------------------------------
# (f) symmetrical components and model validation
# --------------------------------------------------------------------------------------
def test_sequence_to_phase_matches_hand_built_matrix():
    z1, z0 = 0.8 + 6.0j, 1.5 + 12.0j
    z = source.sequence_to_phase(z0, z1)
    d = (z0 + 2 * z1) / 3.0
    m = (z0 - z1) / 3.0
    ref = np.array([[d, m, m], [m, d, m], [m, m, d]])
    assert np.allclose(z, ref, rtol=1e-14, atol=0.0)
    # round trip through the sequence transform used by the line constants
    assert pul.sequence_components(z) == pytest.approx((z0, z1, z1), rel=1e-14)
    # a balanced positive-sequence current sees z1 only, a zero-sequence set z0 only
    a = np.exp(2j * np.pi / 3.0)
    i1 = np.array([1.0, a * a, a])
    assert np.allclose(z @ i1, z1 * i1, rtol=1e-14)
    assert np.allclose(z @ np.ones(3), z0 * np.ones(3), rtol=1e-14)
    # the terminal helper exposes the same matrix
    t = source.Terminal("source", voltage_kv_ll=V_LL_KV, angle_deg=0.0, z1_ohm=z1, z0_ohm=z0)
    assert np.allclose(t.impedance_matrix(3), ref)
    assert np.allclose(t.impedance_matrix(1), [[d]])


def test_terminal_and_model_validation():
    with pytest.raises(ValueError, match="voltage"):
        source.Terminal("source", z_source_ohm=1j)
    with pytest.raises(ValueError, match="z_source_ohm or"):
        source.Terminal("source", voltage_kv_ll=V_LL_KV)
    with pytest.raises(ValueError, match="not both"):
        source.Terminal("source", voltage_kv_ll=V_LL_KV, angle_deg=0.0, z_source_ohm=1j, z1_ohm=1j, z0_ohm=2j)
    with pytest.raises(ValueError, match="angle_deg"):
        source.Terminal("source", voltage_kv_ll=V_LL_KV, z_source_ohm=1j)
    with pytest.raises(ValueError, match="load_impedance_ohm"):
        source.Terminal("load")
    with pytest.raises(ValueError, match="load_impedance_ohm only"):
        source.Terminal("load", load_impedance_ohm=1.0, angle_deg=0.0)
    with pytest.raises(ValueError, match="open"):
        source.Terminal("open", load_impedance_ohm=1.0)
    t = source.Terminal("source", voltage_kv_ll=V_LL_KV, angle_deg=0.0, z_source_ohm=1j)
    with pytest.raises(ValueError, match="at least one"):
        _series(source.Terminal("open"), source.Terminal("load", load_impedance_ohm=1.0), line_length_m=100.0)
    with pytest.raises(ValueError, match="line_length_m"):
        _series(t, source.Terminal("open"), line_length_m=0.0)
    with pytest.raises(ValueError, match="fault_chainage_m"):
        _series(t, source.Terminal("open"), line_length_m=100.0, faulted_phase="a", fault_chainage_m=200.0, fault_impedance_ohm=0j)
    with pytest.raises(ValueError, match="fault"):
        _series(t, source.Terminal("open"), line_length_m=100.0, faulted_phase="a")
    lc = _equilateral()
    with pytest.raises(ValueError, match="not a phase conductor"):
        source.solve_source(_series(t, source.Terminal("open"), line_length_m=100.0, faulted_phase="x", fault_chainage_m=10.0, fault_impedance_ohm=0j), lc, F60)
    with pytest.raises(ValueError, match="frequency"):
        source.solve_source(_series(t, source.Terminal("open"), line_length_m=100.0), lc, 50.0)
    # a sequence-impedance source on a one-conductor line uses its (2 z1 + z0) / 3 self term
    sol =source.solve_source(_series(source.Terminal("source", voltage_kv_ll=V_LL_KV, angle_deg=0.0, z1_ohm=1j, z0_ohm=2j), source.Terminal("load", load_impedance_ohm=10.0), line_length_m=100.0), _one_phase(), F60)
    assert sol.phase_currents_a.shape == (1,)


def test_schema_source_block_rules(examples_dir):
    """Case-file level: source model and given currents are mutually exclusive, fault mode needs
    the fault location and impedance, a missing line length falls back with a recorded note."""
    import copy

    from emitool.io import loader, schema

    base = loader.read_toml(examples_dir / "row_source_model_demo.toml")
    assert not schema.validation_errors(base)
    both = copy.deepcopy(base)
    both["energization"]["currents"] = [{"conductor": "phase_a", "magnitude_a": 100.0}]
    errs = schema.validation_errors(both)
    assert errs and any("mutually exclusive" in e["msg"] for e in errs)
    no_src_term = copy.deepcopy(base)
    no_src_term["energization"]["source"]["terminal_1"] = {"kind": "open"}
    errs = schema.validation_errors(no_src_term)
    assert errs and any("at least one terminal" in e["msg"] for e in errs)
    # fault mode: total_fault_a and a source model are mutually exclusive; the fault location is required
    fault = loader.read_toml(examples_dir / "fault_source_model_demo.toml")
    assert not schema.validation_errors(fault)
    with_total = copy.deepcopy(fault)
    with_total["energization"]["fault"]["total_fault_a"] = 10000.0
    errs = schema.validation_errors(with_total)
    assert errs and any("total_fault_a" in e["msg"] for e in errs)
    no_zf = copy.deepcopy(fault)
    del no_zf["energization"]["source"]["fault_impedance_ohm"]
    errs = schema.validation_errors(no_zf)
    assert errs and any("fault_impedance_ohm" in e["msg"] for e in errs)
    no_split = copy.deepcopy(fault)
    del no_split["fault_ladder"]
    no_split["energization"]["shield_model"] = "computed"
    errs = schema.validation_errors(no_split)
    assert errs and any("fault_chainage_m" in e["msg"] for e in errs)
    # [fault_ladder] currents and a source model cannot both be given
    dup = copy.deepcopy(fault)
    dup["fault_ladder"]["i_from_terminal_1_a"] = 6000.0
    dup["fault_ladder"]["i_from_terminal_2_a"] = 4000.0
    errs = schema.validation_errors(dup)
    assert errs and any("source model" in e["msg"] for e in errs)
    # without a source model the [fault_ladder] currents are required (no silent default)
    fc = loader.read_toml(examples_dir / "fault_ladder_demo.toml")
    del fc["fault_ladder"]["i_from_terminal_1_a"]
    del fc["fault_ladder"]["i_from_terminal_2_a"]
    errs = schema.validation_errors(fc)
    assert errs and any("i_from_terminal" in e["msg"] for e in errs)
    # a missing line length falls back to the first phase polyline, with the note recorded
    no_len = copy.deepcopy(base)
    del no_len["energization"]["source"]["line_length_m"]
    cf = schema.validate_case_dict(no_len)
    eng = loader.to_engine(loader.LoadedCase(cf, examples_dir / "row_source_model_demo.toml", schema.case_sha256(cf)))
    model = eng.extras["source"]
    assert model.line_length_m == pytest.approx(500.0)
    assert model.line_length_source.startswith("first phase polyline")
    assert any("line length from the polyline" in n for n in model.notes)
    explicit = loader.to_engine(loader.LoadedCase(schema.validate_case_dict(base), examples_dir / "row_source_model_demo.toml", schema.case_sha256(cf))).extras["source"]
    assert explicit.line_length_source == "case file" and explicit.line_length_m == base["energization"]["source"]["line_length_m"]
    assert not any("polyline" in n for n in explicit.notes)
    assert explicit.notes == ()  # the example states everything: no note at all


def test_schema_source_angles_and_fault_ladder_consistency(examples_dir):
    """Traceability: with two sources both angles are required (their difference sets the power
    transfer); a lone source may omit its angle and is then the 0 deg reference with a recorded
    note; an explicit line length or fault position must agree with the [fault_ladder] block."""
    import copy

    from emitool.io import loader, schema

    def engine(data, name):
        cf = schema.validate_case_dict(data)
        return loader.to_engine(loader.LoadedCase(cf, examples_dir / name, schema.case_sha256(cf)))

    fault = loader.read_toml(examples_dir / "fault_source_model_demo.toml")
    assert not schema.validation_errors(fault)
    for which in ("terminal_1", "terminal_2"):
        no_angle = copy.deepcopy(fault)
        del no_angle["energization"]["source"][which]["angle_deg"]
        errs = schema.validation_errors(no_angle)
        assert errs and any("angle_deg at both" in e["msg"] for e in errs), which
    # the lone source of the steady-state example may omit its angle: reference 0 deg, recorded
    base = loader.read_toml(examples_dir / "row_source_model_demo.toml")
    lone = copy.deepcopy(base)
    del lone["energization"]["source"]["terminal_1"]["angle_deg"]
    assert not schema.validation_errors(lone)
    model = engine(lone, "row_source_model_demo.toml").extras["source"]
    assert model.terminal_1.angle_deg == 0.0
    assert any("terminal 1 angle_deg not given" in n and "phase reference" in n for n in model.notes)
    assert engine(base, "row_source_model_demo.toml").extras["source"].notes == ()
    # a load or open terminal takes no angle
    bad = copy.deepcopy(base)
    bad["energization"]["source"]["terminal_2"]["angle_deg"] = 0.0
    errs = schema.validation_errors(bad)
    assert errs and any("load_impedance_ohm only" in e["msg"] for e in errs)
    # [fault_ladder] consistency: the ladder is 100 x 300 m with the fault at tower 50 (15000 m)
    chain = copy.deepcopy(fault)
    chain["energization"]["source"]["fault_chainage_m"] = 3000.0
    errs = schema.validation_errors(chain)
    assert errs and any("fault_chainage_m = 3000" in e["msg"] and "fault tower 50" in e["msg"] for e in errs)
    same = copy.deepcopy(fault)
    same["energization"]["source"]["fault_chainage_m"] = 15000.0
    assert not schema.validation_errors(same)
    assert engine(same, "fault_source_model_demo.toml").extras["source"].fault_chainage_source == "case file"
    length = copy.deepcopy(fault)
    length["energization"]["source"]["line_length_m"] = 20000.0
    errs = schema.validation_errors(length)
    assert errs and any("line_length_m = 20000" in e["msg"] and "ladder length 30000" in e["msg"] for e in errs)
    at_t2 = copy.deepcopy(fault)
    at_t2["energization"]["source"]["fault_at"] = "terminal_2"
    errs = schema.validation_errors(at_t2)
    assert errs and any("fault_tower = 100" in e["msg"] for e in errs)
    at_t2["fault_ladder"]["fault_tower"] = 100
    assert not schema.validation_errors(at_t2)
