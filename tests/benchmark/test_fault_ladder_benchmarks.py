"""Phase 6 acceptance: fault current distribution along a shield-wired line (ladder network).

Published anchors (Endrenyi 1967; Sverak; IEEE Std 80 Annex C method; IEEE Std 367):
* Ladder network: shield wire spans (series impedance Z_s per span) between towers with footing
  resistance R_t. The input impedance of a semi-infinite uniform ladder satisfies
  Z_inf = Z_s + R_t Z_inf / (R_t + Z_inf), i.e. Z_inf = (Z_s + sqrt(Z_s^2 + 4 Z_s R_t)) / 2.
* Fault at a mid-line tower, no phase-to-shield coupling: the two half-lines act as Z_inf each,
  in parallel with the faulted footing: I_footing = I_f (Z_inf / 2) / (R_t + Z_inf / 2).
* With coupling, the induced EMF in the shield wire reduces the earth-return current (the
  coupling factor of IEEE 80 Annex C); the split factor must drop as the mutual impedance grows.
* Current conservation: injected fault current equals the sum of all earth currents.
"""

from __future__ import annotations

import numpy as np
import pytest

from emitool.engine.lines import fault_ladder

Z_S = 0.3 + 0.9j  # shield wire self impedance per span (ohm)
Z_M = 0.05 + 0.25j  # phase-to-shield mutual per span (ohm)


def _uniform(n_spans=200, r_t=20.0, r_term=(0.5, 0.5), z_s=Z_S, z_m=0j):
    return fault_ladder.LadderLine(
        span_impedances_ohm=np.full(n_spans, z_s, dtype=complex),
        mutual_impedances_ohm=np.full(n_spans, z_m, dtype=complex),
        tower_resistances_ohm=np.full(n_spans - 1, r_t),
        terminal_resistances_ohm=r_term,
        span_lengths_m=np.full(n_spans, 300.0),
    )


def test_semi_infinite_ladder_input_impedance_closed_form():
    r_t = 20.0
    z_inf = fault_ladder.semi_infinite_ladder_impedance(Z_S, r_t)
    assert z_inf == pytest.approx((Z_S + np.sqrt(Z_S**2 + 4 * Z_S * r_t)) / 2, rel=1e-12)
    assert z_inf == pytest.approx(Z_S + r_t * z_inf / (r_t + z_inf), rel=1e-12)
    # a long uniform ladder solved numerically reproduces it: inject 1 A at one end, open far end
    line = _uniform(n_spans=400, r_t=r_t, r_term=(1e12, 1e12))
    sol = fault_ladder.solve_fault(
        line, fault_tower=0, i_from_terminal_1=0.0, i_from_terminal_2=1.0
    )
    assert sol.node_potentials[0] / 1.0 == pytest.approx(z_inf, rel=1e-6)


def test_mid_line_fault_without_coupling_closed_form():
    r_t = 25.0
    line = _uniform(n_spans=400, r_t=r_t)
    k = 200
    sol = fault_ladder.solve_fault(line, fault_tower=k, i_from_terminal_1=6000.0, i_from_terminal_2=4000.0)
    z_inf = fault_ladder.semi_infinite_ladder_impedance(Z_S, r_t)
    z_half = z_inf / 2.0
    i_foot_ref = 10000.0 * z_half / (r_t + z_half)
    assert sol.tower_currents[k] == pytest.approx(i_foot_ref, rel=1e-4)
    assert sol.fault_current == pytest.approx(10000.0)
    # conservation: all injected current returns through the earth somewhere
    assert np.sum(sol.tower_currents) + np.sum(sol.terminal_currents) == pytest.approx(sol.fault_current, rel=1e-9)
    # the footing takes only part of the current; the rest leaves along both shield directions
    assert abs(sol.shield_currents[k - 1]) > 0 and abs(sol.shield_currents[k]) > 0
    assert abs(sol.tower_currents[k]) < sol.fault_current
    assert sol.gpr_fault_v == pytest.approx(abs(sol.tower_currents[k]) * r_t, rel=1e-12)
    # tower currents decay away from the fault
    mags = np.abs(sol.tower_currents)
    assert mags[k] > mags[k + 10] > mags[k + 50]


def test_coupling_reduces_earth_return_and_split_factor_bounds():
    line_nc = _uniform(z_m=0j)
    line_c = _uniform(z_m=Z_M)
    k = 100
    s_nc = fault_ladder.solve_fault(line_nc, fault_tower=k, i_from_terminal_1=5000.0, i_from_terminal_2=5000.0)
    s_c = fault_ladder.solve_fault(line_c, fault_tower=k, i_from_terminal_1=5000.0, i_from_terminal_2=5000.0)
    assert 0.0 < s_c.split_factor < s_nc.split_factor <= 1.0
    # the net inducing current in the spans next to the fault (phase + shield) is below the phase current
    net = s_c.net_span_currents(np.array([5000.0] * k + [-5000.0] * (200 - k)))
    assert abs(net[k - 1]) < 5000.0 and abs(net[k]) < 5000.0
    # the fault-tower GPR is lower with coupling (less current into the footing)
    assert s_c.gpr_fault_v < s_nc.gpr_fault_v


def test_fault_at_terminal_and_single_span_cases():
    line = _uniform(n_spans=3, r_t=10.0, r_term=(1.0, 2.0))
    sol = fault_ladder.solve_fault(
        line, fault_tower=0, i_from_terminal_1=100.0, i_from_terminal_2=0.0
    )
    assert sol.terminal_currents[0] + np.sum(sol.tower_currents) + sol.terminal_currents[1] == pytest.approx(100.0, rel=1e-9)
    assert sol.node_potentials[0] == pytest.approx(sol.terminal_currents[0] * 1.0, rel=1e-12)
    with pytest.raises(ValueError):
        fault_ladder.solve_fault(line, fault_tower=7, i_from_terminal_1=1.0, i_from_terminal_2=0.0)


def test_lef_with_fault_ladder_currents_and_standalone_mode(examples_dir, tmp_path):
    """The ROW example with per-span currents: far from the fault the ladder's shield current equals
    the continuously-grounded value; the split factor replaces the input; the standalone mode runs."""
    import json

    from typer.testing import CliRunner

    from emitool.cli.main import app
    from emitool.io import loader

    loaded = loader.load_case(examples_dir / "fault_ladder_demo.toml")
    eng = loader.to_engine(loaded)
    pipe = next(c for c in eng.conductors if c.kind == "pipe")
    energized = [c for c in eng.conductors if c.kind != "pipe"]
    from emitool.engine.lines import lef

    res = lef.run_inductive_lef(pipe, energized, 100.0, eng.energization, list(eng.terminations), shield_model="fault_ladder", fault_ladder_spec=eng.extras["fault_ladder"], observation_spacing_m=10.0)
    assert res.fault_ladder is not None and 0.0 < res.fault_ladder.split_factor < 1.0
    sec = res.sections[0]
    i_p, i_s = sec.currents_a["phase_a"], sec.currents_a["shield_w"]
    assert abs(i_p) == pytest.approx(6000.0, rel=1e-9)  # exposure lies on the terminal-1 side of the fault
    assert 0.1 < abs(i_s) / abs(i_p) < 0.9 and sec.shielding_factor < 1.0
    # the exposure sits about one span from the fault: the shield carries both the induced current and a share
    # of the fault return, so it exceeds the continuously-grounded induced value; far spans converge to it
    computed = lef.run_inductive_lef(pipe, energized, 100.0, eng.energization, list(eng.terminations), shield_model="computed", observation_spacing_m=10.0)
    i_s_cg = computed.sections[0].currents_a["shield_w"] * 6000.0 / abs(computed.sections[0].currents_a["phase_a"])
    far = res.fault_ladder.shield_currents[5]  # 45 spans from the fault
    assert abs(far) == pytest.approx(abs(i_s_cg), rel=5e-2)
    # standalone fault_distribution mode through the CLI
    text = (examples_dir / "fault_ladder_demo.toml").read_text(encoding="utf-8").replace('mode = "inductive_lef"', 'mode = "fault_distribution"')
    case = tmp_path / "fd.toml"
    case.write_text(text, encoding="utf-8")
    r = CliRunner().invoke(app, ["run", str(case), "--out", str(tmp_path), "--json"])
    assert r.exit_code == 0, r.output
    s = json.loads(r.output)
    assert s["kind"] == "fault_distribution" and s["split_factor"] == pytest.approx(res.fault_ladder.split_factor, rel=1e-9)
    assert len(s["nodes"]["potential_v"]) == 101 and s["gpr_fault_v"] > 0
    # the inductive run through the CLI reports the ladder summary alongside
    r = CliRunner().invoke(app, ["run", str(examples_dir / "fault_ladder_demo.toml"), "--out", str(tmp_path), "--json"])
    assert r.exit_code == 0, r.output
    s2 = json.loads(r.output)
    assert s2["fault_ladder"]["split_factor"] == pytest.approx(
        res.fault_ladder.split_factor, rel=1e-9
    )
    assert s2["v_max_v"] == pytest.approx(res.v_max, rel=1e-9)


def test_from_conductor_geometry_builds_consistent_ladder():
    """Span impedances from the Phase 2 kernels: a uniform line gives uniform spans."""
    from emitool.engine.lines import pul

    shield = pul.LineConductor("sw", 0.0, 24.0, 0.0056, 0.0044, 2.0e-3, kind="shield")
    phase = pul.LineConductor("a", 0.0, 18.0, 0.0153, 0.0122, 1.0e-4, phase="A")
    line = fault_ladder.ladder_from_geometry(phase, shield, frequency_hz=60.0, rho_ohm_m=100.0, span_lengths_m=np.full(10, 300.0), tower_resistances_ohm=np.full(9, 15.0), terminal_resistances_ohm=(0.5, 0.5))
    assert np.allclose(line.span_impedances_ohm, line.span_impedances_ohm[0])
    assert line.span_impedances_ohm[0].real > 2.0e-3 * 300.0  # internal plus earth resistance
    assert abs(line.mutual_impedances_ohm[0]) < abs(line.span_impedances_ohm[0])
    sol = fault_ladder.solve_fault(line, fault_tower=5, i_from_terminal_1=3000.0, i_from_terminal_2=2000.0)
    assert 0.0 < sol.split_factor < 1.0
    assert sol.summary()["split_factor"] == pytest.approx(sol.split_factor)
