"""Self-contained HTML (and optional PDF) report of a run directory (results layer, Phase 4).

Reads only EMI Tool's own artifacts (``result.json``, ``result.nc``, ``provenance.json``). The
HTML embeds the figures as base64 PNG so a single file travels with the study; the PDF stacks a
summary page and the figures (matplotlib's PDF backend, no extra dependency).
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import xarray as xr

from emitool.results import plots

#: Limitation statement in the HTML report header and on the PDF cover.
LIMITATION_NOTE = (
    "Independent implementation of published methods. PASS/FAIL rows compare results with the limits in the case file; "
    "results require review by a qualified engineer. No warranty (MIT License)."
)

_CSS = """
body { font-family: Segoe UI, Arial, sans-serif; margin: 2em auto; max-width: 1100px; color: #222; }
h1 { font-size: 1.6em; } h2 { font-size: 1.2em; margin-top: 1.6em; border-bottom: 1px solid #ccc; }
table { border-collapse: collapse; margin: 0.6em 0; font-size: 0.92em; }
th, td { border: 1px solid #ccc; padding: 0.25em 0.6em; text-align: left; }
th { background: #f0f0f0; } td.num { text-align: right; font-variant-numeric: tabular-nums; }
.pass { color: #0a7a2a; font-weight: 600; } .fail { color: #b00020; font-weight: 600; }
pre { background: #f7f7f7; padding: 0.8em; overflow-x: auto; font-size: 0.85em; }
img { max-width: 100%; border: 1px solid #ddd; margin: 0.4em 0; }
.note { color: #555; font-size: 0.9em; }
"""


def _esc(v: Any) -> str:
    return html.escape(str(v))


def _num(v: Any, sig: int = 4) -> str:
    if isinstance(v, bool) or v is None:
        return _esc(v)
    if isinstance(v, (int, float)):
        return format(v, f".{sig}g")
    return _esc(v)


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    head = "".join(f"<th>{_esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td class='num'>{_num(c)}</td>" if isinstance(c, (int, float)) and not isinstance(c, bool) else f"<td>{_esc(c)}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def _criteria_table(crit: list[dict]) -> str:
    if not crit:
        return "<p class='note'>No criteria evaluated (none given in the case file).</p>"
    rows = []
    for c in crit:
        verdict = "<span class='pass'>PASS</span>" if c["passed"] else "<span class='fail'>FAIL</span>"
        rows.append(f"<tr><td>{_esc(c['name'])}</td><td class='num'>{_num(c['value'])}</td><td class='num'>{_num(c['limit'])}</td><td class='num'>{c['margin_pct']:+.1f} %</td><td>{verdict}</td><td>{_esc(c.get('note', ''))}</td></tr>")
    return "<table><tr><th>criterion</th><th>value [V]</th><th>limit [V]</th><th>margin</th><th>result</th><th>note</th></tr>" + "".join(rows) + "</table>"


def _source_section(src: dict) -> str:
    """Source model table: terminals, line, currents and (fault mode) the fault contributions."""

    def _z(t: dict) -> str:
        if t["kind"] == "source":
            return f"Z = {t['z_source_ohm']} ohm" if t["z_source_ohm"] else f"Z1 = {t['z1_ohm']} ohm, Z0 = {t['z0_ohm']} ohm"
        return f"{t['load_impedance_ohm']} ohm per phase" if t["kind"] == "load" else ""

    def _phasors(d: dict, unit: str) -> str:
        return ", ".join(f"{nm} {p['magnitude']:.4g} {unit} /_{p['angle_deg']:.1f}" for nm, p in d.items())

    def _share(share: float | None) -> str:
        # None: open terminal, the share of a zero terminal current is undefined
        return "open terminal, no share" if share is None else f"{100.0 * share:.1f} %"

    rows = []
    signs = []
    for label, t in (("terminal 1", src["terminal_1"]), ("terminal 2", src["terminal_2"])):
        # a summary without terminal_current_a, charging_current_a or charging_share leaves
        # those cells empty
        shares = t.get("charging_share") or {}
        charging = ", ".join(f"{nm} {p['magnitude']:.4g} A ({_share(shares.get(nm))})" for nm, p in (t.get("charging_current_a") or {}).items())
        rows.append([label, t["kind"], "" if t["voltage_kv_ll"] is None else t["voltage_kv_ll"], "" if t["angle_deg"] is None else t["angle_deg"], _z(t), _phasors(t["voltage_v"], "V"), _phasors(t.get("terminal_current_a") or {}, "A"), charging])
        if t.get("terminal_current_sign"):
            signs.append(f"{label}: {t['terminal_current_sign']}")
    label = src.get("model_label") or ("charging on" if src.get("charging") else "charging off")
    out = "<h2>Source model</h2>"
    out += f"<p class='note'>voltage_impedance ({_esc(label)}): line {_num(src['line_length_m'])} m ({_esc(src['line_length_source'])}); phases {_esc(', '.join(src['phases']))}" + (f"; shields {_esc(', '.join(src['shields']))}" if src["shields"] else "") + "</p>"
    out += _table(["terminal", "kind", "V_ll [kV]", "angle [deg]", "impedance", "terminal voltage (phase to ground)", "terminal current", "charging current (share of the terminal current)"], rows)
    if signs:
        out += f"<p class='note'>Terminal current sign: {_esc('; '.join(signs))}. The sign follows the adjacent section current, so terminal 2 turns by 180 degrees between the steady-state and the fault table of the same circuit.</p>"
    cur = [[nm, c["magnitude"], c["angle_deg"]] for nm, c in src["currents_a"].items()] + [[nm, c["magnitude"], c["angle_deg"]] for nm, c in src["shield_currents_a"].items()]
    out += "<h3>Solved currents (series currents handed to the LEF engine)</h3>" + _table(["conductor", "|I| [A]", "angle [deg]"], cur)
    if src.get("fault"):
        f = src["fault"]
        out += "<h3>Fault</h3>" + _table(["model", "faulted phase", "chainage from terminal 1 [m]", "chainage source", "Z_f [ohm]", "I from terminal 1 [A]", "I from terminal 2 [A]", "I_f [A]", "V_f [V]", "charging current at the fault node"], [[f.get("fault_solve", ""), f["faulted_phase"], f["chainage_m"], f["chainage_source"], f["impedance_ohm"], f["i_from_terminal_1_a"]["magnitude"], f["i_from_terminal_2_a"]["magnitude"], f["i_fault_a"]["magnitude"], f["v_fault_v"]["magnitude"], _phasors(f.get("charging_current_at_fault_a", {}), "A")]])
    return out

def _mitigation_table(els: list[dict]) -> str:
    if not els:
        return ""
    rows = []
    for m in els:
        i = m["current_to_earth_a"]
        if m["kind"] == "decoupler":
            rows.append([m["name"], "decoupler", "", m["chainage_m"], m["chainage_m"], m["resistance_ohm"], "", "", i["magnitude"], i["angle_deg"], "", "", ""])
        else:
            rows.append([m["name"], "ribbon", m["model"], m["start_m"], m["end_m"], m["resistance_ohm"], m["conductance_s_per_m"], m["conductance_source"], i["magnitude"], i["angle_deg"], m.get("current_to_earth_gross_a", ""), m.get("ribbon_v_max_v", ""), m.get("bond_current_max_a", "")])
    head = ["element", "kind", "model", "start [m]", "end [m]", "R to earth [ohm]", "g [S/m]", "g source", "|I| to earth, net [A]", "angle [deg]", "gross [A]", "ribbon |V|max [V]", "bond |I|max [A]"]
    return "<h2>Mitigation elements</h2>" + _table(head, rows) + "<p class='note'>Net current to earth: phasor integral of g V over the ribbon (it cancels for an antisymmetric profile); gross: sum of the leakage magnitudes of the pieces. Decouplers: V / R at their chainage.</p>"


def _kind_sections(s: dict) -> str:
    kind = s.get("kind", "")
    parts: list[str] = []
    if s.get("source"):
        parts.append(_source_section(s["source"]))
    if kind == "soil_inversion":
        rows = []
        for i, lay in enumerate(s["layers"], start=1):
            rows.append([i, lay["rho_ohm_m"], lay.get("rho_ci95_factor") or "", "half-space" if lay["thickness_m"] is None else lay["thickness_m"], lay.get("thickness_ci95_factor") or "", "" if lay["depth_to_bottom_m"] is None else lay["depth_to_bottom_m"]])
        parts.append("<h2>Layer model</h2>" + _table(["layer", "rho [ohm-m]", "95 % factor", "thickness [m]", "95 % factor", "depth to bottom [m]"], rows))
        parts.append("<h2>Fit</h2>" + _table(["method", "layers", "curve type", "rel RMS [%]", "rms log", "chi2", "dof", "BIC", "converged"], [[s["method"], s["n_layers"], s.get("curve_type", ""), s["rms_rel_pct"], s["rms_log"], s["chi2"], s.get("dof", ""), s.get("bic", ""), s.get("converged", "")]]))
        if s.get("candidates"):
            parts.append("<h3>Layer-count candidates</h3>" + _table(["layers", "chi2", "BIC", "AIC", "rel RMS [%]"], [[c["n_layers"], c["chi2"], c.get("bic", ""), c.get("aic", ""), c["rms_rel_pct"]] for c in s["candidates"]]))
    elif kind == "inductive_lef":
        parts.append("<h2>Headline</h2>" + _table(["|V|max [V]", "at [m]", "|V| start [V]", "|V| end [V]", "|I|max [A]", "|E|max [V/km]", "sections", "length [m]", "shielding factor (min)"], [[s["v_max_v"], s["v_max_chainage_m"], s["v_start_v"], s["v_end_v"], s["i_max_a"], s["e_max_v_per_km"], s["n_sections"], s["length_m"], s["shielding_factor_min"]]]))
        pul = s["pul"]
        parts.append("<h2>Per-unit-length pipe parameters</h2>" + _table(["Z [ohm/km]", "Z_int [ohm/km]", "Z_earth [ohm/km]", "Y [S/km]", "gamma [1/km]", "Z0 [ohm]", "leakage length [km]", "earth model", "internal model"], [[pul["z_ohm_per_km"], pul["z_int_ohm_per_km"], pul["z_earth_ohm_per_km"], pul["y_s_per_km"], pul["gamma_per_km"], pul["z0_ohm"], pul["leakage_length_km"], pul["earth_model"], pul["internal_model"]]]))
        parts.append("<h2>Currents</h2>" + _table(["conductor", "|I| [A]", "angle [deg]"], [[nm, c["magnitude"], c["angle_deg"]] for nm, c in s["currents_a"].items()]))
        rows = [[k, sec["start_m"], sec["end_m"], sec["e_v_per_km"]["magnitude"], sec["e_v_per_km"]["angle_deg"], sec["shielding_factor"], ", ".join(f"{n}: {v:.2f}" for n, v in sec["horizontal_offset_m"].items())] for k, sec in enumerate(s["sections"])]
        parts.append("<h2>Sections</h2>" + _table(["#", "start [m]", "end [m]", "|E| [V/km]", "angle [deg]", "shielding", "offsets [m]"], rows))
        parts.append(_mitigation_table(s.get("mitigation", [])))
    elif kind in ("lf_grounding", "freq_grounding"):
        if "resistance_ohm" in s:
            parts.append("<h2>Headline</h2>" + _table(["R [ohm]", "GPR [V]", "I [A]", "segments", "nodes", "length [m]", "soil"], [[s["resistance_ohm"], s["gpr_v"], s["injection_a"], s["n_segments"], s["n_nodes"], s["total_length_m"], f"{s['soil']['kind']} rho_top={s['soil']['rho_top']}"]]))
        else:
            z = s["impedance_ohm"]
            parts.append("<h2>Headline</h2>" + _table(["f [Hz]", "Z real [ohm]", "Z imag [ohm]", "|Z| [ohm]", "angle [deg]", "GPR [V]", "far-node ratio", "segments"], [[s["frequency_hz"], z["real"], z["imag"], z["magnitude"], z["angle_deg"], s["gpr_v"], s["far_node_potential_ratio"], s["n_segments"]]]))
        if s.get("grids"):
            parts.append("<h2>Surface grids</h2>" + _table(["grid", "touch max [V]", "at (x, y) [m]", "step max [V]", "at (x, y) [m]", "potential max [V]", "method"], [[g["name"], g["touch_max_v"], str(tuple(round(v, 1) for v in g["touch_argmax_m"])), g["step_max_v"], str(tuple(round(v, 1) for v in g["step_argmax_m"])), g["potential_max_v"], g.get("method", "")] for g in s["grids"]]))
    elif kind == "em_fields":
        parts.extend(_fullwave_parts(s, "Headline"))
    elif kind == "transient":
        parts.extend(_transient_sections(s))
    elif kind == "fault_combined":
        parts.extend(_combined_sections(s))
    return "".join(parts)


def _fullwave_parts(s: dict, headline: str) -> list[str]:
    """Headline, earth and segment rule, sweep table and surface grids of a full-wave sweep summary
    (the em_fields run, or the ``harmonic`` part of a transient run)."""
    lf, mx, med, rule = s["low_frequency"], s["max_magnitude"], s["medium"], s["segment_rule"]
    z = lf["impedance_ohm"]
    kd_max = s.get("static_reference", {}).get("kd_max", 0.3)

    def _sr(row):
        m = row["impedance_static_reference_ohm"]["magnitude"]
        return "n/a (|k| D above the bound)" if m is None else m

    parts = [f"<h2>{_esc(headline)}</h2>" + _table(["f_low [Hz]", "Z real [ohm]", "Z imag [ohm]", "|Z| [ohm]", "angle [deg]", f"static reference |Z| [ohm] (|k| D <= {kd_max:g})", "GPR [V]", "I [A]", "|Z| max [ohm]", "at [Hz]", "segments", "nodes", "length [m]"], [[lf["frequency_hz"], z["real"], z["imag"], z["magnitude"], z["angle_deg"], _sr(lf), lf["gpr_v"], lf["injection_a"], mx["magnitude"], mx["frequency_hz"], s["n_segments"], s["n_nodes"], s["total_length_m"]]])]
    parts.append("<h2>Earth and segment rule</h2>" + _table(["rho [ohm-m]", "eps_r", "interface", "f_max [Hz]", "wavelength at f_max [m]", "skin depth at f_max [m]", "segments per wavelength", "longest segment [m]", "allowed [m]", "sweep time [s]"], [[med["rho_ohm_m"], med["eps_r"], "modified image theory" if med["interface"] else "none", rule["f_max_hz"], rule["wavelength_m_at_f_max"], rule["skin_depth_m_at_f_max"], rule["segments_per_wavelength"], rule["max_segment_m"], rule["allowed_max_segment_m"], s["timing"]["sweep_s"]]]))
    rows = [[r["frequency_hz"], r["impedance_ohm"]["magnitude"], r["impedance_ohm"]["angle_deg"], r["impedance_ohm"]["real"], r["impedance_ohm"]["imag"], _sr(r), r["impedance_static_reference_ohm"].get("kd", float("nan")), r["gauge_offset_ohm"]["real"], r["gauge_offset_ohm"]["imag"], r["gpr_v"], r["far_node_potential_ratio"], r["skin_depth_m"], r["mit_coefficient"]["real"], r["mit_coefficient"]["imag"]] for r in s["sweep"]]
    parts.append("<h2>Sweep</h2>" + _table(["f [Hz]", "|Z| [ohm]", "angle [deg]", "R [ohm]", "X [ohm]", f"static ref |Z| [ohm] (|k| D <= {kd_max:g})", "|k| D", "gauge term real [ohm]", "gauge term imag [ohm]", "GPR [V]", "far-node ratio", "skin depth [m]", "Gamma real", "Gamma imag"], rows))
    if s.get("grids"):
        parts.append("<h2>Surface grids</h2>" + _table(["grid", "f [Hz]", "touch max [V]", "at (x, y) [m]", "step max [V]", "at (x, y) [m]", "potential max [V]", "method"], [[g["name"], g["frequency_hz"], g["touch_max_v"], str(tuple(round(v, 1) for v in g["touch_argmax_m"])), g["step_max_v"], str(tuple(round(v, 1) for v in g["step_argmax_m"])), g["potential_max_v"], g.get("method", "")] for g in s["grids"]]))
    return parts


def _transient_sections(s: dict) -> list[str]:
    """Headline (R_LF, impulse impedance, impulse coefficient, crests, lag), the waveform, the grid
    and checks, the probes, then the harmonic sweep tables of the em_fields section."""
    cur, gpr, g, ck, wf = s["current"], s["gpr"], s["grid"], s["checks"], s["waveform"]
    us = 1.0e6

    def _opt(v):
        return "" if v is None else v

    parts = ["<h2>Headline</h2>" + _table(["R_LF [ohm]", "impulse impedance Z_imp = v_max / i_max [ohm]", "impulse coefficient A = Z_imp / R_LF", "GPR crest [V]", "at [us]", "current crest [A]", "at [us]", "lag [us]", "|Z| max of the sweep [ohm]", "at [Hz]", "touch crest max [V]", "step crest max [V]", "node crest max [V]", "node crest min [V]"], [[s["r_lf_ohm"], s["impulse_impedance_ohm"], s["impulse_coefficient"], gpr["crest_v"], gpr["crest_time_s"] * us, cur["crest_a"], cur["crest_time_s"] * us, gpr["lag_s"] * us, s["harmonic_max_magnitude_ohm"], s["harmonic_max_frequency_hz"], _opt(s.get("touch_crest_max_v")), _opt(s.get("step_crest_max_v")), s["node_crest_max_v"], s["node_crest_min_v"]]]) + "<p class='note'>Frequency-domain method (Grcev and Dawalibi 1990): I_k = dt rfft(i), V_k = H_k I_k, v = irfft(V) / dt with H the harmonic transfer functions of the full-wave sweep interpolated onto the FFT grid; impulse impedance and coefficient after Grcev 2009 (docs/transients.md).</p>"]
    wave_rows = [[k, v] for k, v in wf.items()]
    wave_rows += [["crest [A] (measured on the grid)", cur["crest_a"]], ["crest time [us]", cur["crest_time_s"] * us], ["10 % time [us]", cur["t10_s"] * us], ["90 % time [us]", cur["t90_s"] * us], ["10 to 90 % front [us]", cur["front_10_90_s"] * us], ["half-value time on the tail [us]", cur["half_value_time_s"] * us], ["charge [C]", cur["charge_c"]]]
    parts.append("<h2>Waveform</h2>" + _table(["parameter", "value"], wave_rows))
    grid_rows = [
        ["time step dt [s]", g["time_step_s"]], ["window T [s]", g["window_s"]], ["N_fft", g["n_fft"]], ["grid length L = N_fft dt [s]", g["length_s"]], ["df = 1 / L [Hz]", g["df_hz"]], ["f_nyq = 1 / (2 dt) [Hz]", g["f_nyquist_hz"]],
        ["tail: |i(t_last)| / crest (cutoff)", f"{ck['tail_ratio']:.3g} ({ck['tail_cutoff']:g})"], ["Nyquist: |I(f_nyq)| / max |I| (cutoff)", f"{ck['nyquist_ratio']:.3g} ({ck['spectrum_cutoff']:g})"],
        ["f_need [Hz] (highest bin above the cutoff)", ck["f_need_hz"]], ["sweep: f_1 / df (must be <= 1)", ck["sweep_min_over_df"]], ["sweep: f_need / f_M (must be <= 1)", ck["f_need_over_sweep_max"]],
        ["phase step max of the feed impedance [deg] (limit)", f"{ck['phase_step_max_deg']:.3g} ({ck['phase_step_max_deg_allowed']:g})"], ["phase step max of the probe transfers [deg]", ck.get("phase_step_max_deg_probes", "")], ["phase step max of the node potentials [deg] (informational)", ck.get("phase_step_max_deg_nodes", "")],
        ["f_need_product [Hz] (highest bin where |Z I| with Z held above f_M exceeds the cutoff) / f_M", f"{ck.get('f_need_product_hz', float('nan')):.4g} / {ck.get('f_need_product_over_sweep_max', float('nan')):.3g}"],
        ["propagation turn Re k R per sweep interval [deg], farthest probe point (R) and farthest node (R)", f"{ck.get('propagation_turn_max_deg_probes', 0.0):.3g} ({ck.get('farthest_probe_m', 0.0):.3g} m), {ck.get('propagation_turn_max_deg_nodes', 0.0):.3g} ({ck.get('farthest_node_m', 0.0):.3g} m); beyond 180 the unwrapped-phase check cannot see a turn"],
        ["DC mismatch |Z(f_1) - R_LF| / R_LF", ck["dc_mismatch"]], ["GPR at the end of the grid / crest", gpr["end_ratio"]],
    ]
    parts.append("<h2>Grid and checks</h2>" + _table(["item", "value"], grid_rows))
    for w in s.get("warnings", []):
        parts.append(f"<p class='note'><b>warning:</b> {_esc(w)}</p>")
    if s.get("probes"):
        rows = [[p["name"], str(tuple(p["point_m"])), "" if p["step_to_m"] is None else str(tuple(p["step_to_m"])), p["distance_to_feed_m"], _opt(p["touch_crest_v"]), _opt(None if p["touch_crest_time_s"] is None else p["touch_crest_time_s"] * us), _opt(p["step_crest_v"]), _opt(None if p["step_crest_time_s"] is None else p["step_crest_time_s"] * us), _opt(p["potential_crest_v"]), _opt(None if p["potential_crest_time_s"] is None else p["potential_crest_time_s"] * us), p["dc_transfer_v_per_a"]] for p in s["probes"]]
        parts.append(
            "<h2>Probes</h2>"
            + _table(["probe", "point [m]", "step partner [m]", "distance to feed [m]", "touch crest [V]", "at [us]", "step crest [V]", "at [us]", "potential crest [V] (Lorenz gauge)", "at [us]", "DC transfer [V/A]"], rows)
            + "<p class='note'>touch = v_feed(t) - phi_p(t) and step = phi_p(t) - phi_q(t) with q the step partner are the engineering quantities: the uniform first-order Lorenz-gauge term cancels in these differences. "
            "The probe potential phi_p(t), like the GPR, is the Lorenz-gauge potential relative to remote earth and carries that term (a half-derivative of the current), so its crest and the time of its crest depend on the convention and are listed for completeness only (docs/transients.md). Crests are of the absolute value.</p>"
        )
    parts.extend(_fullwave_parts(s["harmonic"], "Harmonic sweep (em_fields section)"))
    return parts


def _combined_sections(s: dict) -> list[str]:
    """Headline (coupled against superposed when both exist), appurtenances, ribbon conductive
    currents, decoupler currents and the inductive mitigation table of a ``fault_combined`` run."""
    ind, g = s["inductive"], s["grounding"]
    parts: list[str] = []
    head = ["model", "coating stress max [V]", "at [m]", "touch max [V]", "earth potential max at pipe [V]", "earth current [A]", "footing R [ohm]", "footing GPR [V]", "inductive |V|max [V]", "|E|max [V/km]"]
    if s.get("coupling") == "coupled":
        sup = s["superposition"]
        rows = [
            ["coupled", s["coating_stress_max_v"], s["coating_stress_max_chainage_m"], s["touch_max_v"], s["earth_potential_max_v"], s["earth_current_a"], s["footing_resistance_ohm"], s["gpr_v"], s["pipe_v_max_v"], ind["e_max_v_per_km"]],
            ["superposed", sup["coating_stress_max_v"], sup["coating_stress_max_chainage_m"], sup["touch_max_v"], sup["earth_potential_max_v"], s["earth_current_a"], g["resistance_ohm"], g["gpr_v"], ind["v_max_v"], ind["e_max_v_per_km"]],
        ]
        parts.append("<h2>Headline</h2>" + _table(head, rows) + "<p class='note'>Coupled: the pipe, its mitigation elements and the appurtenance grounds leak into the earth potential field of the faulted footing in one conductive system (footing R and GPR with the pipe system in the field, |V|max the coupled pipe potential); superposed: inductive pipe potential plus the footing's field alone (docs/combined.md).</p>")
        pl = s["pipe_leakage"]
        parts.append("<h2>Pipe leakage and solve</h2>" + _table(["pipe pieces", "piece length max [m]", "net leakage [A]", "gross leakage [A]", "density max [A/m]", "capacitive [A]", "unknowns", "kernel backend", "solve [s]", "total [s]"], [[len(pl["leakage_a"]), s["pipe_segment_m"], pl["total_a"]["magnitude"], pl["gross_a"], pl["density_max_a_per_m"], pl["capacitive_total_a"], s["n_unknowns"], s["kernel_backend"], s["timing"]["solve_time_s"], s["timing"]["total_s"]]]))
        if s.get("ribbons"):
            rows = [[r["name"], r["model"], r["start_m"], r["end_m"], r["n_segments"], r["current_to_earth_a"]["magnitude"], r["current_to_earth_a"]["angle_deg"], r["current_gross_a"], r.get("resistance_ohm_inductive") if r.get("resistance_ohm_inductive") is not None else ""] for r in s["ribbons"]]
            parts.append("<h2>Ribbon conductive currents</h2>" + _table(["ribbon", "model", "start [m]", "end [m]", "segments", "|I| to earth, net [A]", "angle [deg]", "gross [A]", "R used by the inductive part [ohm]"], rows) + "<p class='note'>Bare wire segments in the earth potential field, continuously bonded to the pipe; net current metal to soil (negative real part where the ribbon collects current from the footing's field), gross the sum of the segment magnitudes.</p>")
        if s.get("decouplers"):
            rows = [[d["name"], d["chainage_m"], d["ground"], d["resistance_ohm"], d.get("device_resistance_ohm", ""), d.get("electrode_resistance_ohm", ""), d["current_a"], d["current_angle_deg"], d.get("v_electrode_v", "")] for d in s["decouplers"]]
            parts.append("<h2>Decoupler currents (coupled)</h2>" + _table(["decoupler", "chainage [m]", "ground", "R total [ohm]", "device R [ohm]", "electrode R [ohm]", "|I| [A]", "angle [deg]", "|V| electrode [V]"], rows))
    else:
        parts.append("<h2>Headline</h2>" + _table(head, [["superposed", s["coating_stress_max_v"], s["coating_stress_max_chainage_m"], s["touch_max_v"], s["earth_potential_max_v"], s["earth_current_a"], g["resistance_ohm"], g["gpr_v"], ind["v_max_v"], ind["e_max_v_per_km"]]]))
    if s.get("appurtenances"):
        rows = [[a["name"], a["chainage_m"], a["ground"], a["resistance_ohm"] if a["resistance_ohm"] is not None else "", a["electrode_resistance_ohm"] if a["electrode_resistance_ohm"] is not None else "", a["v_app_v"], a["i_app_a"], a["v_electrode_v"] if a["v_electrode_v"] is not None else "", a["phi_grade_v"], a["touch_v"], a["touch_superposed_v"]] for a in s["appurtenances"]]
        parts.append("<h2>Appurtenances</h2>" + _table(["appurtenance", "chainage [m]", "ground", "R [ohm]", "electrode R [ohm]", "|V_app| [V]", "|I_app| [A]", "|V| electrode [V]", "|phi| grade [V]", "touch [V]", "touch superposed [V]"], rows) + "<p class='note'>touch = |V_app - phi(grade at x)|, V_app the pipe potential at the appurtenance; R is the lumped resistance to remote earth, or the lead and device resistance to the rod electrode (V_electrode = V_app - R I_app).</p>")
    parts.append(_mitigation_table(ind.get("mitigation", [])))
    return parts


def _render_html(summary: dict, prov: dict, figures: list[tuple[str, str]]) -> str:
    kind = summary.get("kind", "")
    title = f"EMI Tool report: {prov.get('case_name', '')} ({kind})"
    deps = ", ".join(f"{k} {v}" for k, v in prov.get("dependencies", {}).items())
    prov_rows = [["tool version", prov.get("tool_version", "")], ["run id", summary.get("run_id", prov.get("run_id", ""))], ["timestamp (UTC)", prov.get("timestamp_utc", "")], ["case file", prov.get("case_path", "")], ["case sha256", prov.get("case_sha256", "")], ["schema version", prov.get("schema_version", "")], ["python / platform", f"{prov.get('python', '')} / {prov.get('platform', '')}"], ["dependencies", deps], ["BLAS threads", str(prov.get("threads", ""))]]
    body = [f"<h1>{_esc(title)}</h1>", f"<p class='note'>{_esc(LIMITATION_NOTE)} Run {_esc(summary.get('run_id', ''))}.</p>"]
    body.append(_kind_sections(summary))
    body.append("<h2>Criteria</h2>" + _criteria_table(summary.get("criteria", [])))
    if summary.get("notes"):
        body.append("<h2>Notes</h2><ul>" + "".join(f"<li>{_esc(n)}</li>" for n in summary["notes"]) + "</ul>")
    for ttl, png in figures:
        body.append(f"<h2>{_esc(ttl)}</h2><img alt='{_esc(ttl)}' src='data:image/png;base64,{png}'/>")
    body.append("<h2>Provenance</h2>" + _table(["item", "value"], prov_rows))
    body.append("<h2>Solver settings</h2><pre>" + _esc(json.dumps(prov.get("settings", {}), indent=2, default=str)) + "</pre>")
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{_esc(title)}</title><style>{_CSS}</style></head><body>{''.join(body)}</body></html>"


def _pdf_cover_lines(summary: dict, prov: dict) -> list[str]:
    """Text of the PDF cover page: title, run, tool and case hash, the limitation note, the
    criteria verdicts and the solver notes."""
    lines = [f"EMI Tool report: {prov.get('case_name', '')} ({summary.get('kind', '')})", f"run {summary.get('run_id', '')}, {prov.get('timestamp_utc', '')}", f"tool {prov.get('tool_version', '')}, case sha256 {str(prov.get('case_sha256', ''))[:16]}...", LIMITATION_NOTE, ""]
    for c in summary.get("criteria", []):
        lines.append(f"{c['name']}: {c['value']:.4g} V vs {c['limit']:.4g} V -> {'PASS' if c['passed'] else 'FAIL'}")
    for n in summary.get("notes", []):
        lines.append(f"note: {n}")
    return lines


def build_report(run_dir: str | Path, pdf: bool = False) -> Path:
    """Write ``report.html`` (and ``report.pdf`` when ``pdf``) into ``run_dir``; return the path written."""
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    prov = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
    ds = xr.open_dataset(run_dir / "result.nc", engine="scipy")
    try:
        figs = plots.figures_for(summary.get("kind", ""), ds, summary)
    finally:
        ds.close()
    pngs = [(ttl, plots.fig_to_png_base64(fig)) for ttl, fig in figs]
    html_path = run_dir / "report.html"
    html_path.write_text(_render_html(summary, prov, pngs), encoding="utf-8")
    out = html_path
    if pdf:
        from matplotlib.backends.backend_pdf import PdfPages

        plt = plots._plt()
        pdf_path = run_dir / "report.pdf"
        with PdfPages(pdf_path) as pp:
            cover = plt.figure(figsize=(8.27, 11.69))
            lines = _pdf_cover_lines(summary, prov)
            cover.text(0.06, 0.95, "\n".join(lines), va="top", ha="left", fontsize=9, family="monospace", wrap=True)
            pp.savefig(cover)
            plt.close(cover)
            for _, fig in figs:
                pp.savefig(fig)
        out = pdf_path
    for _, fig in figs:
        plots._plt().close(fig)
    return out
