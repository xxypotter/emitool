"""2-D plots (matplotlib, imported lazily so the engine has no plotting dependency).

Figure builders take the run's xarray dataset and JSON summary (our own formats) and return
``(title, figure)`` pairs for the report; ``plot_sounding`` keeps the direct-object API.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np


def _plt():
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    return plt


def fig_to_png_base64(fig, dpi: int = 110) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def plot_sounding(sounding, rho_a_calc=None, model=None, path: str | Path | None = None, title: str = ""):
    """Log-log sounding curve with the fitted response and, if given, the layer model."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2 if model is not None else 1, figsize=(10, 4.5))
    ax = axes[0] if model is not None else axes
    x = sounding.abscissa_m
    ax.loglog(x, sounding.rho_a_ohm_m, "o", label="measured")
    if rho_a_calc is not None:
        ax.loglog(x, rho_a_calc, "-", label="model response")
    ax.set_xlabel("spacing a or AB/2 [m]")
    ax.set_ylabel("apparent resistivity [ohm-m]")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    ax.set_title(title or sounding.label)
    if model is not None:
        _layer_axis(axes[1], model.rho, model.interface_depths_m, float(np.max(x)))
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return Path(path)
    return fig


def _layer_axis(ax, rho, depths, x_max):
    depths = np.concatenate([[0.0], np.asarray(depths, float)])
    bottom = max(depths[-1] * 3.0, x_max) if depths.size > 1 else x_max
    z = np.concatenate([np.repeat(depths, 2)[1:], [bottom]])
    r = np.repeat(np.asarray(rho, float), 2)
    ax.semilogx(r, z)
    ax.invert_yaxis()
    ax.set_xlabel("resistivity [ohm-m]")
    ax.set_ylabel("depth [m]")
    ax.grid(True, which="both", alpha=0.3)
    ax.set_title("layer model")


# --------------------------------------------------------------------------------------
# Report figures from run datasets
# --------------------------------------------------------------------------------------
def soil_figures(ds, summary) -> list[tuple[str, object]]:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    x = ds["abscissa_m"].values
    axes[0].loglog(x, ds["rho_a_obs"].values, "o", label="measured")
    axes[0].loglog(x, ds["rho_a_calc"].values, "-", label="model response")
    axes[0].set_xlabel("spacing [m]")
    axes[0].set_ylabel("apparent resistivity [ohm-m]")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend()
    axes[0].set_title(f"{summary.get('method', '')}, {summary.get('n_layers', '')} layers, rel RMS {summary.get('rms_rel_pct', float('nan')):.2f} %")
    rho = ds["layer_rho"].values
    th = ds["layer_thickness"].values[:-1]
    _layer_axis(axes[1], rho, np.cumsum(th), float(np.max(x)))
    fig.tight_layout()
    return [("Sounding fit and layer model", fig)]


def lef_figures(ds, summary) -> list[tuple[str, object]]:
    plt = _plt()
    x = ds["chainage"].values
    fig1, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(x, ds["v_mag"].values, label="|V| pipe to remote earth")
    ax.set_xlabel("chainage [m]")
    ax.set_ylabel("|V| [V]")
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(x, ds["i_mag"].values, color="tab:orange", alpha=0.8, label="|I| pipe")
    ax2.set_ylabel("|I| [A]")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper center")
    ax.set_title(f"pipe potential and current, |V|max = {summary.get('v_max_v', float('nan')):.4g} V")
    fig1.tight_layout()
    fig2, (b1, b2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    b1.step(x, ds["e_mag_v_per_m"].values * 1e3, where="post")
    b1.set_ylabel("|E| [V/km]")
    b1.grid(True, alpha=0.3)
    b1.set_title("driving longitudinal field per section")
    for name in ds.data_vars:
        if name.startswith("offset_") and name.endswith("_m"):
            b2.plot(x, ds[name].values, label=name[len("offset_") : -2])
    b2.set_ylabel("horizontal offset [m]")
    b2.set_xlabel("chainage [m]")
    b2.grid(True, alpha=0.3)
    if b2.get_lines():
        b2.legend()
    fig2.tight_layout()
    figs = [("Pipe potential and current", fig1), ("Driving field and separations", fig2)]
    if "j_ac_a_per_m2" in ds:
        fig3, c1 = plt.subplots(figsize=(10, 3.6))
        c1.plot(x, ds["j_ac_a_per_m2"].values, color="tab:red", label="i_ac at the holiday")
        lim = next((c["limit"] for c in summary.get("criteria", []) if c.get("name") == "ac_corrosion_current_density_a_per_m2"), None)
        if lim is not None:
            c1.axhline(lim, color="k", ls="--", label=f"limit {lim:g} A/m2")
        c1.set_xlabel("chainage [m]")
        c1.set_ylabel("i_ac [A/m2]")
        c1.grid(True, alpha=0.3)
        c1.legend()
        acs = summary.get("ac_corrosion", {})
        c1.set_title(f"AC corrosion current density, holiday {1e4 * acs.get('holiday_area_m2', float('nan')):g} cm2, rho {acs.get('rho_ohm_m', float('nan')):g} ohm-m")
        fig3.tight_layout()
        figs.append(("AC corrosion current density", fig3))
    ribbons = [name for name in ds.data_vars if str(name).startswith("ribbon_v_mag_")]
    if ribbons:
        fig4, d1 = plt.subplots(figsize=(10, 4.2))
        d1.plot(x, ds["v_mag"].values, label="|V| pipe", linewidth=2.0)
        for name in ribbons:
            d1.plot(x, ds[name].values, "--", label=f"|V| ribbon {str(name)[len('ribbon_v_mag_'):]}")
        for m in summary.get("mitigation", []):
            for xb in (m.get("bonds") or {}).get("chainage_m", []):
                d1.axvline(xb, color="0.8", linewidth=0.6, zorder=0)
        d1.set_xlabel("chainage [m]")
        d1.set_ylabel("|V| [V]")
        d1.grid(True, alpha=0.3)
        d1.legend()
        d1.set_title("ribbon potential against the pipe potential (bonds marked)")
        fig4.tight_layout()
        figs.append(("Ribbon potential against pipe potential", fig4))
    return figs


def grounding_figures(ds, summary) -> list[tuple[str, object]]:
    plt = _plt()
    from matplotlib.collections import LineCollection

    out = []
    if "segment_ax_m" in ds:
        fig, ax = plt.subplots(figsize=(7, 6.5))
        a = np.column_stack([ds["segment_ax_m"].values, ds["segment_ay_m"].values])
        b = np.column_stack([ds["segment_bx_m"].values, ds["segment_by_m"].values])
        dens = ds["leakage_density_a_per_m"].values
        lc = LineCollection(np.stack([a, b], axis=1), array=dens, cmap="viridis", linewidths=2.5)
        ax.add_collection(lc)
        ax.autoscale()
        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title("conductor layout, leakage density [A/m]")
        fig.colorbar(lc, ax=ax, shrink=0.8)
        fig.tight_layout()
        out.append(("Conductor layout and leakage density", fig))
    k = 0
    while f"grid{k}_potential_v" in ds:
        xg, yg = ds[f"grid{k}_x"].values, ds[f"grid{k}_y"].values
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, var, title in zip(axes, (f"grid{k}_potential_v", f"grid{k}_touch_v"), ("surface potential [V]", "touch voltage [V]"), strict=True):
            cs = ax.contourf(xg, yg, ds[var].values, levels=30, cmap="magma")
            ax.set_aspect("equal")
            ax.set_xlabel("x [m]")
            ax.set_ylabel("y [m]")
            ax.set_title(title)
            fig.colorbar(cs, ax=ax, shrink=0.85)
        fig.tight_layout()
        out.append((f"Surface grid {k}: potential and touch voltage", fig))
        k += 1
    return out


def combined_figures(ds, summary) -> list[tuple[str, object]]:
    plt = _plt()
    x = ds["chainage"].values
    fig, ax = plt.subplots(figsize=(10, 4.5))
    coupling = str(summary.get("coupling", ds.attrs.get("coupling", "superposition")))
    if coupling == "coupled":
        # store.combined_dataset writes the coupled pipe profile into v_mag and the inductive one beside it
        ax.plot(x, ds["v_mag"].values, label="|V| pipe (coupled)")
        if "v_mag_inductive" in ds:
            ax.plot(x, ds["v_mag_inductive"].values, label="|V| pipe (inductive)", linestyle=":")
    else:
        ax.plot(x, ds["v_mag"].values, label="|V| pipe (inductive)")
    ax.plot(x, ds["earth_potential_mag"].values, label="|phi| earth at pipe depth (conductive)")
    ax.plot(x, ds["coating_stress_v"].values, label="coating stress |V - phi|", linewidth=2.2)
    ax.plot(x, ds["touch_v"].values, label="touch |V - phi(grade)|", linestyle="--")
    ax.set_xlabel("chainage [m]")
    ax.set_ylabel("[V]")
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_title(f"combined fault ({summary.get('coupling', 'superposition')}): coating stress max {summary.get('coating_stress_max_v', float('nan')):.4g} V")
    fig.tight_layout()
    figs = [("Combined fault profile", fig)]
    if "coating_stress_superposed_v" in ds:
        figs.append(("Coupled against superposed coating stress", coupled_vs_superposed_figure(ds, summary)))
    figs.extend(grounding_figures(ds, summary))
    return figs


def coupled_vs_superposed_figure(ds, summary):
    """Upper panel: coating stress and touch of the coupled solve against the superposition, with
    the appurtenance touch values as markers; lower panel: the pipe leakage density per piece."""
    plt = _plt()
    x = ds["chainage"].values
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    ax.plot(x, ds["coating_stress_superposed_v"].values, color="0.55", linewidth=1.6, label="coating stress, superposed")
    ax.plot(x, ds["coating_stress_v"].values, color="tab:blue", linewidth=2.2, label="coating stress, coupled")
    ax.plot(x, ds["touch_superposed_v"].values, color="0.55", linestyle="--", label="touch along the pipe, superposed")
    ax.plot(x, ds["touch_v"].values, color="tab:red", linestyle="--", label="touch along the pipe, coupled")
    for a in summary.get("appurtenances", []):
        ax.plot([a["chainage_m"]], [a["touch_v"]], marker="o", color="tab:red", linestyle="none")
        ax.plot([a["chainage_m"]], [a["touch_superposed_v"]], marker="o", color="0.55", linestyle="none", markerfacecolor="none")
        ax.annotate(a["name"], (a["chainage_m"], a["touch_v"]), textcoords="offset points", xytext=(4, 4), fontsize=8)
    for r in summary.get("ribbons", []):
        ax.axvspan(r["start_m"], r["end_m"], color="tab:green", alpha=0.08, label=f"ribbon {r['name']}")
    ax.set_ylabel("[V]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(f"coupled {summary.get('coating_stress_max_v', float('nan')):.4g} V against superposed {summary.get('superposition', {}).get('coating_stress_max_v', float('nan')):.4g} V coating stress (appurtenance touch as markers)")
    if "pipe_leakage_density_a_per_m" in ds:
        xs = ds["pipe_piece_start_m"].values
        xe = ds["pipe_piece_end_m"].values
        dens = ds["pipe_leakage_density_a_per_m"].values
        bx.step(np.append(xs, xe[-1]), np.append(dens, dens[-1]), where="post", color="tab:purple")
        bx.set_ylabel("pipe leakage [A/m]")
    bx.set_xlabel("chainage [m]")
    bx.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig

def _fullwave_layout_figure(ds) -> tuple[str, object]:
    """Conductor layout coloured by the leakage density at the lowest sweep frequency: the plan
    view (x, y), or the elevation (x, z) when the conductors have no plan extent (a single vertical
    electrode projects to a point in plan and the plan view would be blank)."""
    plt = _plt()
    from matplotlib.collections import LineCollection

    f = ds["frequency"].values
    a = np.column_stack([ds["segment_ax_m"].values, ds["segment_ay_m"].values, ds["segment_az_m"].values])
    b = np.column_stack([ds["segment_bx_m"].values, ds["segment_by_m"].values, ds["segment_bz_m"].values])
    pts = np.vstack([a, b])
    plan = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
    vertical = float(np.ptp(pts[:, 2]))
    elevation = plan <= 1e-9 + 1e-3 * vertical
    cols = [0, 2] if elevation else [0, 1]
    fig, ax = plt.subplots(figsize=(7, 6.5))
    dens = ds["leakage_density_a_per_m"].values[0]
    lc = LineCollection(np.stack([a[:, cols], b[:, cols]], axis=1), array=dens, cmap="viridis", linewidths=2.5)
    ax.add_collection(lc)
    ax.autoscale()
    if elevation:
        half = 0.15 * max(vertical, 1.0)
        ax.set_xlim(float(pts[:, 0].min()) - half, float(pts[:, 0].max()) + half)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]" if elevation else "y [m]")
    view = "elevation (x, z), the conductors have no plan extent" if elevation else "plan view"
    ax.set_title(f"conductor layout, {view}; leakage density [A/m] at {f[0]:g} Hz", fontsize=10)
    fig.colorbar(lc, ax=ax, shrink=0.8)
    fig.tight_layout()
    return ("Conductor layout and low-frequency leakage density", fig)


def transient_figures(ds, summary) -> list[tuple[str, object]]:
    """(1) i(t) and v(t) with the crests marked, (2) |Z(f)| with the sweep points, the interpolated
    curve on the FFT grid and the normalised current spectrum with f_need and f_M marked, (3) the
    transient impedance z(t) = v / i with Z_imp and R_LF, (4) the probe touch and step waveforms
    when probes exist, then the conductor layout of the full-wave set. The time-domain figures
    have two columns: the window up to the last instant where the current exceeds 1 % of its crest
    (the full window is stated in the title) and a front panel of five current crest times, where
    the crests, the lead of the GPR and the early excursion of z(t) are readable."""
    plt = _plt()
    t_us = ds["time"].values * 1e6
    i = ds["transient_current_a"].values
    v = ds["transient_gpr_v"].values
    cur, gpr, checks = summary.get("current", {}), summary.get("gpr", {}), summary.get("checks", {})
    live = np.nonzero(np.abs(i) > 0.01 * np.max(np.abs(i)))[0]
    t_show = float(t_us[min(int(live[-1]) + 1, t_us.size - 1)]) if live.size else float(t_us[-1])
    t_show = max(t_show, float(t_us[min(50, t_us.size - 1)]))
    t_front = min(t_show, max(5.0 * float(t_us[int(np.argmax(np.abs(i)))]), float(t_us[min(50, t_us.size - 1)])))
    spans = ((t_show, "window to the 1 % current instant"), (t_front, f"front: 0 to {t_front:.3g} us"))
    k_v = int(np.argmax(np.abs(v)))
    wf = summary.get("waveform", {})
    out = []
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex="col", sharey="row")
    for col, (t_max, label) in enumerate(spans):
        a1, a2 = axes[0, col], axes[1, col]
        a1.plot(t_us, i, color="tab:orange")
        if cur:
            a1.plot([cur["crest_time_s"] * 1e6], [cur["crest_a"] * cur.get("polarity", 1)], "o", color="k")
            a1.annotate(f"{cur['crest_a']:.4g} A at {cur['crest_time_s'] * 1e6:.3g} us", (cur["crest_time_s"] * 1e6, cur["crest_a"] * cur.get("polarity", 1)), textcoords="offset points", xytext=(8, -4), fontsize=8)
        a1.grid(True, alpha=0.3)
        a1.set_title(label if col else f"injected current ({wf.get('kind', '')}) and GPR at the feed; window {ds.attrs.get('window_s', float('nan')) * 1e6:.4g} us, N_fft = {ds.attrs.get('n_fft', '')}, dt = {ds.attrs.get('time_step_s', float('nan')) * 1e9:.4g} ns; {label}", fontsize=10)
        a2.plot(t_us, v, color="tab:blue")
        if gpr:
            a2.plot([gpr["crest_time_s"] * 1e6], [v[k_v]], "o", color="k")
            a2.annotate(f"{gpr['crest_v']:.4g} V at {gpr['crest_time_s'] * 1e6:.3g} us", (gpr["crest_time_s"] * 1e6, v[k_v]), textcoords="offset points", xytext=(8, -4), fontsize=8)
        a2.set_xlabel("time [us]")
        a2.grid(True, alpha=0.3)
        a2.set_xlim(0.0, t_max)
    axes[0, 0].set_ylabel("i(t) [A]")
    axes[1, 0].set_ylabel("v(t) at the feed [V]")
    fig.tight_layout()
    out.append(("Injected current and transient GPR", fig))
    # |Z(f)| and the current spectrum
    f_sw = ds["frequency"].values
    f_fft = ds["fft_frequency"].values
    fig, (b1, b2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    b1.loglog(f_fft[1:], ds["impedance_interpolated_magnitude_ohm"].values[1:], color="tab:blue", label="|Z| interpolated on the FFT grid (held above f_M)")
    b1.loglog(f_sw, ds["impedance_magnitude_ohm"].values, "o", color="k", markersize=4, label="|Z| at the sweep frequencies")
    b1.axhline(ds.attrs.get("r_lf_ohm", float("nan")), color="0.5", linestyle=":", label="R_LF (DC bin)")
    b1.set_ylabel("|Z| [ohm]")
    b1.grid(True, which="both", alpha=0.3)
    b1.legend(fontsize=8)
    b1.set_title("harmonic impedance at the feed and the current spectrum")
    spec = ds["current_spectrum_a_s"].values
    b2.loglog(f_fft[1:], spec[1:] / np.max(spec), color="tab:orange", label="|I(f)| / max")
    if checks:
        b2.axvline(checks.get("f_need_hz", float("nan")), color="tab:red", linestyle="--", label=f"f_need = {checks.get('f_need_hz', float('nan')):.3g} Hz")
        b2.axvline(checks.get("sweep_max_hz", float("nan")), color="k", linestyle="-.", label=f"f_M = {checks.get('sweep_max_hz', float('nan')):.3g} Hz")
        b2.axhline(checks.get("spectrum_cutoff", float("nan")), color="0.5", linestyle=":", label=f"spectrum_cutoff = {checks.get('spectrum_cutoff', float('nan')):g}")
    b2.set_ylabel("|I(f)| / max")
    b2.set_xlabel("frequency [Hz]")
    b2.set_ylim(1e-9, 2.0)
    b2.grid(True, which="both", alpha=0.3)
    b2.legend(fontsize=8)
    fig.tight_layout()
    out.append(("Harmonic impedance on the FFT grid and current spectrum", fig))
    # transient impedance
    z_t = ds["transient_impedance_ohm"].values
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for col, (t_max, label) in enumerate(spans):
        ax = axes[col]
        ax.plot(t_us, z_t, color="tab:purple", label="z(t) = v(t) / i(t) where |i| > 1 % of its crest")
        ax.axhline(ds.attrs.get("impulse_impedance_ohm", float("nan")), color="k", linestyle="--", label=f"Z_imp = v_max / i_max = {ds.attrs.get('impulse_impedance_ohm', float('nan')):.4g} ohm")
        ax.axhline(ds.attrs.get("r_lf_ohm", float("nan")), color="0.5", linestyle=":", label=f"R_LF = {ds.attrs.get('r_lf_ohm', float('nan')):.4g} ohm")
        ax.set_xlim(0.0, t_max)
        ax.set_xlabel("time [us]")
        ax.grid(True, alpha=0.3)
        ax.set_title(label if col else f"transient impedance, impulse coefficient A = Z_imp / R_LF = {ds.attrs.get('impulse_coefficient', float('nan')):.3f}; {label}", fontsize=10)
    axes[0].set_ylabel("z(t) [ohm]")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    out.append(("Transient impedance", fig))
    if "probe_touch_v" in ds:
        names = [str(n) for n in ds["probe_name"].values]
        fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex="col", sharey="row")
        for col, (t_max, label) in enumerate(spans):
            c1, c2 = axes[0, col], axes[1, col]
            for j, name in enumerate(names):
                c1.plot(t_us, ds["probe_touch_v"].values[:, j], label=f"touch {name}")
                step = ds["probe_step_v"].values[:, j]
                if np.any(np.isfinite(step)):
                    c2.plot(t_us, step, label=f"step {name}")
            c1.plot(t_us, v, color="0.6", linestyle=":", label="GPR at the feed")
            c1.grid(True, alpha=0.3)
            c1.set_title(label if col else f"probe touch and step waveforms (the engineering quantities; the uniform Lorenz-gauge term cancels in them); {label}", fontsize=10)
            c2.set_xlabel("time [us]")
            c2.set_xlim(0.0, t_max)
            c2.grid(True, alpha=0.3)
        axes[0, 0].set_ylabel("touch = v_feed - phi_p [V]")
        axes[1, 0].set_ylabel("step = phi_p - phi_q [V]")
        axes[0, 0].legend(fontsize=8)
        if axes[1, 0].get_lines():
            axes[1, 0].legend(fontsize=8)
        fig.tight_layout()
        out.append(("Probe touch and step", fig))
    out.append(_fullwave_layout_figure(ds))
    return out


def fullwave_figures(ds, summary) -> list[tuple[str, object]]:
    """|Z(f)| and angle(f) with the static-referenced magnitude (NaN, so absent, above the bound
    |k| D <= ``static_reference_kd_max`` of the dataset), the GPR against frequency, the conductor
    layout coloured by the low-frequency leakage density, and the surface grids at the lowest and
    the highest frequency."""
    plt = _plt()

    f = ds["frequency"].values
    out = []
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    axes[0].loglog(f, ds["impedance_magnitude_ohm"].values, marker="o", label="|Z| (Lorenz-gauge potential at the feed)")
    kd_max = ds.attrs.get("static_reference_kd_max", float("nan"))
    axes[0].loglog(f, ds["impedance_static_reference_magnitude_ohm"].values, linestyle="--", label=f"|Z| static reference (gauge term removed; shown while |k| D <= {kd_max:g})")
    axes[0].set_ylabel("|Z| [ohm]")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend()
    axes[0].set_title("harmonic impedance at the injection node")
    axes[1].semilogx(f, ds["impedance_angle_deg"].values, marker="o")
    axes[1].semilogx(f, ds["impedance_static_reference_angle_deg"].values, linestyle="--")
    axes[1].set_ylabel("angle [deg]")
    axes[1].set_xlabel("frequency [Hz]")
    axes[1].grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    out.append(("Harmonic impedance |Z(f)| and angle", fig))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.loglog(f, ds["gpr_v"].values, marker="o", label="|V| at the injection node")
    far = ds["node_potential_v"].values.min(axis=1)
    ax.loglog(f, far, marker="s", linestyle="--", label="smallest node |V|")
    ax.set_xlabel("frequency [Hz]")
    ax.set_ylabel("[V]")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    ax.set_title(f"GPR against frequency, I = {ds.attrs.get('injection_a', float('nan')):g} A")
    fig.tight_layout()
    out.append(("GPR against frequency", fig))
    out.append(_fullwave_layout_figure(ds))
    k = 0
    while f"grid{k}_potential_v" in ds:
        xg, yg = ds[f"grid{k}_x"].values, ds[f"grid{k}_y"].values
        for i in sorted({0, f.size - 1}):
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            for ax, var, title in zip(axes, (f"grid{k}_potential_v", f"grid{k}_touch_v"), ("surface potential [V]", "touch voltage [V]"), strict=True):
                cs = ax.contourf(xg, yg, ds[var].values[i], levels=30, cmap="magma")
                ax.set_aspect("equal")
                ax.set_xlabel("x [m]")
                ax.set_ylabel("y [m]")
                ax.set_title(f"{title} at {f[i]:g} Hz")
                fig.colorbar(cs, ax=ax, shrink=0.85)
            fig.tight_layout()
            out.append((f"Surface grid {k} at {f[i]:g} Hz: potential and touch voltage", fig))
        k += 1
    return out


def figures_for(kind: str, ds, summary) -> list[tuple[str, object]]:
    if kind == "soil_inversion":
        return soil_figures(ds, summary)
    if kind == "inductive_lef":
        return lef_figures(ds, summary)
    if kind in ("lf_grounding", "freq_grounding"):
        return grounding_figures(ds, summary)
    if kind == "fault_combined":
        return combined_figures(ds, summary)
    if kind == "em_fields":
        return fullwave_figures(ds, summary)
    if kind == "transient":
        return transient_figures(ds, summary)
    return []
