"""IEEE Std 80 closed forms (design 4.4(a)).

Sverak grid resistance, the effective-conductor-count factors, Km / Ki / Ks / Kii / Kh, mesh and
step voltages, and the Schwarz grid-plus-rods combination. The expressions are the published
IEEE Std 80 equations as widely reproduced in textbooks and papers; they are flagged
NEEDS-CONFIRMATION against the licensed text (design 4.4), and reproducing the standard's own
Annex B.1 worked example is the check applied in the test suite. The Schwarz k1, k2 curve readings
are inputs here, never fitted from memory.
"""

from __future__ import annotations

import numpy as np

from emitool.engine.criteria import limits


def sverak_resistance(rho: float, area_m2: float, total_length_m: float, depth_m: float) -> float:
    """Rg = rho [ 1/L_T + 1/sqrt(20 A) (1 + 1/(1 + h sqrt(20/A))) ]."""
    return rho * (1.0 / total_length_m + (1.0 / np.sqrt(20.0 * area_m2)) * (1.0 + 1.0 / (1.0 + depth_m * np.sqrt(20.0 / area_m2))))


def effective_number_of_conductors(lc: float, lp: float, lx: float, ly: float, area: float, dm: float) -> dict[str, float]:
    """n = na nb nc nd (na = 2 Lc/Lp; nb, nc, nd = 1 for a square grid)."""
    na = 2.0 * lc / lp
    nb = np.sqrt(lp / (4.0 * np.sqrt(area)))
    nc = (lx * ly / area) ** (0.7 * area / (lx * ly))
    nd = dm / np.sqrt(lx * lx + ly * ly)
    return {"n": na * nb * nc * nd, "na": na, "nb": nb, "nc": nc, "nd": nd}


def ki_factor(n: float) -> float:
    return 0.644 + 0.148 * n


def kii_factor(n: float, rods_along_perimeter: bool) -> float:
    return 1.0 if rods_along_perimeter else 1.0 / (2.0 * n) ** (2.0 / n)


def kh_factor(depth_m: float, h0_m: float = 1.0) -> float:
    return np.sqrt(1.0 + depth_m / h0_m)


def km_factor(spacing_m: float, depth_m: float, diameter_m: float, n: float, kii: float, kh: float) -> float:
    d, h, dc = spacing_m, depth_m, diameter_m
    return (1.0 / (2.0 * np.pi)) * (
        np.log(d * d / (16.0 * h * dc) + (d + 2.0 * h) ** 2 / (8.0 * d * dc) - h / (4.0 * dc))
        + (kii / kh) * np.log(8.0 / (np.pi * (2.0 * n - 1.0)))
    )


def ks_factor(spacing_m: float, depth_m: float, n: float) -> float:
    d, h = spacing_m, depth_m
    return (1.0 / np.pi) * (1.0 / (2.0 * h) + 1.0 / (d + h) + (1.0 / d) * (1.0 - 0.5 ** (n - 2.0)))


def lm_length(lc: float, lr_total: float, lr_single: float, lx: float, ly: float) -> float:
    if lr_total <= 0.0:
        return lc
    return lc + (1.55 + 1.22 * lr_single / np.sqrt(lx * lx + ly * ly)) * lr_total


def ls_length(lc: float, lr_total: float) -> float:
    return 0.75 * lc + 0.85 * lr_total


def mesh_voltage(rho: float, ig: float, km: float, ki: float, lm: float) -> float:
    return rho * ig * km * ki / lm


def step_voltage(rho: float, ig: float, ks: float, ki: float, ls: float) -> float:
    return rho * ig * ks * ki / ls


def schwarz_resistance(
    rho: float,
    lc: float,
    lr_total: float,
    n_rods: int,
    lr_single: float,
    area: float,
    conductor_diameter: float,
    depth: float,
    rod_diameter: float,
    k1: float,
    k2: float,
) -> tuple[float, float, float, float]:
    """Schwarz (1954) grid + rods: Rg = (R1 R2 - Rm^2) / (R1 + R2 - 2 Rm); k1, k2 are the standard's curve readings."""
    a_eff = np.sqrt(conductor_diameter / 2.0 * 2.0 * depth) if depth > 0.0 else conductor_diameter / 2.0
    sqrt_a = np.sqrt(area)
    r1 = rho / (np.pi * lc) * (np.log(2.0 * lc / a_eff) + k1 * lc / sqrt_a - k2)
    r2 = rho / (2.0 * np.pi * n_rods * lr_single) * (np.log(8.0 * lr_single / rod_diameter) - 1.0 + 2.0 * k1 * lr_single / sqrt_a * (np.sqrt(n_rods) - 1.0) ** 2)
    rm = rho / (np.pi * lc) * (np.log(2.0 * lc / lr_single) + k1 * lc / sqrt_a - k2 + 1.0)
    rg = (r1 * r2 - rm * rm) / (r1 + r2 - 2.0 * rm)
    return float(rg), float(r1), float(r2), float(rm)


def assess_grid(
    rho: float,
    lx: float,
    ly: float,
    spacing: float,
    depth: float,
    diameter: float,
    ig: float,
    t_s: float,
    rho_s: float | None = None,
    h_s: float | None = None,
    body_mass_kg: int = 70,
    spacing_y: float | None = None,
    rods: dict | None = None,
) -> dict:
    """Full IEEE 80 screening of a rectangular grid (optionally with rods: dict(n, length_m,
    diameter_m, along_perimeter, k1, k2)). Returns every intermediate value."""
    spacing_y = spacing if spacing_y is None else spacing_y
    n_cx = int(round(lx / spacing)) + 1  # conductors parallel to y, spread along x
    n_cy = int(round(ly / spacing_y)) + 1
    lc = n_cx * ly + n_cy * lx
    lp = 2.0 * (lx + ly)
    area = lx * ly
    dm = np.sqrt(lx * lx + ly * ly)
    nf = effective_number_of_conductors(lc, lp, lx, ly, area, dm)
    n = nf["n"]
    lr_total = 0.0
    lr_single = 0.0
    rods_perimeter = False
    if rods:
        lr_single = float(rods["length_m"])
        lr_total = int(rods["n"]) * lr_single
        rods_perimeter = bool(rods.get("along_perimeter", True))
    kii = kii_factor(n, rods_perimeter)
    kh = kh_factor(depth)
    km = km_factor(spacing, depth, diameter, n, kii, kh)
    ks = ks_factor(spacing, depth, n)
    ki = ki_factor(n)
    lm = lm_length(lc, lr_total, lr_single, lx, ly)
    ls = ls_length(lc, lr_total)
    em = mesh_voltage(rho, ig, km, ki, lm)
    es = step_voltage(rho, ig, ks, ki, ls)
    lt = lc + lr_total
    if rods and rods.get("k1") is not None and rods.get("k2") is not None:
        rg, r1, r2, rm = schwarz_resistance(rho, lc, lr_total, int(rods["n"]), lr_single, area, diameter, depth, float(rods["diameter_m"]), float(rods["k1"]), float(rods["k2"]))
        rg_method = "schwarz"
    else:
        rg = sverak_resistance(rho, area, lt, depth)
        r1 = r2 = rm = float("nan")
        rg_method = "sverak"
    gpr = ig * rg
    cs = limits.ieee80_cs(rho, rho_s, h_s)
    e_touch = limits.ieee80_touch_limit_v(t_s, body_mass_kg, rho, rho_s, h_s)
    e_step = limits.ieee80_step_limit_v(t_s, body_mass_kg, rho, rho_s, h_s)
    return {
        "n_conductors_x": n_cx,
        "n_conductors_y": n_cy,
        "lc_m": lc,
        "lp_m": lp,
        "lr_total_m": lr_total,
        "lt_m": lt,
        "area_m2": area,
        **{k: float(v) for k, v in nf.items()},
        "kii": float(kii),
        "kh": float(kh),
        "km": float(km),
        "ks": float(ks),
        "ki": float(ki),
        "lm_m": float(lm),
        "ls_m": float(ls),
        "rg_ohm": float(rg),
        "rg_method": rg_method,
        "r1_ohm": r1,
        "r2_ohm": r2,
        "rm_ohm": rm,
        "gpr_v": float(gpr),
        "cs": float(cs),
        "e_touch_tolerable_v": float(e_touch),
        "e_step_tolerable_v": float(e_step),
        "em_v": float(em),
        "es_v": float(es),
        "gpr_below_touch_limit": bool(gpr <= e_touch),
        "mesh_voltage_ok": bool(em <= e_touch),
        "step_voltage_ok": bool(es <= e_step),
    }
