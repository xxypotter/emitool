"""Literature-anchored full-wave grounding asserts awaiting transcription (non-strict xfail).

The published harmonic-impedance curves of Grcev and co-workers are the natural benchmark of the
Phase 9c solver. Their values must be read from the papers by hand (the figures are plots,
so a tolerance of a few percent is expected); each placeholder names the figure. Once filled, the
test moves to tests/benchmark.

Sources
-------
* L. Grcev and F. Dawalibi, "An electromagnetic model for transients in grounding systems",
  IEEE Trans. Power Delivery 5(4), pp. 1773-1781, 1990: harmonic impedance of vertical rods in
  100 ohm m soil (the figure with |Z| against frequency for rod lengths of 3 to 30 m, to confirm
  the number).
* L. Grcev, "Computer analysis of transient voltages in large grounding systems", IEEE Trans.
  Power Delivery 11(2), 1996: 60 m x 60 m grid with 10 m meshes, 1000 ohm m soil, corner and
  centre injection (the harmonic impedance figure, to confirm the number).
* L. Grcev and M. Heimbach, "Frequency dependent and transient characteristics of substation
  grounding systems", IEEE Trans. Power Delivery 12(1), 1997: square grids of 10 m to 120 m side
  with 10 m meshes in 100 ohm m and 1000 ohm m soils (the |Z(f)| figures, to confirm the numbers).
"""

from __future__ import annotations

import numpy as np
import pytest

from emitool.engine.fullwave import kernels as fwk
from emitool.engine.fullwave import solve as fws
from emitool.engine.geometry import Polyline
from emitool.engine.grounding import mom

COPPER = {"sigma_s_per_m": 5.8e7, "mu_r": 1.0}

# Grcev and Dawalibi 1990, rod harmonic impedance: one (frequency, |Z|/R_dc) point per rod length.
GRCEV_DAWALIBI_1990_ROD = {
    "figure": None,  # transcribe the figure number
    "rho_ohm_m": 100.0,
    "eps_r": None,  # the paper states the permittivity used; transcribe
    "rod_length_m": None,  # e.g. 3.0, 10.0 or 30.0
    "rod_radius_m": None,
    "f_hz": None,
    "z_over_r_dc": None,
}

# Grcev 1996, 60 m x 60 m grid, 10 m meshes, 1000 ohm m: |Z| at one frequency, corner injection.
GRCEV_1996_GRID = {
    "figure": None,
    "rho_ohm_m": 1000.0,
    "eps_r": None,
    "side_m": 60.0,
    "mesh_m": 10.0,
    "depth_m": None,
    "radius_m": None,
    "f_hz": None,
    "z_ohm": None,
}

# Grcev and Heimbach 1997, square grids with 10 m meshes: |Z| at one frequency for one grid size.
GRCEV_HEIMBACH_1997_GRID = {
    "figure": None,
    "rho_ohm_m": None,
    "eps_r": None,
    "side_m": None,
    "mesh_m": 10.0,
    "depth_m": None,
    "radius_m": None,
    "f_hz": None,
    "z_ohm": None,
}


def _rod(length: float, radius: float) -> mom.Electrode:
    return mom.Electrode("rod", Polyline(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -length]])), radius, **COPPER)


def _grid(side: float, mesh: float, depth: float, radius: float) -> list[mom.Electrode]:
    n = int(round(side / mesh)) + 1
    els = []
    for i, x in enumerate(np.linspace(0.0, side, n)):
        els.append(mom.Electrode(f"x{i}", Polyline(np.array([[x, 0.0, -depth], [x, side, -depth]])), radius, **COPPER))
        els.append(mom.Electrode(f"y{i}", Polyline(np.array([[0.0, x, -depth], [side, x, -depth]])), radius, **COPPER))
    return els


def test_grcev_dawalibi_1990_rod_point():
    d = GRCEV_DAWALIBI_1990_ROD
    if any(d[k] is None for k in ("figure", "eps_r", "rod_length_m", "rod_radius_m", "f_hz", "z_over_r_dc")):
        pytest.fail("transcribe one rod harmonic-impedance point of Grcev and Dawalibi 1990 (figure, eps_r, rod, frequency, |Z|/R_dc)")
    earth = fwk.Medium.earth(d["rho_ohm_m"], d["eps_r"])
    rod = _rod(d["rod_length_m"], d["rod_radius_m"])
    seg_m = min(0.5, fws.max_segment_m(earth, d["f_hz"], 10))
    lf = fws.solve_fullwave([rod], earth, 50.0, injection_point=np.zeros(3), max_segment_m=seg_m)
    hf = fws.solve_fullwave([rod], earth, d["f_hz"], injection_point=np.zeros(3), max_segment_m=seg_m)
    assert abs(hf.impedance_ohm) / abs(lf.impedance_ohm) == pytest.approx(d["z_over_r_dc"], rel=0.1)


def test_grcev_1996_large_grid_point():
    d = GRCEV_1996_GRID
    if any(d[k] is None for k in ("figure", "eps_r", "depth_m", "radius_m", "f_hz", "z_ohm")):
        pytest.fail("transcribe the 60 m grid harmonic-impedance point of Grcev 1996 (figure, eps_r, depth, radius, frequency, |Z|)")
    earth = fwk.Medium.earth(d["rho_ohm_m"], d["eps_r"])
    els = _grid(d["side_m"], d["mesh_m"], d["depth_m"], d["radius_m"])
    seg_m = min(2.0, fws.max_segment_m(earth, d["f_hz"], 10))
    sol = fws.solve_fullwave(els, earth, d["f_hz"], injection_point=np.array([0.0, 0.0, -d["depth_m"]]), max_segment_m=seg_m)
    assert abs(sol.impedance_ohm) == pytest.approx(d["z_ohm"], rel=0.1)


def test_grcev_heimbach_1997_grid_point():
    d = GRCEV_HEIMBACH_1997_GRID
    if any(v is None for v in d.values()):
        pytest.fail("transcribe one grid harmonic-impedance point of Grcev and Heimbach 1997")
    earth = fwk.Medium.earth(d["rho_ohm_m"], d["eps_r"])
    els = _grid(d["side_m"], d["mesh_m"], d["depth_m"], d["radius_m"])
    seg_m = min(2.0, fws.max_segment_m(earth, d["f_hz"], 10))
    sol = fws.solve_fullwave(els, earth, d["f_hz"], injection_point=np.array([0.0, 0.0, -d["depth_m"]]), max_segment_m=seg_m)
    assert abs(sol.impedance_ohm) == pytest.approx(d["z_ohm"], rel=0.1)
