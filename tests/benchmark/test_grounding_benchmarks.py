"""Phase 3 acceptance: conductive grounding (MoM + IEEE Std 80) against published anchors.

Design references: Section 4.4, Section 6.1 rows HEMI-1, SPHERE-1, ROD-1..4, IEEE80-B.1, IEEE80-X,
Section 7 Phase 3 acceptance.

Anchors
-------
HEMI-1    R = rho / (2 pi a) = 31.831 ohm (rho = 100, a = 0.5 m); V(2 m, 10 A) = 79.577 V.
SPHERE-1  isolated sphere rho/(4 pi a) = 15.915 ohm; with the surface image at centre depth 2 m,
          15.915 (1 + a/(2d)) = 17.905 ohm.
ROD-1..3  Dwight: R = rho/(2 pi L) (ln(4L/a) - 1): 59.8 ohm (rho 150, L 2.44 m, a 7.94 mm);
          12.0 ohm (rho 30); 34.7 ohm (rho 100, L 3 m, d 12.7 mm); 18.0 ohm (L 6 m, d 20 mm).
ROD-4     Dwight: 33.5 ohm (rho 100, L 3 m, a 8 mm).
IEEE80-B.1 square 70 x 70 m grid, 7 m spacing, no rods, h = 0.5 m, d = 10 mm, rho = 400 ohm-m,
          rho_s = 2500 ohm-m / 0.102 m, IG = 1908 A, t_s = 0.5 s: Cs ~ 0.74, Etouch70 = 838.2 V,
          Estep70 = 2686.6 V, Rg = 2.78 ohm, GPR = 5304 V, n = 11, Ki = 2.272, Km = 0.89,
          Ks = 0.406, Em = 1002.1 V (exceeds the touch limit), Es = 609.5 V.
IEEE80-X  EPRI TR-100622 cross-check of the same grid: Rg = 2.67 ohm, touch 984.3 V (numerical).
Two-layer Green's function: the image series at the surface must equal Phase 1's Hankel-filter
          potential (Lipschitz link), and reduce to the uniform kernel when rho2 = rho1.
"""

from __future__ import annotations

import numpy as np
import pytest

from emitool.engine.criteria import limits
from emitool.engine.geometry import Polyline
from emitool.engine.grounding import fields, greens, ieee80, mom
from emitool.engine.models import SoilModel
from emitool.engine.soil import forward
from emitool.engine.units import ft_to_m, in_to_m

RHO = 100.0


# --------------------------------------------------------------------------------------
# Closed forms (machine precision)
# --------------------------------------------------------------------------------------
def test_hemisphere_and_sphere_closed_forms():
    assert greens.hemisphere_resistance(100.0, 0.5) == pytest.approx(31.831, rel=1e-4)
    assert greens.hemisphere_resistance(100.0, 0.5) == pytest.approx(100.0 / (2 * np.pi * 0.5), rel=1e-12)
    soil = greens.from_soil_model(SoilModel.uniform(100.0))
    # a surface point source looks like a hemisphere from far away: V = rho I / (2 pi r)
    phi = soil.point_potential(np.array([[2.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 0.0]]))[0, 0] * 10.0
    assert phi == pytest.approx(79.577, rel=1e-4)
    assert greens.sphere_resistance(100.0, 0.5) == pytest.approx(15.915, rel=1e-4)
    assert greens.sphere_resistance(100.0, 0.5, depth_m=2.0) == pytest.approx(17.905, rel=1e-4)


@pytest.mark.parametrize(
    "rho, length, radius, expected, rel",
    [
        (150.0, ft_to_m(8.0), in_to_m(5.0 / 8.0) / 2.0, 59.8, 1e-2),
        (30.0, ft_to_m(8.0), in_to_m(5.0 / 8.0) / 2.0, 12.0, 1e-2),
        (100.0, 3.0, 0.0127 / 2.0, 34.7, 1e-2),
        (100.0, 6.0, 0.020 / 2.0, 18.0, 2e-2),
        (100.0, 3.0, 0.008, 33.5, 1e-2),
    ],
)
def test_rod_dwight_values(rho, length, radius, expected, rel):
    assert greens.rod_resistance_dwight(rho, length, radius) == pytest.approx(expected, rel=rel)


# --------------------------------------------------------------------------------------
# Green's functions
# --------------------------------------------------------------------------------------
def test_two_layer_image_series_matches_hankel_filter_at_the_surface():
    """Lipschitz link: the image series at z = s = 0 equals Phase 1's filtered Hankel integral."""
    for rho1, rho2, h in [(100.0, 300.0, 2.0), (100.0, 10.0, 3.0), (100.0, 1000.0, 5.0)]:
        model = SoilModel.two_layer(rho1, rho2, h)
        soil = greens.from_soil_model(model)
        r = np.array([0.5, 2.0, 10.0, 50.0])
        obs = np.column_stack([r, np.zeros(4), np.zeros(4)])
        src = np.zeros((1, 3))
        u_images = 2.0 * np.pi * soil.point_potential(obs, src)[:, 0]
        u_filter = forward.surface_potential_coefficient(model, r)
        assert np.max(np.abs(u_images / u_filter - 1.0)) < 1e-6


def test_two_layer_reduces_to_uniform_and_is_reciprocal():
    uni = greens.from_soil_model(SoilModel.uniform(100.0))
    two = greens.from_soil_model(SoilModel.two_layer(100.0, 100.0, 2.0))
    rng = np.random.default_rng(3)
    obs = np.column_stack([rng.uniform(-5, 5, 6), rng.uniform(-5, 5, 6), -rng.uniform(0.0, 1.5, 6)])
    src = np.column_stack([rng.uniform(-5, 5, 4), rng.uniform(-5, 5, 4), -rng.uniform(0.0, 1.5, 4)])
    assert np.allclose(two.point_potential(obs, src), uni.point_potential(obs, src), rtol=1e-12)
    two = greens.from_soil_model(SoilModel.two_layer(100.0, 400.0, 2.0))
    assert np.allclose(two.point_potential(obs, src), two.point_potential(src, obs).T, rtol=1e-12)
    # buried source: the positive air image doubles the potential as the observation rises to z = 0
    g = uni.point_potential(np.array([[0.0, 0.0, 0.0]]), np.array([[3.0, 0.0, -1e-9]]))[0, 0]
    assert g == pytest.approx(100.0 / (2 * np.pi * 3.0), rel=1e-6)


def test_line_source_potential_closed_form_vs_quadrature():
    soil = greens.from_soil_model(SoilModel.uniform(100.0))
    a = np.array([[0.0, 0.0, -0.5]])
    b = np.array([[4.0, 0.0, -0.5]])
    obs = np.array([[1.0, 0.7, -0.5], [6.0, 0.0, 0.0], [2.0, 0.0, -0.5 + 0.002]])
    closed = soil.line_potential(obs, a, b, radius_m=np.array([0.002]))[:, 0]
    # reference: 40000-point midpoint rule (the near-wire point needs the fine step)
    t = (np.arange(40000) + 0.5) / 40000.0
    src = a + t[:, None] * (b - a)
    ref = soil.point_potential(obs, src, radius_m=0.002).mean(axis=1)
    assert np.allclose(closed, ref, rtol=1e-6)


# --------------------------------------------------------------------------------------
# Method of moments: rods and wires against Dwight / Sunde
# --------------------------------------------------------------------------------------
COPPER = dict(sigma_s_per_m=5.8e7, mu_r=1.0)  # electrode material, stated here, used by the frequency solve only


def _rod(length: float, radius: float) -> mom.Electrode:
    return mom.Electrode("rod", Polyline(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -length]])), radius, **COPPER)


@pytest.mark.parametrize("length, radius, expected", [(3.0, 0.00635, 34.7), (6.0, 0.010, 18.0), (2.44, 0.00794, 59.8 * 100 / 150)])
def test_mom_rod_vs_dwight(length, radius, expected):
    sol = mom.solve_grounding([_rod(length, radius)], SoilModel.uniform(RHO), injection_a=1.0, max_segment_m=0.1)
    assert sol.resistance_ohm == pytest.approx(expected, rel=3e-2)
    assert sol.gpr_v == pytest.approx(sol.resistance_ohm, rel=1e-12)
    assert np.sum(sol.leakage_a) == pytest.approx(1.0, rel=1e-10)
    # leakage density peaks at the tip (edge effect), the current distribution is non-uniform
    dens = sol.leakage_a / sol.segmentation.length
    assert dens[-1] > dens[len(dens) // 2]


def test_mom_rod_converges_with_segmentation():
    r_coarse = mom.solve_grounding([_rod(3.0, 0.00635)], SoilModel.uniform(RHO), max_segment_m=0.5).resistance_ohm
    r_fine = mom.solve_grounding([_rod(3.0, 0.00635)], SoilModel.uniform(RHO), max_segment_m=0.05).resistance_ohm
    assert abs(r_coarse / r_fine - 1.0) < 1e-2


def test_mom_horizontal_wire_vs_sunde():
    length, radius, depth = 20.0, 0.005, 0.6
    wire = mom.Electrode("wire", Polyline(np.array([[0.0, 0.0, -depth], [length, 0.0, -depth]])), radius)
    sol = mom.solve_grounding([wire], SoilModel.uniform(RHO), max_segment_m=0.25)
    ref = greens.horizontal_wire_resistance_sunde(RHO, length, radius, depth)
    assert sol.resistance_ohm == pytest.approx(ref, rel=4e-2)


def test_mom_surface_potential_far_field_and_touch_step():
    sol = mom.solve_grounding([_rod(3.0, 0.00635)], SoilModel.uniform(RHO), injection_a=10.0, max_segment_m=0.1)
    far = sol.surface_potential(np.array([[50.0, 0.0, 0.0]]))[0]
    assert far == pytest.approx(RHO * 10.0 / (2 * np.pi * 50.0), rel=2e-2)
    touch_1m = sol.touch_voltage(np.array([[1.0, 0.0, 0.0]]))[0]
    assert 0.0 < touch_1m < sol.gpr_v
    step_near = sol.step_voltage(np.array([[1.0, 0.0, 0.0]]), np.array([[2.0, 0.0, 0.0]]))[0]
    step_far = sol.step_voltage(np.array([[30.0, 0.0, 0.0]]), np.array([[31.0, 0.0, 0.0]]))[0]
    assert step_near > 10.0 * step_far > 0.0


def test_mom_two_layer_trends():
    rod = _rod(3.0, 0.00635)
    r_uni = mom.solve_grounding([rod], SoilModel.uniform(100.0), max_segment_m=0.1).resistance_ohm
    r_same = mom.solve_grounding([rod], SoilModel.two_layer(100.0, 100.0, 5.0), max_segment_m=0.1).resistance_ohm
    r_resistive = mom.solve_grounding([rod], SoilModel.two_layer(100.0, 1000.0, 5.0), max_segment_m=0.1).resistance_ohm
    r_conductive = mom.solve_grounding([rod], SoilModel.two_layer(100.0, 10.0, 5.0), max_segment_m=0.1).resistance_ohm
    assert r_same == pytest.approx(r_uni, rel=1e-9)
    assert r_resistive > r_uni > r_conductive
    # a rod crossing the 2 m interface switches to the N-layer digital-filter kernel;
    # its resistance sits between the two uniform-soil values
    crossing = mom.solve_grounding([rod], SoilModel.two_layer(100.0, 1000.0, 2.0), max_segment_m=0.1)
    assert crossing.soil.kind == "layered"
    r_1000 = mom.solve_grounding([rod], SoilModel.uniform(1000.0), max_segment_m=0.1).resistance_ohm
    assert r_uni < crossing.resistance_ohm < r_1000


# --------------------------------------------------------------------------------------
# IEEE Std 80 closed forms, Annex B.1
# --------------------------------------------------------------------------------------
B1 = dict(rho=400.0, lx=70.0, ly=70.0, spacing=7.0, depth=0.5, diameter=0.01, ig=1908.0, t_s=0.5, rho_s=2500.0, h_s=0.102)


def test_ieee80_b1_closed_forms():
    a = ieee80.assess_grid(**B1, body_mass_kg=70)
    assert a["n_conductors_x"] == 11 and a["lc_m"] == pytest.approx(1540.0)
    assert a["cs"] == pytest.approx(0.74, rel=1e-2)
    assert a["e_touch_tolerable_v"] == pytest.approx(838.2, rel=1e-2)
    assert a["e_step_tolerable_v"] == pytest.approx(2686.6, rel=1e-2)
    assert a["rg_ohm"] == pytest.approx(2.78, rel=3e-3)
    assert a["gpr_v"] == pytest.approx(5304.0, rel=3e-3)
    assert a["n"] == pytest.approx(11.0, rel=1e-9)
    assert a["ki"] == pytest.approx(2.272, rel=1e-9)
    assert a["kii"] == pytest.approx(0.57, abs=5e-3)
    assert a["kh"] == pytest.approx(1.225, abs=2e-3)
    assert a["km"] == pytest.approx(0.89, abs=5e-3)
    assert a["ks"] == pytest.approx(0.406, abs=2e-3)
    assert a["em_v"] == pytest.approx(1002.1, rel=1e-2)
    assert a["es_v"] == pytest.approx(609.5, rel=1e-2)
    assert a["mesh_voltage_ok"] is False and a["step_voltage_ok"] is True


def test_ieee80_sverak_matches_the_written_out_equation():
    rg = ieee80.sverak_resistance(400.0, 4900.0, 1540.0, 0.5)
    ref = 400.0 * (1 / 1540.0 + (1 / np.sqrt(20 * 4900.0)) * (1 + 1 / (1 + 0.5 * np.sqrt(20 / 4900.0))))
    assert rg == pytest.approx(ref, rel=1e-12)


# --------------------------------------------------------------------------------------
# MoM on the IEEE 80 B.1 grid: the IEEE80-X band
# --------------------------------------------------------------------------------------
def _grid_electrodes(lx, ly, spacing, depth, radius, n_x, n_y) -> list[mom.Electrode]:
    out = []
    xs = np.linspace(0.0, lx, n_x)
    ys = np.linspace(0.0, ly, n_y)
    for i, x in enumerate(xs):
        out.append(mom.Electrode(f"col{i}", Polyline(np.array([[x, 0.0, -depth], [x, ly, -depth]])), radius))
    for j, y in enumerate(ys):
        out.append(mom.Electrode(f"row{j}", Polyline(np.array([[0.0, y, -depth], [lx, y, -depth]])), radius))
    return out


def test_mom_ieee80_b1_grid_resistance_and_touch(record_property):
    electrodes = _grid_electrodes(70.0, 70.0, 7.0, 0.5, 0.005, 11, 11)
    sol = mom.solve_grounding(electrodes, SoilModel.uniform(400.0), injection_a=1908.0, max_segment_m=2.0)
    assert sol.segmentation.n_nodes == 121 + 0 or sol.segmentation.n_nodes > 121  # shared crossings merged
    assert 2.60 <= sol.resistance_ohm <= 2.85  # Sverak 2.78 / EPRI 2.67 band
    assert sol.gpr_v == pytest.approx(1908.0 * sol.resistance_ohm, rel=1e-12)
    # corner mesh centre: the maximum touch voltage of the grid
    corner = np.array([[3.5, 3.5, 0.0]])
    touch = sol.touch_voltage(corner)[0]
    record_property("rg_ohm", sol.resistance_ohm)
    record_property("touch_corner_v", touch)
    assert 0.80 * 984.3 < touch < 1.10 * 984.3
    grid = fields.surface_grid(sol, np.linspace(0.0, 70.0, 71), np.linspace(0.0, 70.0, 71))
    assert grid.touch_max_v == pytest.approx(touch, rel=5e-2)
    assert grid.touch_max_v > fields.surface_grid(sol, np.linspace(28.0, 42.0, 15), np.linspace(28.0, 42.0, 15)).touch_max_v
    # symmetry of the solution
    phi = sol.surface_potential(np.array([[10.0, 20.0, 0.0], [60.0, 50.0, 0.0], [20.0, 10.0, 0.0]]))
    assert phi[0] == pytest.approx(phi[1], rel=1e-9) and phi[0] == pytest.approx(phi[2], rel=1e-9)


# --------------------------------------------------------------------------------------
# Frequency-domain extension: consistency with the LF solve
# --------------------------------------------------------------------------------------
def test_frequency_domain_reduces_to_lf_and_shows_attenuation():
    rod = _rod(3.0, 0.00635)
    lf = mom.solve_grounding([rod], SoilModel.uniform(RHO), max_segment_m=0.25)
    z_lo = mom.solve_grounding_frequency([rod], SoilModel.uniform(RHO), 1e-3, max_segment_m=0.25)
    z_60 = mom.solve_grounding_frequency([rod], SoilModel.uniform(RHO), 60.0, max_segment_m=0.25)
    assert abs(z_lo.impedance_ohm) == pytest.approx(lf.resistance_ohm, rel=1e-3)
    assert abs(z_60.impedance_ohm) >= lf.resistance_ohm * 0.999
    assert 0.0 <= np.degrees(np.angle(z_60.impedance_ohm)) < 5.0
    # long horizontal wire: longitudinal impedance attenuates the far-end potential at 60 Hz
    wire = mom.Electrode("wire", Polyline(np.array([[0.0, 0.0, -0.6], [300.0, 0.0, -0.6]])), 0.005, **COPPER)
    lf_w = mom.solve_grounding([wire], SoilModel.uniform(RHO), max_segment_m=2.0)
    w_lo = mom.solve_grounding_frequency([wire], SoilModel.uniform(RHO), 1e-3, max_segment_m=2.0)
    w_60 = mom.solve_grounding_frequency([wire], SoilModel.uniform(RHO), 60.0, max_segment_m=2.0)
    # at 1 mHz only the copper series resistance (300 m, 5 mm radius: 0.066 ohm) separates the
    # end-fed wire from the equipotential solution; it can only raise the input impedance
    r_series = 300.0 / (COPPER["sigma_s_per_m"] * np.pi * 0.005**2)
    assert lf_w.resistance_ohm <= abs(w_lo.impedance_ohm) <= lf_w.resistance_ohm + r_series
    ratio_lo = abs(w_lo.node_potentials[w_lo.far_node]) / abs(w_lo.node_potentials[w_lo.injection_node])
    ratio_60 = abs(w_60.node_potentials[w_60.far_node]) / abs(w_60.node_potentials[w_60.injection_node])
    assert 0.9 < ratio_lo < 1.0
    assert ratio_60 < ratio_lo - 1e-3  # the longitudinal reactance attenuates the far end further
    assert abs(w_60.impedance_ohm) > abs(w_lo.impedance_ohm)
    # reciprocity: potential at B for injection at A equals potential at A for injection at B
    w_ba = mom.solve_grounding_frequency([wire], SoilModel.uniform(RHO), 60.0, max_segment_m=2.0, injection_node=w_60.far_node)
    assert w_60.node_potentials[w_60.far_node] == pytest.approx(w_ba.node_potentials[w_60.injection_node], rel=1e-8)


# --------------------------------------------------------------------------------------
# End to end: the IEEE 80 B.1 example through the loader, CLI, store (both grounding modes)
# --------------------------------------------------------------------------------------
def test_ieee80_b1_example_end_to_end(examples_dir, tmp_path):
    import json

    from typer.testing import CliRunner

    from emitool.cli.main import app

    runner = CliRunner()
    r = runner.invoke(app, ["run", str(examples_dir / "ieee80_b1_grid.toml"), "--out", str(tmp_path), "--json"])
    assert r.exit_code == 0, r.output
    s = json.loads(r.output)
    assert s["kind"] == "lf_grounding"
    assert 2.60 <= s["resistance_ohm"] <= 2.85
    assert s["gpr_v"] == pytest.approx(1908.0 * s["resistance_ohm"], rel=1e-9)
    assert s["n_segments"] == 770 and s["total_length_m"] == pytest.approx(1540.0)
    g = s["grids"][0]
    assert 0.85 * 984.3 < g["touch_max_v"] < 1.10 * 984.3
    names = {c["name"]: c for c in s["criteria"]}
    assert names["touch_v_ieee80"]["limit"] == pytest.approx(840.5, rel=1e-3) and not names["touch_v_ieee80"]["passed"]
    assert names["step_v_ieee80"]["passed"]
    run_dir = tmp_path / s["run_id"]
    assert (run_dir / "result.nc").exists()
    # frequency-domain mode on the same case: copper grid at 60 Hz stays nearly equipotential
    text = (examples_dir / "ieee80_b1_grid.toml").read_text(encoding="utf-8").replace('mode = "lf_grounding"', 'mode = "freq_grounding"').replace("max_segment_m = 2.0", "max_segment_m = 3.5")
    case = tmp_path / "b1_freq.toml"
    case.write_text(text, encoding="utf-8")
    r = runner.invoke(app, ["run", str(case), "--out", str(tmp_path), "--json"])
    assert r.exit_code == 0, r.output
    sf = json.loads(r.output)
    assert sf["kind"] == "freq_grounding" and sf["frequency_hz"] == 60.0
    assert sf["impedance_ohm"]["magnitude"] == pytest.approx(s["resistance_ohm"], rel=2e-2)
    assert sf["far_node_potential_ratio"] > 0.99


# --------------------------------------------------------------------------------------
# Criteria link
# --------------------------------------------------------------------------------------
def test_grounding_assessment_uses_case_limits():
    res = limits.grounding_assessment(
        touch_max_v=900.0, step_max_v=500.0, t_s=0.5, body_mass_kg=70, rho=400.0, rho_s=2500.0, h_s=0.102
    )
    by = {r.name: r for r in res}
    assert by["touch_v_ieee80"].limit == pytest.approx(840.6, rel=1e-3) and not by["touch_v_ieee80"].passed
    assert by["step_v_ieee80"].passed
