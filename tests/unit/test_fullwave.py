"""Phase 9c acceptance (item F): full-wave frequency-domain solve of wire networks in a lossy earth.

Closed forms and consistency identities, written independently of the solver:

* medium constants: k^2 = omega^2 mu0 eps - j omega mu0 sigma with Im k <= 0, the good-conductor
  limit k = (1 - j) / delta, the free-space limit k = omega / c;
* modified image theory (Takashima, Nakae and Ishibashi 1980/1981): Gamma = (eps_e* - eps_0) /
  (eps_e* + eps_0) tends to +1 at low frequency (the insulating-air image of the static kernel) and
  to (eps_r - 1) / (eps_r + 1) at high frequency; the vector-potential image of a horizontal current
  element carries +Gamma, a vertical one -Gamma, which is the mirror image of the element's end
  charges; the implementation of the rule is checked by two equivalences that use no image code:
  a rod driven from grade in the half-space equals a 2L rod in the infinite medium fed at its
  centre with 2I, and a buried wire at depth h equals the superposition of two wires at +h and -h
  in the infinite medium (exact where Gamma = 1, within (1 - Gamma) times the image share otherwise);
* limitation of the vector-potential image: against the quasi-static
  freq_grounding solve the reactance of a horizontal wire small against the skin depth is high by
  about 1 + (ln(l / h) - 1) / (ln(2 l / a) - 1), the resistance agrees, a rod's reactance within
  1.5 %; the expected ratio is stated in the test;
* the static reference (impedance minus the uniform first-order gauge term) is reported only while
  |k| D <= 0.3, D the bounding-box diagonal of the nodes and their images; the uniform term fits
  the actual P - P_static within 7.3 % at the bound on the rod and no longer at |k| D = 0.56;
* a horizontal segment at grade is its own mirror image: its image self term is the exact closed
  form (the half-space P equals twice the infinite-medium P at Gamma = 1);
* the thin-wire rule refuses segments shorter than 8 radii (NEC-2 guideline);
* static subtraction: at k -> 0 the full-wave potential coefficients and partial impedances reduce
  to the closed forms the grounding engine already uses (`mom.potential_matrix` on a rod to
  roundoff, the direct Neumann integrals of `mom.partial_inductance_matrix` with its earth image
  pushed to infinity);
* low-frequency limit against the quasi-static engine: at 60 Hz the pole example electrode in a
  uniform 100 ohm m soil and a 10 m rod agree with `solve_grounding_frequency` within 1e-4 on |Z|
  and 0.1 degree once the uniform first-order Lorenz-gauge term -j k (1 + Gamma) / (4 pi sigma_c),
  computed independently here, is taken off the full-wave potential (it is the only first-order
  difference between the Lorenz-gauge scalar potential of the full-wave model and the static
  potential of the quasi-static one, and it is reported with every solution); at 1 Hz the
  resistance agrees within 1e-6; Gamma -> +1 is asserted;
* reciprocity: Z and P symmetric to 1e-10 of their largest entry on the grid example at three
  frequencies, and the solution reciprocal (potential at B for injection at A equals the
  potential at A for injection at B);
* the segment-length rule refuses an under-resolved case with a message naming the limit;
* schema, loader and CLI end to end on a short sweep (dataset with a frequency dimension, summary
  with the sweep table and the low-frequency value, HTML report).
"""

from __future__ import annotations

import json
import tomllib

import numpy as np
import pytest

from emitool.engine.fullwave import fields as fw_fields
from emitool.engine.fullwave import kernels as fwk
from emitool.engine.fullwave import solve as fws
from emitool.engine.geometry import Polyline
from emitool.engine.grounding import greens, mom
from emitool.engine.models import SoilModel
from emitool.engine.units import EPS0, MU0

C0 = 299_792_458.0
COPPER = {"sigma_s_per_m": 5.8e7, "mu_r": 1.0}
RHO = 100.0
EPS_R = 10.0


# --------------------------------------------------------------------------------------
# Independent closed forms used by the tests (never imported from the module under test)
# --------------------------------------------------------------------------------------
def _k(f: float, rho: float | None, eps_r: float) -> complex:
    omega = 2.0 * np.pi * f
    sigma = 0.0 if rho is None else 1.0 / rho
    k2 = omega**2 * MU0 * eps_r * EPS0 - 1j * omega * MU0 * sigma
    k = complex(np.sqrt(k2))
    return k if k.imag <= 0.0 else -k


def _gamma(f: float, rho: float, eps_r: float) -> complex:
    omega = 2.0 * np.pi * f
    eps_c = eps_r * EPS0 - 1j / (rho * omega)
    return (eps_c - EPS0) / (eps_c + EPS0)


def _gauge_offset(f: float, rho: float, eps_r: float) -> complex:
    """Uniform first-order term of the Lorenz-gauge potential coefficient, direct plus image:
    e^{-jkR}/R = 1/R - jk + O(k^2 R)  ->  -j k (1 + Gamma) / (4 pi (sigma + j omega eps))."""
    omega = 2.0 * np.pi * f
    sigma_c = 1.0 / rho + 1j * omega * eps_r * EPS0
    return -1j * _k(f, rho, eps_r) * (1.0 + _gamma(f, rho, eps_r)) / (4.0 * np.pi * sigma_c)


def _rod(length: float = 10.0, radius: float = 0.0079) -> mom.Electrode:
    return mom.Electrode("rod", Polyline(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -length]])), radius, **COPPER)


def _wire(length: float = 20.0, depth: float = 0.5, radius: float = 0.005) -> mom.Electrode:
    return mom.Electrode("wire", Polyline(np.array([[0.0, 0.0, -depth], [length, 0.0, -depth]])), radius, **COPPER)


def _pole_electrodes(examples_dir) -> tuple[list[mom.Electrode], np.ndarray]:
    """The pole example's ring and rods (geometry only; the soil is replaced by the uniform earth)."""
    data = tomllib.loads((examples_dir / "pole_ground_multilayer.toml").read_text(encoding="utf-8"))
    els = [mom.Electrode(c["name"], Polyline(np.asarray(c["geometry"]["points_m"], float)), c["radius_m"], c["material"]["sigma_c"], c["material"]["mu_r"]) for c in data["conductors"]]
    inj = data["energization"]["injections"][0]
    top = next(e for e in els if e.name == inj["conductor"]).geometry.points_m[0]
    return els, top


def _grid_electrodes(side: float = 20.0, mesh: float = 5.0, depth: float = 0.5, radius: float = 0.005) -> list[mom.Electrode]:
    n = int(round(side / mesh)) + 1
    els = []
    for i, x in enumerate(np.linspace(0.0, side, n)):
        els.append(mom.Electrode(f"x{i}", Polyline(np.array([[x, 0.0, -depth], [x, side, -depth]])), radius, **COPPER))
        els.append(mom.Electrode(f"y{i}", Polyline(np.array([[0.0, x, -depth], [side, x, -depth]])), radius, **COPPER))
    return els


# --------------------------------------------------------------------------------------
# F1: medium constants and the modified image theory coefficient
# --------------------------------------------------------------------------------------
def test_wavenumber_definition_and_limits():
    earth = fwk.Medium.earth(RHO, EPS_R)
    for f in (1.0, 60.0, 1e4, 1e6, 1e7):
        k = earth.wavenumber(f)
        assert k == pytest.approx(_k(f, RHO, EPS_R), rel=1e-12)
        assert k.imag < 0.0  # e^{-jkR} decays with distance
        omega = 2.0 * np.pi * f
        assert k * k == pytest.approx(omega**2 * MU0 * EPS_R * EPS0 - 1j * omega * MU0 / RHO, rel=1e-12)
    # good conductor: k = (1 - j) / delta with delta = sqrt(2 rho / (omega mu0)), within omega eps / sigma
    f = 60.0
    delta = np.sqrt(2.0 * RHO / (2.0 * np.pi * f * MU0))
    assert earth.wavenumber(f) == pytest.approx((1.0 - 1j) / delta, rel=1e-5)
    assert earth.skin_depth_m(f) == pytest.approx(delta, rel=1e-5)
    # free space: k = omega / c, no attenuation, wavelength c / f
    free = fwk.Medium.free_space()
    assert free.wavenumber(1e6) == pytest.approx(2.0 * np.pi * 1e6 / C0, rel=1e-9)
    assert free.wavelength_m(1e6) == pytest.approx(C0 / 1e6, rel=1e-9)
    assert free.interface is False and earth.interface is True
    # the complex wavelength of the earth at 10 MHz: 2 pi / |k|, a few metres
    assert 5.0 < earth.wavelength_m(1e7) < 10.0


def test_mit_coefficient_limits_and_vector_image_sign_rule():
    earth = fwk.Medium.earth(RHO, EPS_R)
    for f in (1.0, 60.0, 1e3):
        g = earth.mit_coefficient(f)
        assert g == pytest.approx(_gamma(f, RHO, EPS_R), rel=1e-12)
    # low frequency: the insulating-air image of the static kernel
    assert abs(earth.mit_coefficient(60.0) - 1.0) < 1e-5
    assert abs(earth.mit_coefficient(1.0) - 1.0) < 1e-7
    # high frequency: (eps_r - 1) / (eps_r + 1); a low-loss earth so that omega eps >> sigma
    dry = fwk.Medium.earth(1e5, EPS_R)
    assert dry.mit_coefficient(1e9) == pytest.approx((EPS_R - 1.0) / (EPS_R + 1.0), rel=2e-3)
    assert fwk.Medium.free_space().mit_coefficient(1e6) == 0.0
    # the vector-potential image: +Gamma for horizontal elements, -Gamma for vertical ones, and in
    # between the mirror of the direction (t . mirror(t) = tx^2 + ty^2 - tz^2)
    assert fwk.vector_image_sign(np.array([[1.0, 0.0, 0.0]]))[0] == pytest.approx(1.0)
    assert fwk.vector_image_sign(np.array([[0.0, 0.0, 1.0]]))[0] == pytest.approx(-1.0)
    t = np.array([[0.6, 0.0, 0.8]])
    assert fwk.vector_image_sign(t)[0] == pytest.approx(0.36 - 0.64)
    assert fwk.vector_image_sign(t)[0] == pytest.approx(float(t[0] @ fwk.mirror(t)[0]))


def _infinite(earth: fwk.Medium) -> fwk.Medium:
    """The same earth without the interface: no image code runs."""
    return fwk.Medium(earth.sigma_s_per_m, earth.eps_r, False)


@pytest.mark.parametrize("f_hz, tol", [(60.0, 1e-6), (1e6, 1e-3)])
def test_image_rule_rod_at_grade_equals_a_centre_fed_double_rod_in_the_infinite_medium(f_hz, tol):
    """With Gamma = 1 the image of a vertical rod driven from grade is the rod's mirror carrying the
    same current upward: the half-space solution equals a rod of length 2L in the infinite medium
    (no interface, no image code) fed at its centre with 2I, V_top(I) = V_centre(2I). Exact at 60 Hz
    (Gamma = 1 - 7e-7 j); at 1 MHz Gamma = 0.9993 - 0.011 j and the residual is (1 - Gamma) times
    the image share of the rod's impedance, below 1e-3."""
    earth = fwk.Medium.earth(RHO, EPS_R)
    length, radius = 10.0, 0.0079
    half = fws.solve_fullwave([_rod(length, radius)], earth, f_hz, injection_point=np.array([0.0, 0.0, 0.0]), max_segment_m=0.5)
    double = mom.Electrode("rod2", Polyline(np.array([[0.0, 0.0, length], [0.0, 0.0, -length]])), radius, **COPPER)
    full = fws.solve_fullwave([double], _infinite(earth), f_hz, injection_a=2.0, injection_point=np.array([0.0, 0.0, 0.0]), max_segment_m=0.5)
    assert full.segmentation.n == 2 * half.segmentation.n
    assert np.allclose(full.segmentation.nodes[full.injection_node], 0.0)
    v_centre = full.node_potentials[full.injection_node]
    assert abs(v_centre / half.impedance_ohm - 1.0) < tol
    # the lower half of the double rod carries the half-space rod's leakage and series currents
    lower = full.segmentation.mid[:, 2] < 0.0
    order = np.argsort(-full.segmentation.mid[lower, 2])
    order_half = np.argsort(-half.segmentation.mid[:, 2])
    # (the currents carry the (1 - Gamma) residual a few times more strongly than the feed potential)
    assert np.allclose(full.leakage_a[lower][order], half.leakage_a[order_half], rtol=5.0 * tol, atol=5.0 * tol * np.max(np.abs(half.leakage_a)))
    assert np.allclose(np.abs(full.series_currents_a[lower][order]), np.abs(half.series_currents_a[order_half]), rtol=5.0 * tol, atol=5.0 * tol)
    # the image term is not negligible in this check: without the interface the rod reads 9 %
    # lower at 60 Hz (the image of a rod is adjacent and collinear, a modest share; at 1 MHz the
    # feed impedance is set by the near field and moves 0.6 %), and its leakage distribution
    # differs by more than ten times the tolerance at both frequencies
    alone = fws.solve_fullwave([_rod(length, radius)], _infinite(earth), f_hz, injection_point=np.array([0.0, 0.0, 0.0]), max_segment_m=0.5)
    if f_hz == 60.0:
        assert abs(alone.impedance_ohm / half.impedance_ohm - 1.0) > 0.05
    assert np.max(np.abs(alone.leakage_a - half.leakage_a)) > 10.0 * tol * np.max(np.abs(half.leakage_a))


@pytest.mark.parametrize("f_hz, tol", [(60.0, 1e-6), (1e5, 5e-4), (1e6, 5e-3)])
def test_image_rule_buried_wire_equals_two_mirrored_wires_in_the_infinite_medium(f_hz, tol):
    """With Gamma = 1 a horizontal wire at depth h in the half-space equals two wires at -h and +h
    in the infinite medium (no image code) carrying the same currents: by superposition and
    reciprocity, Z_half = (V_A + V_A') / I with I injected at the lower wire's end A and A' the
    mirror of A on the upper wire. Exact at 60 Hz; the residual grows with |1 - Gamma| (1.1e-3 at
    100 kHz, 1.1e-2 at 1 MHz) times the image share of the impedance."""
    earth = fwk.Medium.earth(RHO, EPS_R)
    h = 0.5
    a_lo, a_up = np.array([0.0, 0.0, -h]), np.array([0.0, 0.0, h])
    half = fws.solve_fullwave([_wire(20.0, h)], earth, f_hz, injection_point=a_lo, max_segment_m=0.5)
    upper = mom.Electrode("mirror", Polyline(np.array([[0.0, 0.0, h], [20.0, 0.0, h]])), 0.005, **COPPER)
    two = fws.solve_fullwave([_wire(20.0, h), upper], _infinite(earth), f_hz, injection_point=a_lo, max_segment_m=0.5)
    n_up = two.segmentation.nearest_node(a_up)
    assert n_up != two.injection_node and np.allclose(two.segmentation.nodes[n_up], a_up)
    z_two = two.node_potentials[two.injection_node] + two.node_potentials[n_up]
    assert abs(z_two / half.impedance_ohm - 1.0) < tol
    # the residual is bounded by |1 - Gamma| (the only thing the half-space adds) and vanishes with it
    assert abs(z_two / half.impedance_ohm - 1.0) < abs(1.0 - earth.mit_coefficient(f_hz)) + 1e-9
    # the image matters: the wire alone in the infinite medium reads a different impedance
    # (25 % lower at 60 Hz, 15 % at 1 MHz)
    alone = fws.solve_fullwave([_wire(20.0, h)], _infinite(earth), f_hz, injection_point=a_lo, max_segment_m=0.5)
    assert abs(alone.impedance_ohm / half.impedance_ohm - 1.0) > 0.1


def test_shared_fill_matches_the_public_builders():
    """The solver's shared fill (``matrices``) gives the same P and Z as the two public builders."""
    earth = fwk.Medium.earth(RHO, EPS_R)
    for el in (_wire(2.0, 0.5), _rod(2.0)):
        seg = mom.segment_electrodes([el], 0.5)
        p_sh, z_sh = fwk.matrices(seg, [el], earth, 1e5, n_gauss=4)
        assert np.allclose(p_sh, fwk.potential_matrix(seg, earth, 1e5, n_gauss=4), rtol=1e-14, atol=0.0)
        assert np.allclose(z_sh, fwk.impedance_matrix(seg, [el], earth, 1e5, n_gauss=4), rtol=1e-14, atol=0.0)
        parts = fwk.impedance_parts(seg, earth, 1e5, n_gauss=4)
        assert np.all(parts["image"] != 0.0)


# --------------------------------------------------------------------------------------
# Limitation of the vector-potential image against the quasi-static engine
# --------------------------------------------------------------------------------------
def test_horizontal_wire_reactance_against_the_quasi_static_solve():
    """The modified image theory images the vector potential of a horizontal element with +Gamma,
    the large-scale limit of the half-space TE reflection coefficient; while the electrode is small
    against the skin depth the exact solution has no vector-potential image, which the Deri
    complex-depth image of ``freq_grounding`` reproduces. The expected excess of the full-wave
    reactance over the quasi-static one on a uniform-current wire is the ratio of the mutual
    Neumann integral with the mirror at 2 h to the self integral (Grover's straight-filament
    formulas): 1 + (ln(l / h) - 1) / (ln(2 l / a) - 1) = 1.337 for l = 20 m, a = 5 mm, h = 0.5 m.
    The resistances agree, and a vertical rod's reactance is within 1.5 % (its image is adjacent and
    collinear). The ratio falls towards 1 as the skin depth shrinks below the wire length."""
    earth = fwk.Medium.earth(RHO, EPS_R)
    length, radius, depth = 20.0, 0.005, 0.5
    expected = 1.0 + (np.log(length / depth) - 1.0) / (np.log(2.0 * length / radius) - 1.0)
    assert expected == pytest.approx(1.337, abs=1e-3)
    top = np.array([0.0, 0.0, -depth])
    ratios = []
    for f, r_tol in ((60.0, 1e-5), (1e3, 2e-4), (1e4, 5e-3)):
        assert earth.skin_depth_m(f) > 2.0 * length  # the electrode is small against the skin depth
        fw = fws.solve_fullwave([_wire(length, depth, radius)], earth, f, injection_point=top, max_segment_m=0.5)
        qs = mom.solve_grounding_frequency([_wire(length, depth, radius)], SoilModel.uniform(RHO), f, injection_point=top, max_segment_m=0.5)
        # the uniform gauge term (computed here) taken off the full-wave value; at 10 kHz |k| D is
        # 0.56 and the engine's own static reference is masked, the subtraction is still the
        # quantity compared
        zs, zq = fw.impedance_ohm - _gauge_offset(f, RHO, EPS_R), qs.impedance_ohm
        assert abs(zs.real / zq.real - 1.0) < r_tol
        ratio = zs.imag / zq.imag
        assert abs(ratio / expected - 1.0) < 3e-2, (f, ratio)
        ratios.append(ratio)
    assert ratios[0] > ratios[1] > ratios[2] > 1.2
    # at 100 kHz the skin depth (16 m) is below the wire length and the two models converge
    fw = fws.solve_fullwave([_wire(length, depth, radius)], earth, 1e5, injection_point=top, max_segment_m=0.5)
    qs = mom.solve_grounding_frequency([_wire(length, depth, radius)], SoilModel.uniform(RHO), 1e5, injection_point=top, max_segment_m=0.5)
    assert 1.15 < (fw.impedance_ohm - _gauge_offset(1e5, RHO, EPS_R)).imag / qs.impedance_ohm.imag < ratios[-1]
    # the vertical rod: reactance within 1.5 % at 1 kHz, resistance to 1e-4
    rod_top = np.array([0.0, 0.0, 0.0])
    fw = fws.solve_fullwave([_rod()], earth, 1e3, injection_point=rod_top, max_segment_m=0.5)
    qs = mom.solve_grounding_frequency([_rod()], SoilModel.uniform(RHO), 1e3, injection_point=rod_top, max_segment_m=0.5)
    zs = fw.impedance_static_reference_ohm
    assert abs(zs.imag / qs.impedance_ohm.imag - 1.0) < 1.5e-2
    assert abs(zs.real / qs.impedance_ohm.real - 1.0) < 1e-4


# --------------------------------------------------------------------------------------
# Static reference bound, the image self term at grade, the thin-wire rule
# --------------------------------------------------------------------------------------
def test_static_reference_is_masked_above_the_kd_bound():
    """The gauge term c is the first order of e^{-jkR}/R = 1/R - jk + k^2 R / 2 + ..., uniform
    only while |k| R is small over every pair of segments and images. On the 10 m rod (D = 20 m
    with the image) the actual P - P_static fits c within 7.3 % at |k| D = 0.31 and no longer at
    0.56 (12.8 %); the engine reports the static reference while |k| D <= 0.3 and NaN above."""
    earth = fwk.Medium.earth(RHO, EPS_R)
    rod = _rod()
    seg = mom.segment_electrodes([rod], 0.5)
    static = fwk.StaticParts.build(seg, n_gauss=4)
    p0 = static.g_direct + static.g_image  # the k -> 0 kernel (unit conductivity)
    d_expected = 20.0  # nodes from z = 0 to -10 and their images to +10
    assert fws.largest_dimension_m(seg, True) == pytest.approx(d_expected, rel=1e-12)
    assert fws.largest_dimension_m(seg, False) == pytest.approx(10.0, rel=1e-12)
    assert fws.STATIC_REFERENCE_KD_MAX == 0.3

    def residual(f):
        p = fwk.potential_matrix(seg, earth, f, n_gauss=4, static=static)
        c = _gauge_offset(f, RHO, EPS_R)
        sigma_c = 1.0 / RHO + 2j * np.pi * f * EPS_R * EPS0
        return float(np.max(np.abs((p - p0 / (4.0 * np.pi * sigma_c)) - c)) / abs(c))

    f_bound = (0.3 / d_expected) ** 2 / (2.0 * np.pi * MU0 / RHO)  # |k| = sqrt(omega mu0 sigma) in the conductive range
    assert abs(_k(f_bound, RHO, EPS_R)) * d_expected == pytest.approx(0.3, rel=1e-3)
    assert residual(f_bound) < 0.08
    assert residual(1e4) > 0.1
    assert residual(60.0) < 0.015
    top = np.array([0.0, 0.0, 0.0])
    sw = fws.sweep_fullwave([rod], earth, [60.0, 1e3, 2e3, 1e4, 1e6], injection_point=top, max_segment_m=0.5)
    valid = np.array([sol.static_reference_valid for sol in sw.solutions])
    kd = np.array([sol.static_reference_kd for sol in sw.solutions])
    assert np.allclose(kd, [abs(_k(f, RHO, EPS_R)) * d_expected for f in sw.frequencies_hz], rtol=1e-12)
    assert valid.tolist() == [True, True, True, False, False]
    zs = sw.impedance_static_reference_ohm
    assert np.all(np.isfinite(zs[:3])) and np.all(np.isnan(zs[3:]))
    assert np.all(np.isfinite(sw.impedance_ohm))
    rows = sw.summary()["sweep"]
    assert rows[2]["impedance_static_reference_ohm"]["valid"] is True and rows[2]["impedance_static_reference_ohm"]["magnitude"] > 0.0
    assert rows[3]["impedance_static_reference_ohm"]["valid"] is False and rows[3]["impedance_static_reference_ohm"]["magnitude"] is None
    assert sw.summary()["static_reference"]["valid_up_to_hz"] == 2e3
    assert any("|k| D" in note for note in sw.summary()["notes"])
    # a two-node injection has no uniform term and is never masked
    two = fws.solve_fullwave([_wire(20.0, 0.5)], earth, 1e6, injection_point=np.array([0.0, 0.0, -0.5]), return_point=np.array([20.0, 0.0, -0.5]), max_segment_m=0.5)
    assert two.static_reference_valid and two.impedance_static_reference_ohm == two.impedance_ohm


def test_image_self_term_of_a_conductor_at_grade_is_exact():
    """A horizontal segment at z = 0 is its own mirror image, so its image self term must be the
    same exact closed form as the direct one, (2 / L^2) (L asinh(L / a) - sqrt(L^2 + a^2) + a) for the
    potential factor; with Gamma = 1 the half-space P then equals twice the infinite-medium P
    (whose only self term is the direct, exact one). A buried wire keeps its Gauss-averaged image."""
    earth = fwk.Medium.earth(RHO, EPS_R)
    grade = mom.Electrode("wire", Polyline(np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]])), 0.005, **COPPER)
    seg = mom.segment_electrodes([grade], 0.5)
    st = fwk.StaticParts.build(seg, n_gauss=4)
    length, radius = seg.length, seg.radius
    exact = (2.0 / length**2) * (length * np.arcsinh(length / radius) - np.sqrt(length**2 + radius**2) + radius)
    assert np.allclose(np.diag(st.g_image), exact, rtol=1e-13)
    assert np.allclose(np.diag(st.g_direct), exact, rtol=1e-13)
    assert np.allclose(st.g_image, st.g_direct, rtol=1e-13)
    assert np.allclose(st.n_image, st.n_direct, rtol=1e-13)
    # the Gauss average alone would sit 0.5 % high on a 0.5 m piece
    xi, w = 0.5 * (np.polynomial.legendre.leggauss(4)[0] + 1.0), 0.5 * np.polynomial.legendre.leggauss(4)[1]
    t = xi * length[0]
    gauss = float((np.arcsinh((length[0] - t) / radius[0]) + np.arcsinh(t / radius[0])) @ w / length[0])
    assert 4e-3 < gauss / exact[0] - 1.0 < 6e-3
    # half-space P at 1 Hz (Gamma = 1 - 1.1e-8 j) equals twice the infinite-medium P
    p_half = fwk.potential_matrix(seg, earth, 1.0, n_gauss=4, static=st)
    p_inf = fwk.potential_matrix(seg, _infinite(earth), 1.0, n_gauss=4)
    assert abs(1.0 - earth.mit_coefficient(1.0)) < 2e-8
    assert np.max(np.abs(p_half - 2.0 * p_inf)) < 2e-8 * np.max(np.abs(p_inf))
    # a buried wire's image is a distinct segment and stays on the Gauss average
    st_b = fwk.StaticParts.build(mom.segment_electrodes([_wire(20.0, 0.5)], 0.5), n_gauss=4)
    assert np.all(np.diag(st_b.g_image) < 0.5 * np.diag(st_b.g_direct))
    # the solve accepts the wire at grade; a wire whose image coincides with itself is Sunde's
    # buried wire with 2 h = a (sqrt(2 a h) = a), rho / (pi l) (ln(2 l / a) - 1) = 12.71 ohm, and the
    # non-uniform leakage of the solve sits a little below the uniform-current formula
    sol = fws.solve_fullwave([grade], earth, 60.0, injection_point=np.array([0.0, 0.0, 0.0]), max_segment_m=0.5)
    r_sunde = greens.horizontal_wire_resistance_sunde(RHO, 20.0, 0.005, 0.0025)
    assert r_sunde == pytest.approx(RHO / (np.pi * 20.0) * (np.log(2.0 * 20.0 / 0.005) - 1.0), rel=1e-12)
    assert np.isfinite(sol.impedance_static_reference_ohm) and sol.impedance_static_reference_ohm.real > 0.0
    assert 0.97 < sol.impedance_static_reference_ohm.real / r_sunde < 1.0


def test_thin_wire_rule_refuses_segments_shorter_than_eight_radii():
    earth = fwk.Medium.earth(RHO, EPS_R)
    assert fws.THIN_WIRE_MIN_LENGTH_OVER_RADIUS == 8.0
    with pytest.raises(ValueError, match="thin-wire") as info:
        fws.solve_fullwave([_rod()], earth, 60.0, max_segment_m=0.01)
    msg = str(info.value)
    assert "0.0079" in msg and "NEC-2" in msg and "8 radii" in msg
    # above the bound passes, below it is refused: a 0.1 m rod of 7.9 mm radius in one piece
    # (12.7 radii) or two (6.3 radii)
    fine = mom.Electrode("rod", Polyline(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -0.1]])), 0.0079, **COPPER)
    assert np.isfinite(fws.solve_fullwave([fine], earth, 60.0, max_segment_m=0.1).impedance_ohm)
    with pytest.raises(ValueError, match="thin-wire"):
        fws.solve_fullwave([fine], earth, 60.0, max_segment_m=0.06)
    fws.check_thin_wire(mom.segment_electrodes([fine], 0.1))
    with pytest.raises(ValueError, match=r"length / radius = 6\.33"):
        fws.check_thin_wire(mom.segment_electrodes([fine], 0.06))
    s = fws.sweep_fullwave([_rod()], earth, [60.0], max_segment_m=0.5).summary()["static_reference"]
    assert s["thin_wire_min_length_over_radius"] == 8.0 and s["min_length_over_radius"] == pytest.approx(0.5 / 0.0079)


# --------------------------------------------------------------------------------------
# F1: static subtraction reproduces the engine's closed forms
# --------------------------------------------------------------------------------------
def test_static_parts_reproduce_the_quasi_static_closed_forms():
    rod = _rod()
    seg = mom.segment_electrodes([rod], 0.5)
    # potential coefficients: the k -> 0 limit of P (unit conductivity) is mom.potential_matrix
    soil = SoilModel.uniform(RHO)


    p_mom = mom.potential_matrix(seg, greens.from_soil_model(soil), n_gauss=4)
    static = fwk.StaticParts.build(seg, n_gauss=4)
    p_static = (static.g_direct + static.g_image) * RHO / (4.0 * np.pi)
    assert np.max(np.abs(p_static - p_mom)) < 1e-12 * np.max(np.abs(p_mom))
    # the dynamic remainder vanishes with k
    earth = fwk.Medium.earth(RHO, EPS_R)
    p_lo = fwk.potential_matrix(seg, earth, 1e-6, n_gauss=4, static=static)
    assert np.max(np.abs(p_lo - p_mom)) < 1e-6 * np.max(np.abs(p_mom))
    # partial inductances: the direct Neumann integrals agree with mom's (its Deri image sent to
    # infinity: rho -> 1e30 puts the complex image depth beyond 1e14 m) to 1e-6 on every pair of
    # separated segments; on adjacent segments the engine's closed-form inner integral sits closer
    # to the exact collinear double integral than mom's Gauss product rule (both within 2 %)
    from scipy.integrate import quad

    l_mom = mom.partial_inductance_matrix(seg, 60.0, 1e30, n_gauss=4)
    l_direct = MU0 / (4.0 * np.pi) * static.n_direct * (seg.direction @ seg.direction.T)
    idx = np.arange(seg.n)
    separated = np.abs(idx[:, None] - idx[None, :]) >= 2
    assert np.max(np.abs(l_direct - l_mom)[separated]) < 1e-6 * np.max(np.abs(l_mom))
    length, radius = float(seg.length[0]), float(seg.radius[0])
    exact, _ = quad(lambda t: np.arcsinh((2.0 * length - t) / radius) - np.arcsinh((length - t) / radius), 0.0, length, points=[length - 10.0 * radius, length - radius], limit=200, epsabs=1e-13, epsrel=1e-13)
    n_mom = l_mom[0, 1].real * 4.0 * np.pi / MU0
    assert abs(static.n_direct[0, 1] / exact - 1.0) < abs(n_mom / exact - 1.0) < 2e-2
    assert abs(static.n_direct[0, 1] / exact - 1.0) < 1.5e-2
    assert static.n_direct[0, 1] == pytest.approx(static.n_direct[1, 0], rel=1e-14)
    # the exact direct self term is on the diagonal
    assert static.n_direct[0, 0] == pytest.approx(mom.neumann_direct_self(seg.length, seg.radius)[0], rel=1e-14)
    assert np.allclose(np.diag(l_direct), np.diag(l_mom), rtol=1e-12)


def test_dynamic_kernel_is_the_smooth_remainder():
    k = fwk.Medium.earth(RHO, EPS_R).wavenumber(1e6)
    r = np.array([1e-3, 0.1, 1.0, 10.0])
    g = fwk.dynamic_green(k, r)
    assert np.allclose(g, (np.exp(-1j * k * r) - 1.0) / r, rtol=1e-12, atol=0.0)
    # at small kR the remainder tends to -jk (no 1/R singularity left)
    assert g[0] == pytest.approx(-1j * k, rel=1e-3)


# --------------------------------------------------------------------------------------
# F4(a): low-frequency limit against the quasi-static engine
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("case", ["rod", "pole"])
def test_low_frequency_limit_matches_the_quasi_static_solve(examples_dir, case):
    if case == "rod":
        els, point, seg_m, i_a = [_rod()], np.array([0.0, 0.0, 0.0]), 0.5, 1.0
    else:
        els, point = _pole_electrodes(examples_dir)
        seg_m, i_a = 0.5, 1500.0
    earth = fwk.Medium.earth(RHO, EPS_R)
    qs = mom.solve_grounding_frequency(els, SoilModel.uniform(RHO), 60.0, injection_a=i_a, injection_point=point, max_segment_m=seg_m)
    fw = fws.solve_fullwave(els, earth, 60.0, injection_a=i_a, injection_point=point, max_segment_m=seg_m)
    assert fw.segmentation.n == qs.segmentation.n
    assert fw.injection_node == qs.injection_node
    assert abs(earth.mit_coefficient(60.0) - 1.0) < 1e-5
    c = _gauge_offset(60.0, RHO, EPS_R)
    assert fw.gauge_offset_ohm == pytest.approx(c, rel=1e-10)
    z_fw, z_qs = fw.impedance_ohm, qs.impedance_ohm
    # the raw Lorenz-gauge impedance sits a few 1e-3 below the quasi-static one (documented)
    assert abs(abs(z_fw) / abs(z_qs) - 1.0) < 4e-3
    # with the first-order gauge term taken off, the two engines agree to 1e-4 and 0.1 degree
    assert abs(abs(z_fw - c) / abs(z_qs) - 1.0) < 1e-4
    assert abs(np.degrees(np.angle(z_fw - c)) - np.degrees(np.angle(z_qs))) < 0.1
    # same currents to 1e-3 and the same far-node ratio of the potentials (the offset is uniform)
    assert np.max(np.abs(fw.leakage_a - qs.leakage_a)) < 1e-3 * np.max(np.abs(qs.leakage_a))
    v_fw = fw.node_potentials - c * i_a
    assert np.max(np.abs(v_fw - qs.node_potentials)) < 1e-4 * np.max(np.abs(qs.node_potentials))
    # low-frequency resistance: 1 Hz within 1e-6 once the gauge term (below 4e-4 of |Z| at 1 Hz)
    # is taken off
    qs1 = mom.solve_grounding_frequency(els, SoilModel.uniform(RHO), 1.0, injection_a=i_a, injection_point=point, max_segment_m=seg_m)
    fw1 = fws.solve_fullwave(els, earth, 1.0, injection_a=i_a, injection_point=point, max_segment_m=seg_m)
    c1 = _gauge_offset(1.0, RHO, EPS_R)
    assert abs(c1) > 1e-5 * abs(qs1.impedance_ohm)  # the term is not negligible by itself
    assert abs((fw1.impedance_ohm - c1).real / qs1.impedance_ohm.real - 1.0) < 1e-6
    assert abs(abs(fw1.impedance_ohm - c1) / abs(qs1.impedance_ohm) - 1.0) < 1e-6
    assert abs(earth.mit_coefficient(1.0) - 1.0) < 1e-7
    assert fw1.impedance_static_reference_ohm == pytest.approx(fw1.impedance_ohm - c1, rel=1e-12)
    # surface potential at grade through the full-wave kernel: the same uniform offset, and the
    # residual is bounded by the second-order term of e^{-jkR} / R = 1/R - jk + k^2 R / 2 + ...,
    # |k|^2 R_max^2 / 2 relative, with R_max the farthest source (or image) to point distance
    pts = np.array([[3.0, 0.0, 0.0], [0.0, -6.0, 0.0], [10.0, 10.0, 0.0]])
    ends = np.concatenate([fw.segmentation.a, fw.segmentation.b, fwk.mirror(fw.segmentation.a), fwk.mirror(fw.segmentation.b)])
    r_max = float(np.max(np.linalg.norm(pts[:, None, :] - ends[None, :, :], axis=-1)))
    for sol_fw, sol_qs, f_hz, cc in ((fw, qs, 60.0, c), (fw1, qs1, 1.0, c1)):
        phi_fw = sol_fw.surface_potential(pts) - cc * i_a
        phi_qs = sol_qs.surface_potential(pts)
        bound = 0.5 * abs(_k(f_hz, RHO, EPS_R)) ** 2 * r_max**2
        assert 1e-6 < bound < 1e-3
        assert np.max(np.abs(phi_fw - phi_qs) / np.abs(phi_qs)) < bound
    phi_fw1 = fw1.surface_potential(pts) - c1 * i_a
    assert np.max(np.abs(phi_fw1 - qs1.surface_potential(pts))) < 2e-5 * np.max(np.abs(qs1.surface_potential(pts)))


def test_lossless_wire_and_perfect_conductor_options():
    """sigma_s_per_m = None is a lossless wire (antenna checks); the internal impedance of a
    copper wire is on the diagonal otherwise."""
    rod = _rod()
    seg = mom.segment_electrodes([rod], 0.5)
    earth = fwk.Medium.earth(RHO, EPS_R)
    z_cu = fwk.impedance_matrix(seg, [rod], earth, 60.0, n_gauss=4)
    lossless = mom.Electrode("rod", rod.geometry, rod.radius_m)
    z_pec = fwk.impedance_matrix(seg, [lossless], earth, 60.0, n_gauss=4)
    from emitool.engine.impedance import internal

    z_int = internal.solid_round(rod.radius_m, COPPER["sigma_s_per_m"], 1.0, 60.0) * seg.length
    assert np.allclose(np.diag(z_cu - z_pec), z_int, rtol=1e-12)
    assert np.allclose(z_cu - np.diag(np.diag(z_cu)), z_pec - np.diag(np.diag(z_pec)), rtol=1e-12, atol=0.0)


# --------------------------------------------------------------------------------------
# F4(c): reciprocity
# --------------------------------------------------------------------------------------
def test_matrices_are_symmetric_and_the_solution_reciprocal():
    els = _grid_electrodes()
    earth = fwk.Medium.earth(RHO, EPS_R)
    seg = mom.segment_electrodes(els, 1.0)
    static = fwk.StaticParts.build(seg, n_gauss=4)
    for f in (60.0, 1e5, 2e6):
        p = fwk.potential_matrix(seg, earth, f, n_gauss=4, static=static)
        z = fwk.impedance_matrix(seg, els, earth, f, n_gauss=4, static=static)
        assert np.max(np.abs(p - p.T)) < 1e-10 * np.max(np.abs(p))
        assert np.max(np.abs(z - z.T)) < 1e-10 * np.max(np.abs(z))
    # mixed radii must not break the symmetry (the regularisation is symmetric in the pair)
    mixed = [mom.Electrode("ring", Polyline(np.array([[-1.0, -1.0, -0.5], [1.0, -1.0, -0.5], [1.0, 1.0, -0.5]])), 0.0067, **COPPER), mom.Electrode("rod", Polyline(np.array([[1.0, -1.0, -0.5], [1.0, -1.0, -3.5]])), 0.0079, **COPPER)]
    seg_m = mom.segment_electrodes(mixed, 0.5)
    p = fwk.potential_matrix(seg_m, earth, 1e5, n_gauss=4)
    z = fwk.impedance_matrix(seg_m, mixed, earth, 1e5, n_gauss=4)
    assert np.max(np.abs(p - p.T)) < 1e-10 * np.max(np.abs(p))
    assert np.max(np.abs(z - z.T)) < 1e-10 * np.max(np.abs(z))
    # reciprocity of the solution at 1 MHz on the grid: V_B(I at A) = V_A(I at B)
    corner, far = np.array([0.0, 0.0, -0.5]), np.array([20.0, 20.0, -0.5])
    s_ab = fws.solve_fullwave(els, earth, 1e6, injection_point=corner, max_segment_m=1.0)
    s_ba = fws.solve_fullwave(els, earth, 1e6, injection_point=far, max_segment_m=1.0)
    assert s_ab.node_potentials[s_ba.injection_node] == pytest.approx(s_ba.node_potentials[s_ab.injection_node], rel=1e-8)
    assert s_ab.impedance_ohm.real > 0.0 and s_ba.impedance_ohm.real > 0.0


# --------------------------------------------------------------------------------------
# F4(e): the segment-length rule
# --------------------------------------------------------------------------------------
def test_segment_rule_refuses_an_under_resolved_case():
    earth = fwk.Medium.earth(RHO, EPS_R)
    allowed = fws.max_segment_m(earth, 1e7, segments_per_wavelength=10)
    assert allowed == pytest.approx(earth.wavelength_m(1e7) / 10.0, rel=1e-12)
    assert 0.5 < allowed < 1.0
    with pytest.raises(ValueError, match=r"segment") as info:
        fws.solve_fullwave([_rod()], earth, 1e7, max_segment_m=2.0)
    msg = str(info.value)
    assert f"{allowed:.3g}" in msg and "1e+07 Hz" in msg
    # the sweep applies the rule at its highest frequency, whatever the order of the list
    with pytest.raises(ValueError, match=r"segment"):
        fws.sweep_fullwave([_rod()], earth, [1e7, 60.0], max_segment_m=2.0)
    # a finer control refuses what the default accepts
    fws.solve_fullwave([_rod()], earth, 1e7, max_segment_m=0.5)
    with pytest.raises(ValueError, match=r"segment"):
        fws.solve_fullwave([_rod()], earth, 1e7, max_segment_m=0.5, segments_per_wavelength=20)
    # the rule checks the segments as cut, not only the requested maximum
    with pytest.raises(ValueError, match=r"segment"):
        fws.solve_fullwave([_wire(1.3)], earth, 1e7, max_segment_m=1.3)


def test_burial_is_enforced_for_the_earth_and_not_in_free_space():
    earth = fwk.Medium.earth(RHO, EPS_R)
    above = mom.Electrode("mast", Polyline(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]])), 0.01, **COPPER)
    with pytest.raises(ValueError, match="buried"):
        fws.solve_fullwave([above], earth, 1e3, max_segment_m=0.5)
    sol = fws.solve_fullwave([above], fwk.Medium.free_space(), 1e6, max_segment_m=0.5)
    assert np.isfinite(sol.impedance_ohm)


# --------------------------------------------------------------------------------------
# Two-node (delta-gap type) injection and the sweep container
# --------------------------------------------------------------------------------------
def test_two_node_injection_reads_the_impedance_between_the_nodes():
    """A current injected at A and extracted at B: Z = (V_A - V_B) / I, the reading of a delta-gap
    source by linearity; KCL holds (the leakage sums to zero), and the single-node solve is the
    limit with the return at remote earth."""
    els = [_wire(20.0, 0.5)]
    earth = fwk.Medium.earth(RHO, EPS_R)
    a, b = np.array([0.0, 0.0, -0.5]), np.array([20.0, 0.0, -0.5])
    s = fws.solve_fullwave(els, earth, 1e4, injection_a=2.0, injection_point=a, return_point=b, max_segment_m=1.0)
    assert s.return_node is not None and s.return_node != s.injection_node
    assert s.impedance_ohm == pytest.approx((s.node_potentials[s.injection_node] - s.node_potentials[s.return_node]) / 2.0, rel=1e-12)
    assert abs(np.sum(s.leakage_a)) < 1e-9 * np.max(np.abs(s.leakage_a))
    # superposition: the two-node solution is the difference of two single-node solutions
    sa = fws.solve_fullwave(els, earth, 1e4, injection_a=2.0, injection_point=a, max_segment_m=1.0)
    sb = fws.solve_fullwave(els, earth, 1e4, injection_a=2.0, injection_point=b, max_segment_m=1.0)
    assert np.allclose(s.node_potentials, sa.node_potentials - sb.node_potentials, rtol=1e-9, atol=1e-9 * np.max(np.abs(sa.node_potentials)))


def test_sweep_container_and_summary_fields():
    earth = fwk.Medium.earth(RHO, EPS_R)
    freqs = [1e6, 60.0, 1e4]
    sw = fws.sweep_fullwave([_rod()], earth, freqs, max_segment_m=0.5, injection_point=np.array([0.0, 0.0, 0.0]))
    assert list(sw.frequencies_hz) == sorted(freqs)
    assert sw.impedance_ohm.shape == (3,) and np.all(np.isfinite(sw.impedance_ohm))
    for f, sol in zip(sw.frequencies_hz, sw.solutions, strict=True):
        assert sol.frequency_hz == f
        assert sol.impedance_ohm == pytest.approx(sws_z(sw, f), rel=1e-12)
    s = sw.summary()
    assert s["n_frequencies"] == 3 and s["low_frequency"]["frequency_hz"] == 60.0
    assert [row["frequency_hz"] for row in s["sweep"]] == sorted(freqs)
    assert s["low_frequency"]["impedance_ohm"]["magnitude"] == pytest.approx(abs(sw.impedance_ohm[0]))
    assert s["segment_rule"]["segments_per_wavelength"] == 10
    assert s["medium"]["rho_ohm_m"] == RHO and s["medium"]["eps_r"] == EPS_R
    assert s["max_magnitude"]["frequency_hz"] == 1e6
    assert "gauge_offset_ohm" in s["sweep"][0]


def sws_z(sw, f):
    return sw.impedance_ohm[list(sw.frequencies_hz).index(f)]


def test_surface_grid_through_the_full_wave_kernel():
    earth = fwk.Medium.earth(RHO, EPS_R)
    sol = fws.solve_fullwave([_rod()], earth, 1e5, injection_point=np.array([0.0, 0.0, 0.0]), max_segment_m=0.5)
    x = np.arange(-4.0, 4.01, 1.0)
    g = fw_fields.surface_grid(sol, x, x, stride_m=1.0)
    assert g.potential_v.shape == (x.size, x.size) and g.method == "fullwave_mit"
    assert g.reference_v == pytest.approx(sol.gpr_v)
    # the potential peaks above the rod and falls away from it; touch rises away from the rod
    j = i = int(np.argmin(np.abs(x)))
    assert g.potential_v[j, i] == g.potential_max_v
    assert g.touch_v[0, 0] > g.touch_v[j, i]
    assert np.all(g.step_v >= 0.0) and g.step_max_v > 0.0


# --------------------------------------------------------------------------------------
# F3: schema, loader, CLI end to end on a short sweep
# --------------------------------------------------------------------------------------
def _short_case(examples_dir, tmp_path, name="rod_harmonic_impedance.toml", sweep="[50.0, 1.0e3, 1.0e5, 1.0e6]"):
    import re

    text = (examples_dir / name).read_text(encoding="utf-8")
    text, n = re.subn(r"sweep_hz\s*=\s*\[[^\]]*\]", f"sweep_hz = {sweep}", text)
    assert n == 1
    case = tmp_path / f"short_{name}"
    case.write_text(text, encoding="utf-8")
    return case


def test_schema_requirements_for_em_fields(examples_dir, tmp_path):
    from emitool.io import loader, schema

    data = tomllib.loads((examples_dir / "rod_harmonic_impedance.toml").read_text(encoding="utf-8"))
    assert not schema.validation_errors(data)
    cf = schema.validate_case_dict(data)
    assert cf.analysis.mode == "em_fields" and cf.soil.eps_r == EPS_R and cf.frequency.sweep_hz[0] == 50.0
    eng = loader.to_engine(loader.LoadedCase(cf, examples_dir / "rod_harmonic_impedance.toml", "x"))
    assert eng.extras["eps_r"] == EPS_R and eng.extras["sweep_hz"] == list(cf.frequency.sweep_hz)
    assert eng.extras["segments_per_wavelength"] == 10

    def bad(mutate, needle):
        d = json.loads(json.dumps(data))
        mutate(d)
        errs = schema.validation_errors(d)
        assert errs and any(needle in e["msg"] or needle in e["loc"] for e in errs), (needle, errs)

    bad(lambda d: d["soil"].pop("eps_r"), "eps_r")
    bad(lambda d: d["frequency"].pop("sweep_hz"), "sweep_hz")
    bad(lambda d: d["frequency"].__setitem__("sweep_hz", []), "sweep_hz")
    bad(lambda d: d["soil"].update({"model": "two_layer", "rho_ohm_m": [100.0, 50.0], "thickness_m": [2.0]}), "uniform")
    bad(lambda d: d["energization"]["injections"].append(dict(d["energization"]["injections"][0])), "one injection")
    bad(lambda d: d["analysis"].__setitem__("segments_per_wavelength", 2), "segments_per_wavelength")
    # sweep_hz belongs to em_fields only
    other = tomllib.loads((examples_dir / "ieee80_b1_grid.toml").read_text(encoding="utf-8"))
    other["frequency"]["sweep_hz"] = [60.0]
    errs = schema.validation_errors(other)
    assert errs and any("sweep_hz" in e["msg"] for e in errs)


def test_cli_end_to_end_short_sweep(examples_dir, tmp_path):
    pytest.importorskip("matplotlib")
    from typer.testing import CliRunner

    from emitool.cli.main import app
    from emitool.results import store

    runner = CliRunner()
    case = _short_case(examples_dir, tmp_path)
    r = runner.invoke(app, ["validate", str(case)])
    assert r.exit_code == 0, r.output
    r = runner.invoke(app, ["run", str(case), "--out", str(tmp_path), "--json", "--report"])
    assert r.exit_code == 0, r.output
    s = json.loads(r.output)
    assert s["kind"] == "em_fields" and s["n_frequencies"] == 4
    assert [row["frequency_hz"] for row in s["sweep"]] == [50.0, 1e3, 1e5, 1e6]
    lf = s["low_frequency"]
    assert lf["frequency_hz"] == 50.0
    # the 50 Hz value sits within 1 % of Dwight's rod resistance and |Z| rises to the MHz


    r_dwight = greens.rod_resistance_dwight(RHO, 10.0, 0.0079)
    assert abs(lf["impedance_ohm"]["magnitude"] / r_dwight - 1.0) < 1.5e-2
    assert s["sweep"][-1]["impedance_ohm"]["magnitude"] > 1.5 * lf["impedance_ohm"]["magnitude"]
    assert all(row["impedance_ohm"]["real"] > 0.0 for row in s["sweep"])
    assert s["grids"] and s["grids"][0]["frequency_hz"] == 50.0 and len(s["grids"]) == 4
    run_dir = tmp_path / s["run_id"]
    ds = store.load_dataset(run_dir / "result.nc")
    try:
        assert ds.sizes["frequency"] == 4 and "node" in ds.sizes and "segment" in ds.sizes
        for name in ("impedance_magnitude_ohm", "impedance_angle_deg", "impedance_real_ohm", "impedance_imag_ohm", "gpr_v"):
            assert ds[name].dims == ("frequency",)
        assert ds["node_potential_v"].dims == ("frequency", "node")
        assert ds["leakage_a"].dims == ("frequency", "segment")
        assert ds["grid0_potential_v"].dims == ("frequency", "grid0_y", "grid0_x")
        assert float(ds["impedance_magnitude_ohm"].values[0]) == pytest.approx(lf["impedance_ohm"]["magnitude"])
    finally:
        ds.close()
    html = (run_dir / "report.html").read_text(encoding="utf-8")
    assert "em_fields" in html and html.count("data:image/png;base64,") >= 3
    assert f"{lf['impedance_ohm']['magnitude']:.4g}" in html
    # the VTK export takes the lowest frequency of the sweep
    from emitool.results.view3d import export_vtk

    vtk = export_vtk(run_dir)
    assert {p.name for p in vtk} == {"conductors.vtk", "surface_grid0.vtk"}
    assert f"CELL_DATA {s['n_segments']}" in (run_dir / "conductors.vtk").read_text(encoding="ascii")
    # text output and the sweep command's metric
    r = runner.invoke(app, ["run", str(case), "--out", str(tmp_path)])
    assert r.exit_code == 0 and "harmonic impedance" in r.output, r.output
    r = runner.invoke(app, ["sweep", str(case), "soil.eps_r", "4,36", "--json"])
    assert r.exit_code == 0, r.output
    rows = json.loads(r.output)["rows"]
    assert len(rows) == 2 and all("z_lf_magnitude_ohm" in row for row in rows)
    # the examples validate as shipped
    for name in ("rod_harmonic_impedance.toml", "grid_harmonic_impedance.toml"):
        r = runner.invoke(app, ["validate", str(examples_dir / name)])
        assert r.exit_code == 0, r.output
