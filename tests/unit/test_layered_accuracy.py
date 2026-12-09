"""Accuracy of the N-layer Green's function near sources just under an interface.

Three evaluation paths share one split of the layered-earth potential: closed-form images for
every path with at most one reflection (direct or transmitted term, the air mirror and every
single reflection at a layer interface reached through transmission) plus a smooth remainder of
paths with two or more reflections, integrated along the source segment with a Gauss rule whose
subdivision follows the distance of the observation point to the segment (``greens.LayeredSoil``,
the compiled kernels of ``kernels.py`` and the grade-level table of ``surface.py``).

Acceptance:

(a) three and four layers of equal resistivity are a uniform half-space whose line-source
    potential is exactly ``2 rho/(4 pi L) [asinh((L - t)/d) + asinh(t/d)]``: every potential
    matrix entry of the pole electrode (same-layer, adjacent and non-adjacent pairs, points at
    the wire radius) at 0.5 m and 0.25 m segmentation and the grade potentials on the 12 m grid
    agree with that closed form within 1e-8 relative, through the direct kernel and through the
    table; the LF solve itself agrees with the uniform solve;
(b) the remainder contains no path with fewer than two reflections: at large lambda it decays
    at least as fast as exp(-lambda h) with h the remainder floor of the layer pair
    (``remainder_floors``), while the unsubtracted kernel does not;
(c) the adaptive source quadrature integrates the remainder to 1e-8 relative to the total
    potential for pairs at every distance (against a converged subdivided reference) in the
    invented five-layer soil of the pole example and in thin-layer three-layer soils, and leaves
    far pairs on the four-point rule; the two-layer image series is reproduced to 1e-8 for line
    sources, the lower-medium image series to 1e-8 for line sources seen from below the
    interface;
(d) reciprocity at 1e-8 with the closed-form terms, numpy against numba at 1e-10;
(e) a conductor crossing an interface is split there in every solver path, and the kernels
    refuse a segment that was not.
"""

from __future__ import annotations

import numpy as np
import pytest

from emitool.engine.geometry import Polyline
from emitool.engine.grounding import fields, greens, mom, surface
from emitool.engine.models import SoilModel

FIVE_LAYER = SoilModel((100.0, 400.0, 1200.0, 350.0, 30.0), (0.4, 0.25, 0.2, 6.0))  # invented, examples/pole_ground_multilayer.toml
needs_numba = pytest.mark.skipif(not greens.numba_available(), reason="numba (fast extra) not installed")


def pole_electrodes() -> list[mom.Electrode]:
    """The ring and the two rods of examples/pole_ground_multilayer.toml."""
    ring = np.array([[-1.0, -1.0, -0.5], [1.0, -1.0, -0.5], [1.0, 1.0, -0.5], [-1.0, 1.0, -0.5], [-1.0, -1.0, -0.5]])
    return [
        mom.Electrode("ring", Polyline(ring), 0.0067, 5.8e7, 1.0),
        mom.Electrode("rod_a", Polyline(np.array([[-1.0, -1.0, -0.5], [-1.0, -1.0, -3.548]])), 0.0079, 5.8e7, 1.0),
        mom.Electrode("rod_b", Polyline(np.array([[1.0, 1.0, -0.5], [1.0, 1.0, -3.548]])), 0.0079, 5.8e7, 1.0),
    ]


def rel_err(got, want) -> float:
    assert got.shape == want.shape and np.all(np.isfinite(got))
    return float(np.max(np.abs(got - want) / np.abs(want)))


def galerkin_points(seg: mom.Segmentation, n: int = 4) -> np.ndarray:
    xi, _ = mom._gauss01(n)
    return (seg.a[:, None, :] + xi[None, :, None] * (seg.b - seg.a)[:, None, :]).reshape(-1, 3)


def grid_12m() -> np.ndarray:
    x = np.arange(-6.0, 6.0 + 1e-9, 0.5)
    return fields._points(x, x)


def subdivided_reference(soil: greens.LayeredSoil, obs, a, b, radius, pieces: int) -> np.ndarray:
    """Line potential with every segment cut into ``pieces`` equal parts, each integrated with the
    soil's own rule: the closed-form part is additive over the parts and the remainder's
    quadrature error falls with the fourth power of the piece length."""
    out = np.zeros((obs.shape[0], a.shape[0]))
    for k in range(pieces):
        aa = a + (k / pieces) * (b - a)
        bb = a + ((k + 1) / pieces) * (b - a)
        out += soil.line_potential(obs, aa, bb, radius) / pieces
    return out


# --------------------------------------------------------------------------------------
# (a) equal layers are a uniform half-space
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("model", [SoilModel((250.0, 250.0, 250.0), (0.4, 1.5)), SoilModel((250.0, 250.0, 250.0, 250.0), (0.4, 0.5, 1.0))])
@pytest.mark.parametrize("max_segment_m", [0.5, 0.25])
def test_equal_layers_reproduce_the_uniform_closed_form(model, max_segment_m):
    lay = greens.LayeredSoil.from_model(model)
    uni = greens.from_soil_model(SoilModel.uniform(250.0))
    seg = mom.segment_electrodes(pole_electrodes(), max_segment_m, split_depths=lay.interfaces)
    layers = lay.layer_of(seg.mid[:, 2])
    assert len(set(layers)) >= 2 and 0 not in set(layers)  # ring and rods start under the 0.4 m interface
    pts = galerkin_points(seg)
    lo = lay.layer_of(pts[:, 2])
    pairs = {(int(o), int(s)) for o in lo for s in layers}
    assert any(abs(o - s) == 1 for o, s in pairs) and any(o == s for o, s in pairs)
    got = lay.line_potential(pts, seg.a, seg.b, seg.radius)
    want = uni.line_potential(pts, seg.a, seg.b, seg.radius)
    assert rel_err(got, want) < 1e-8
    # points at the wire radius beside the ring and the rods, and midpoints (collocation)
    beside = seg.mid.copy()
    beside[:, 0] += seg.radius
    assert rel_err(lay.line_potential(beside, seg.a, seg.b, seg.radius), uni.line_potential(beside, seg.a, seg.b, seg.radius)) < 1e-8
    assert rel_err(lay.line_potential(seg.mid, seg.a, seg.b, seg.radius), uni.line_potential(seg.mid, seg.a, seg.b, seg.radius)) < 1e-8
    # the Galerkin potential matrix built by the solver
    assert rel_err(mom.potential_matrix(seg, lay), mom.potential_matrix(seg, uni)) < 1e-8
    # grade potentials on the 12 m grid, direct kernel and table
    g = grid_12m()
    assert rel_err(lay.line_potential(g, seg.a, seg.b, seg.radius), uni.line_potential(g, seg.a, seg.b, seg.radius)) < 1e-8
    table = surface.build_grade_table(lay, seg.a, seg.b, seg.radius, 30.0, lay.n_src_gauss)
    assert rel_err(surface.grade_line_potential(table, g, seg.a, seg.b, seg.radius), uni.line_potential(g, seg.a, seg.b, seg.radius)) < 1e-8
    # non-adjacent pairs through point sources: grade against the bottom layer
    deep = np.array([[0.3, -0.2, -(lay.interfaces[-1] + 0.6)], [2.0, 1.0, -(lay.interfaces[-1] + 2.0)]])
    assert rel_err(lay.point_potential(g[:5], deep, 0.0), uni.point_potential(g[:5], deep, 0.0)) < 1e-8


def test_equal_layers_lf_solve_and_surface_match_the_uniform_solve():
    model = SoilModel((250.0, 250.0, 250.0), (0.4, 1.5))
    lay = mom.solve_grounding(pole_electrodes(), model, 1500.0, max_segment_m=0.5)
    assert lay.soil.kind == "layered"
    # the uniform reference on the same segmentation: the layered solve cuts the rods at the
    # 1.9 m interface, and that discretisation alone moves the resistance by 3e-5
    uniform = SoilModel.uniform(250.0)
    uni_soil = greens.from_soil_model(uniform)
    leak, gpr = mom.solve_equipotential(mom.potential_matrix(lay.segmentation, uni_soil), 1500.0)
    uni = mom.GroundingSolution(lay.segmentation, uni_soil, uniform, leak, gpr, 1500.0)
    assert uni.soil.kind == "uniform"
    assert lay.resistance_ohm == pytest.approx(uni.resistance_ohm, rel=1e-8)
    assert np.allclose(lay.leakage_a, uni.leakage_a, rtol=1e-7, atol=1e-9 * np.max(np.abs(uni.leakage_a)))
    g = grid_12m()
    assert rel_err(lay.surface_potential(g), uni.surface_potential(g)) < 1e-8
    assert rel_err(lay.surface_potential(g, method="direct"), uni.surface_potential(g)) < 1e-8
    plain = mom.solve_grounding(pole_electrodes(), uniform, 1500.0, max_segment_m=0.5)
    assert np.any(np.isclose(-lay.segmentation.nodes[:, 2], 1.9)) and not np.any(np.isclose(-plain.segmentation.nodes[:, 2], 1.9))
    assert abs(plain.resistance_ohm / lay.resistance_ohm - 1.0) < 1e-4  # the interface cut, not the kernel


# --------------------------------------------------------------------------------------
# (b) the remainder holds two or more reflections only
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("model", [FIVE_LAYER, SoilModel((100.0, 300.0, 50.0), (0.3, 0.5)), SoilModel((100.0, 25.0), (1.5,))])
def test_remainder_decays_like_a_two_reflection_image(model):
    """At lambda = 10 / h_min every remainder kernel value is below 10 exp(-lambda h_floor), with
    h_floor the remainder floor of the layer pair (the smaller of the thinnest layer between and
    including the two layers and twice the thinnest layer outside that span, a path bouncing in
    an outside layer having to cross it twice), for points placed within a tenth of a layer thickness of the
    interfaces, where any missing one-reflection image would leave a term of order
    exp(-lambda * 0.2 h) >> exp(-lambda h). The unsubtracted kernel is checked to be large."""
    soil = greens.LayeredSoil.from_model(model)
    n = soil.n_layers
    floors = soil.remainder_floors()
    assert floors.shape == (n, n) and np.all(floors > 0.0) and np.allclose(floors, floors.T)
    tops = np.concatenate([[0.0], soil.interfaces])
    bots = np.concatenate([soil.interfaces, [soil.interfaces[-1] + 2.0 * soil.thickness[-1]]])
    lam = np.array([[10.0 / float(np.min(soil.thickness))]])
    h_min = float(np.min(soil.thickness))
    assert np.all(floors <= 2.0 * h_min)  # the thinnest layer bounds every pair, once or twice
    for o in range(n):
        for s in range(n):
            bound = 10.0 * np.exp(-lam[0, 0] * floors[o, s])
            for zo_frac in (0.05, 0.95):
                for zs_frac in (0.05, 0.95):
                    zo = tops[o] + zo_frac * (bots[o] - tops[o])
                    zs = tops[s] + zs_frac * (bots[s] - tops[s])
                    rem = soil._secondary_kernel(lam, np.array([[zo]]), np.array([[zs]]), o, s)
                    assert abs(float(rem[0, 0])) <= bound, (o, s, zo, zs, float(rem[0, 0]), bound)
            # the subtraction removed something large: coincident points in the same layer see
            # the direct term 1, points 0.01 h_min on either side of a shared interface the
            # transmitted term (1 + r) e^{-0.2} >= 0.4 e^{-0.2}, both far above the bound
            if o == s:
                zm = 0.5 * (tops[o] + bots[o])
                big = soil._full_kernel(lam, np.array([[zm]]), np.array([[zm]]), o, o)
            elif abs(o - s) == 1:
                p = float(soil.interfaces[min(o, s)])
                zo = p - 0.01 * h_min if o < s else p + 0.01 * h_min
                zs = p + 0.01 * h_min if o < s else p - 0.01 * h_min
                big = soil._full_kernel(lam, np.array([[zo]]), np.array([[zs]]), o, s)
            else:
                continue
            assert abs(float(big[0, 0])) > 1e2 * bound


def test_closed_form_terms_are_reciprocal_and_complete():
    soil = greens.LayeredSoil.from_model(FIVE_LAYER)
    n = soil.n_layers
    for o in range(n):
        for s in range(n):
            terms = soil._closed_form_terms(o, s)
            assert len(terms) == n + 1 - abs(o - s)
            planes = [p for _, p in terms]
            assert planes.count(None) == 1  # one direct or transmitted term
            # reciprocity of the weights term by term (rho_s times transmissions is symmetric)
            back = soil._closed_form_terms(s, o)
            for (w1, p1), (w2, p2) in zip(sorted(terms, key=lambda t: (-1.0 if t[1] is None else t[1])), sorted(back, key=lambda t: (-1.0 if t[1] is None else t[1])), strict=True):
                assert p1 == p2 and w1 == pytest.approx(w2, rel=1e-13)
    # same layer: direct, air mirror, own interfaces and every interface reached by transmission
    terms = dict((p, w) for w, p in soil._closed_form_terms(0, 0))
    r = (soil.rho[1:] - soil.rho[:-1]) / (soil.rho[1:] + soil.rho[:-1])
    assert terms[None] == soil.rho[0] and terms[0.0] == soil.rho[0] and terms[soil.interfaces[0]] == pytest.approx(soil.rho[0] * r[0])
    assert terms[soil.interfaces[1]] == pytest.approx(soil.rho[0] * (1.0 - r[0] ** 2) * r[1])


# --------------------------------------------------------------------------------------
# (c) adaptive source quadrature
# --------------------------------------------------------------------------------------
def _near_and_far_pairs(soil, seg, pts):
    ab = seg.b - seg.a
    length = np.linalg.norm(ab, axis=1)
    u = ab / length[:, None]
    rel = pts[:, None, :] - seg.a[None, :, :]
    t = np.clip(np.sum(rel * u[None], axis=2), 0.0, length[None, :])
    d = np.linalg.norm(rel - t[:, :, None] * u[None], axis=2)
    return d / length[None, :]


def test_source_quadrature_converged_in_the_five_layer_soil():
    soil = greens.LayeredSoil.from_model(FIVE_LAYER)
    seg = mom.segment_electrodes(pole_electrodes(), 0.5, split_depths=soil.interfaces)
    pts = np.vstack([galerkin_points(seg), grid_12m()[::7]])
    got = soil.line_potential(pts, seg.a, seg.b, seg.radius)
    ref = subdivided_reference(soil, pts, seg.a, seg.b, seg.radius, 24)
    ref2 = subdivided_reference(soil, pts, seg.a, seg.b, seg.radius, 48)
    assert rel_err(ref, ref2) < 2e-9  # the reference is converged
    assert rel_err(got, ref2) < 1e-8
    ratio = _near_and_far_pairs(soil, seg, pts)
    pieces = soil.source_pieces(pts, seg.a, seg.b)
    assert pieces.shape == got.shape and pieces.min() == 1 and pieces.max() > 1
    assert np.all(pieces[ratio > soil.near_factor] == 1)  # far pairs keep the four-point rule
    # close pairs are subdivided unless the remainder floor of the layer pair already exceeds
    # near_factor segment lengths (possible for pairs deep in a thick layer; none in this soil at
    # 0.5 m segments)
    length = np.linalg.norm(seg.b - seg.a, axis=1)
    floors = soil.remainder_floors()[soil.layer_of(pts[:, 2])[:, None], soil.layer_of(seg.mid[:, 2])[None, :]]
    close = (ratio < 0.05) & (floors < 0.95 * soil.near_factor * length[None, :])
    assert close.sum() > 10 and np.all(pieces[close] > 1)
    # far pairs equal the plain four-point rule: bit for bit on the compiled path, which sums
    # every pair serially; the numpy path evaluates each piece count on its own index set, so the
    # vectorised filter sums of a pair can land one ulp apart
    plain = greens.LayeredSoil(soil.rho, soil.thickness, soil.hankel, soil.n_src_gauss, near_factor=0.0)
    got_plain = plain.line_potential(pts, seg.a, seg.b, seg.radius)
    far = pieces == 1
    if greens.active_backend() == "numba":
        assert np.array_equal(got[far], got_plain[far])
    else:
        np.testing.assert_allclose(got[far], got_plain[far], rtol=5e-16, atol=0.0)
    assert rel_err(got_plain, ref2) > 1e-7  # the plain rule is the one that misses the 1e-8 target


@pytest.mark.parametrize("model, els, seg_m", [
    (SoilModel((100.0, 300.0, 50.0), (0.3, 0.5)), [mom.Electrode("rod", Polyline(np.array([[0.0, 0.0, -0.1], [0.0, 0.0, -4.0]])), 0.008), mom.Electrode("wire", Polyline(np.array([[-2.0, 0.3, -0.2], [2.0, 0.3, -0.2]])), 0.006)], 1.0),
    (SoilModel((300.0, 100.0, 50.0), (0.3, 20.0)), [mom.Electrode("slope", Polyline(np.array([[-3.0, 0.0, -0.4], [3.0, 0.0, -6.0]])), 0.008), mom.Electrode("wire", Polyline(np.array([[-3.0, 1.0, -0.5], [3.0, 1.0, -0.5]])), 0.006)], 2.0),
    (FIVE_LAYER, [mom.Electrode(f"w{i}", Polyline(np.array([[0.0, 7.0 * i, -0.5], [14.0, 7.0 * i, -0.5]])), 0.005) for i in range(3)] + [mom.Electrode("c", Polyline(np.array([[7.0, 0.0, -0.5], [7.0, 14.0, -0.5]])), 0.005)], 2.0),
])
def test_source_quadrature_converged_with_long_segments_in_thin_layers(model, els, seg_m):
    soil = greens.LayeredSoil.from_model(model)
    seg = mom.segment_electrodes(els, seg_m, split_depths=soil.interfaces)
    pts = np.vstack([galerkin_points(seg), fields._points(np.linspace(-1.0, 8.0, 7), np.linspace(-1.0, 8.0, 7))])
    got = soil.line_potential(pts, seg.a, seg.b, seg.radius)
    ref = subdivided_reference(soil, pts, seg.a, seg.b, seg.radius, 32)
    ref2 = subdivided_reference(soil, pts, seg.a, seg.b, seg.radius, 64)
    assert rel_err(ref, ref2) < 2e-9
    assert rel_err(got, ref2) < 1e-8
    plain = greens.LayeredSoil(soil.rho, soil.thickness, soil.hankel, soil.n_src_gauss, near_factor=0.0)
    assert rel_err(plain.line_potential(pts, seg.a, seg.b, seg.radius), ref2) > 1e-7


def test_two_layer_line_sources_match_the_image_series_to_1e8():
    rng = np.random.default_rng(21)
    model = SoilModel((100.0, 400.0), (0.6,))  # K = 0.6, thin top layer: the remainder's images sit 1.2 m and closer
    img = greens.from_soil_model(model, tol=1e-12)
    lay = greens.LayeredSoil.from_model(model)
    a = np.column_stack([rng.uniform(-3, 3, 10), rng.uniform(-3, 3, 10), -rng.uniform(0.05, 0.55, 10)])
    b = a + np.column_stack([rng.uniform(-1.5, 1.5, 10), rng.uniform(-1.5, 1.5, 10), np.zeros(10)])
    mid = 0.5 * (a + b)
    obs = np.vstack([mid, mid + np.array([1e-4, 0.0, 0.0]), a + np.array([0.0, 0.02, -0.01]), np.column_stack([rng.uniform(-4, 4, 12), rng.uniform(-4, 4, 12), -rng.uniform(0.02, 0.58, 12)])])
    radius = 1e-4  # the image series regularises every image with the radius: keep that term negligible
    assert rel_err(lay.line_potential(obs, a, b, radius), img.line_potential(obs, a, b, radius)) < 1e-8
    # observation points below the interface against the lower-medium image series for line sources
    rho1, rho2, h = 100.0, 25.0, 0.6
    k = (rho2 - rho1) / (rho2 + rho1)
    lower = greens.LayeredSoil.from_model(SoilModel((rho1, rho2), (h,)))
    orders = np.arange(0, 6000)
    series = greens.ImageSoil(rho1, (1.0 + k) * k**orders, 2.0 * orders * h, "lower_medium")
    below = np.column_stack([rng.uniform(-3, 3, 14), rng.uniform(-3, 3, 14), -rng.uniform(0.61, 3.0, 14)])
    below = np.vstack([below, mid + np.array([0.0, 0.0, -0.7])])  # right under the segments, just below the interface
    # this set holds points 5 cm beside a segment with the remainder's images 1.2 m and more
    # away: with the 61-point filter alone it misses 1e-8 (the filter's 1.5e-9 d / r law, not the
    # quadrature); the near filter closes it
    assert rel_err(lower.line_potential(below, a, b, 0.0), series.line_potential(below, a, b, 0.0)) < 1e-8


def two_layer_lower_medium_line_series(rho1: float, rho2: float, h: float, obs, a, b, radius) -> np.ndarray:
    """Exact two-layer potential (V per A) of uniformly leaking segments lying in the lower
    medium, by the ray expansion applied image by image to the finite line source closed form,
    ``r = (rho2 - rho1)/(rho2 + rho1)``, ``F(p)`` the line-source factor of the segment reflected
    about the plane at depth ``p`` (``None``: the segment itself):

    * point in the lower medium: ``rho2/(4 pi) [F(None) - r F(h) + (1 - r^2) sum_{n>=0} r^n F(-n h)]``
      (direct term, reflection at the interface from below, and the paths that cross into the
      top layer, bounce ``n`` times between the interface and the air and cross back);
    * point at grade: ``rho1 (1 + r)/(4 pi) 2 sum_{n>=0} r^n F(-n h)`` (the lower-medium image
      series of Tagg / Telford by reciprocity, incident and air-reflected terms coinciding at
      z = 0).

    The series is summed until ``|r|^n`` falls below 1e-17."""
    obs = np.atleast_2d(np.asarray(obs, dtype=float))
    a = np.atleast_2d(np.asarray(a, dtype=float))
    b = np.atleast_2d(np.asarray(b, dtype=float))
    rad2 = np.broadcast_to(np.asarray(radius, dtype=float), (a.shape[0],)) ** 2
    r = (rho2 - rho1) / (rho2 + rho1)
    n_max = int(np.ceil(np.log(1e-17) / np.log(abs(r)))) + 1 if r != 0.0 else 1

    def f(plane):
        return greens._line_source_factor(obs, greens.LayeredSoil._reflect(a, plane), greens.LayeredSoil._reflect(b, plane), rad2)

    bounce = sum(r**n * f(-n * h) for n in range(n_max))
    at_grade = obs[:, 2] == 0.0
    assert np.all(at_grade | (-obs[:, 2] > h)), "points in the lower medium or at grade only"
    lower = rho2 / (4.0 * np.pi) * (f(None) - r * f(h) + (1.0 - r * r) * bounce)
    grade = rho1 * (1.0 + r) / (4.0 * np.pi) * 2.0 * bounce
    return np.where(at_grade[:, None], grade, lower)


def test_lower_medium_line_series_reduces_to_the_image_soil_and_the_uniform_half_space():
    rng = np.random.default_rng(8)
    a = np.column_stack([rng.uniform(-2, 2, 5), rng.uniform(-2, 2, 5), -rng.uniform(0.7, 2.0, 5)])
    b = a + np.column_stack([rng.uniform(-1, 1, 5), rng.uniform(-1, 1, 5), rng.uniform(-0.3, 0.3, 5)])
    g = grid_12m()[::9]
    uni = greens.from_soil_model(SoilModel.uniform(130.0))
    assert rel_err(two_layer_lower_medium_line_series(130.0, 130.0, 0.4, g, a, b, 0.01), uni.line_potential(g, a, b, 0.01)) < 1e-14
    below = np.column_stack([rng.uniform(-3, 3, 6), rng.uniform(-3, 3, 6), -rng.uniform(0.5, 4.0, 6)])
    assert rel_err(two_layer_lower_medium_line_series(130.0, 130.0, 0.4, below, a, b, 0.01), uni.line_potential(below, a, b, 0.01)) < 1e-14
    # grade points: the ImageSoil form of the Tagg / Telford series used elsewhere in this file
    rho1, rho2, h = 100.0, 25.0, 0.6
    k = (rho2 - rho1) / (rho2 + rho1)
    orders = np.arange(0, 6000)
    series = greens.ImageSoil(rho1, (1.0 + k) * k**orders, 2.0 * orders * h, "lower_medium")
    # that ImageSoil shifts the images upwards for a source in the top layer and a point below; by
    # reciprocity its value for (point at depth z, source at depth zs) is the potential at zs from
    # a source at z, so evaluate it with the roles swapped on point sources and compare the grade
    # closed form on very short segments (20 micrometres) centred on those points
    src = np.column_stack([rng.uniform(-2, 2, 4), rng.uniform(-2, 2, 4), -rng.uniform(0.7, 3.0, 4)])
    pts = np.column_stack([rng.uniform(-2, 2, 7), rng.uniform(-2, 2, 7), np.zeros(7)])
    want = series.point_potential(src, pts, 0.0).T  # (grade points, deep sources)
    tiny_a = src - np.array([1e-5, 0.0, 0.0])
    tiny_b = src + np.array([1e-5, 0.0, 0.0])
    assert rel_err(two_layer_lower_medium_line_series(rho1, rho2, h, pts, tiny_a, tiny_b, 0.0), want) < 1e-10


@pytest.mark.parametrize("rho1, rho2", [(250.0, 100.0), (100.0, 400.0)])
def test_pole_under_the_interface_in_a_two_layer_soil_against_the_exact_series(rho1, rho2):
    """Sources just under an interface with a real contrast: the pole electrode (ring at 0.5 m
    under a 0.4 m interface, rods to 3.548 m) in the lower medium of a two-layer soil, every pair of the
    0.5 m segmentation (Galerkin points, midpoints, points at the wire radius) and the 12 m grade
    grid through the direct kernel and through the table, against the exact ray series. The
    remaining deviation is the digital filter's error on the remainder's images, which grows
    like 1.5e-9 times the image distance over the horizontal distance and is largest at the
    wire radius (0.0067 m) under the 0.4 m layer (the bound stated in docs/grounding.md)."""
    h = 0.4
    lay = greens.LayeredSoil.from_model(SoilModel((rho1, rho2), (h,)))
    seg = mom.segment_electrodes(pole_electrodes(), 0.5, split_depths=lay.interfaces)
    assert np.all(lay.layer_of(seg.mid[:, 2]) == 1) and lay.n_layers == 2
    beside = seg.mid.copy()
    beside[:, 0] += seg.radius
    pts = np.vstack([galerkin_points(seg), seg.mid, beside])
    got = lay.line_potential(pts, seg.a, seg.b, seg.radius)
    want = two_layer_lower_medium_line_series(rho1, rho2, h, pts, seg.a, seg.b, seg.radius)
    assert rel_err(got, want) < 1e-8
    g = grid_12m()
    want_g = two_layer_lower_medium_line_series(rho1, rho2, h, g, seg.a, seg.b, seg.radius)
    assert rel_err(lay.line_potential(g, seg.a, seg.b, seg.radius), want_g) < 1e-8
    table = surface.build_grade_table(lay, seg.a, seg.b, seg.radius, 30.0, lay.n_src_gauss)
    assert rel_err(surface.grade_line_potential(table, g, seg.a, seg.b, seg.radius), want_g) < 1e-8
    # with the 61-point filter everywhere the same pairs miss by 1e-7 and more
    far_only = greens.LayeredSoil(lay.rho, lay.thickness, lay.hankel, lay.n_src_gauss, near_filter_ratio=0.0)
    assert rel_err(far_only.line_potential(pts, seg.a, seg.b, seg.radius), want) > 5e-8


def two_layer_lower_medium_point_series(rho1: float, rho2: float, h: float, obs, src) -> np.ndarray:
    """Point-source form of ``two_layer_lower_medium_line_series`` for points in the lower medium."""
    r = (rho2 - rho1) / (rho2 + rho1)
    d = obs[:, None, :] - src[None, :, :]
    rh2 = d[:, :, 0] ** 2 + d[:, :, 1] ** 2
    zo, zs = -obs[:, 2][:, None], -src[:, 2][None, :]
    out = 1.0 / np.sqrt(rh2 + (zo - zs) ** 2) - r / np.sqrt(rh2 + (zo + zs - 2.0 * h) ** 2)
    for n in range(int(np.ceil(np.log(1e-17) / np.log(abs(r)))) + 1):
        out += (1.0 - r * r) * r**n / np.sqrt(rh2 + (zo + zs + 2.0 * n * h) ** 2)
    return rho2 / (4.0 * np.pi) * out


@pytest.mark.parametrize("backend", ["numpy", pytest.param("numba", marks=needs_numba)])
def test_zero_radius_point_sources_one_above_the_other(backend):
    """Point sources of zero radius exactly above one another (r_h = 0, the regularised distance
    at its floor): the remainder is clamped at 1.3e-4 times the larger of the floor and the
    vertical separation and goes through the near filter, where the clamp's bias and the
    filter's error are both one to two 1e-8 of the remainder, so the exact series is met to 5e-8
    (measured 1.2e-8; 3.3e-8 with the floor alone as the scale); with the far filter alone the same pairs
    miss by 2.8e-5 (its 1.45e-9 d/r law at the clamp), and with r regularised at 1e-9 m instead of
    clamped the remainder would underflow to zero there (35 % of the potential missing in the
    rho2 = 4 rho1 case)."""
    rho1, rho2, h = 100.0, 400.0, 0.4
    lay = greens.LayeredSoil.from_model(SoilModel((rho1, rho2), (h,)))
    z = -np.array([0.53, 0.9, 1.4, 2.2, 3.5])
    rod = np.column_stack([np.full(z.size, 0.7), np.full(z.size, -0.2), z])
    pts = np.vstack([rod, rod + np.array([0.003, 0.0, 0.0]), rod + np.array([0.05, 0.04, 0.0]), rod + np.array([1.5, -0.5, 0.0])])
    got = lay.point_potential(pts, rod, 0.0, backend=backend)
    want = two_layer_lower_medium_point_series(rho1, rho2, h, pts, rod)
    off = np.isfinite(want)  # the self pairs of zero-radius point sources are infinite in both
    assert off.sum() == want.size - z.size
    assert rel_err(got[off], want[off]) < 5e-8
    assert rel_err(got[z.size :], want[z.size :]) < 1e-8  # 3 mm beside: well within the near filter's range
    far_only = greens.LayeredSoil(lay.rho, lay.thickness, lay.hankel, lay.n_src_gauss, near_filter_ratio=0.0)
    bad = far_only.point_potential(pts[: z.size], rod, 0.0, backend=backend)
    assert rel_err(bad[off[: z.size]], want[: z.size][off[: z.size]]) > 1e-5


def test_remainder_is_continuous_across_the_filter_switch():
    """At the switch radius, near_filter_ratio times the larger of the floor and the vertical
    separation, the two filters must agree on the remainder to the far filter's accuracy there
    (a few 1e-9 of the potential, measured 2.0e-9 in the invented five-layer soil of the pole
    example, where the remainder of first-layer pairs is as large as the potential itself), for
    every layer pair, and the clamp moves the remainder by no more than a few 1e-8 of the
    potential (measured 4.7e-9 in that soil; the remainder itself cancels for some pairs, so its
    own relative bias is not the measure)."""
    soil = greens.LayeredSoil.from_model(FIVE_LAYER)
    floors = soil.remainder_floors()
    tops = np.concatenate([[0.0], soil.interfaces])
    bots = np.concatenate([soil.interfaces, [soil.interfaces[-1] + 2.0]])
    n = soil.n_layers
    for o in range(n):
        for s in range(n):
            zo = np.array([0.5 * (tops[o] + bots[o])])
            zs = np.array([tops[s] + 0.3 * (bots[s] - tops[s])])
            r_sw = soil.near_filter_ratio * max(floors[o, s], abs(zo[0] - zs[0]))
            lo_, ls_ = np.array([o]), np.array([s])
            below = soil._secondary_pairs(np.array([r_sw * (1.0 - 1e-12)]), zo, zs, lo_, ls_)[0]
            above = soil._secondary_pairs(np.array([r_sw * (1.0 + 1e-12)]), zo, zs, lo_, ls_)[0]
            scale = abs(soil.point_potential(np.array([[0.0, 0.0, -zo[0]]]), np.array([[r_sw, 0.0, -zs[0]]]), 0.0)[0, 0])
            assert abs(below - above) < 5e-9 * max(abs(below), scale), (o, s, below, above, scale)
            # the clamp: the remainder at r = 0 (regularised to R_FLOOR) equals the one at the clamp
            # radius c, and the even quadratic through c and 2c puts the true r = 0 value within
            # the stated bias of the clamped one
            c = greens.R_CLAMP_RATIO * max(floors[o, s], abs(zo[0] - zs[0]))
            at_zero = soil._secondary_pairs(np.array([greens.R_FLOOR]), zo, zs, lo_, ls_)[0]
            at_c = soil._secondary_pairs(np.array([c]), zo, zs, lo_, ls_)[0]
            at_2c = soil._secondary_pairs(np.array([2.0 * c]), zo, zs, lo_, ls_)[0]
            extrapolated = (4.0 * at_c - at_2c) / 3.0
            scale0 = abs(soil.point_potential(np.array([[0.0, 0.0, -zo[0]]]), np.array([[0.0, 0.0, -zs[0]]]), 0.0)[0, 0])  # the pair's potential at r = 0
            assert at_zero == at_c and abs(at_c - extrapolated) < 5e-8 * scale0, (o, s, at_c, extrapolated, scale0)


# --------------------------------------------------------------------------------------
# (d) reciprocity and the compiled path
# --------------------------------------------------------------------------------------
def test_reciprocity_with_the_closed_form_terms():
    soil = greens.LayeredSoil.from_model(FIVE_LAYER)
    tops = np.concatenate([[0.0], soil.interfaces])
    bots = np.concatenate([soil.interfaces, [soil.interfaces[-1] + 3.0]])
    pts = []
    rng = np.random.default_rng(4)
    for k in range(soil.n_layers):
        for frac in (0.03, 0.5, 0.97):
            pts.append([rng.uniform(-2, 2), rng.uniform(-2, 2), -(tops[k] + frac * (bots[k] - tops[k]))])
    pts = np.array(pts)
    g = soil.point_potential(pts, pts, 0.0)
    off = ~np.eye(pts.shape[0], dtype=bool)  # the self term of a zero-radius point source is infinite
    assert rel_err(g[off], g.T[off]) < 1e-8
    g = soil.point_potential(pts, pts, 0.01)
    assert rel_err(g, g.T) < 1e-8


@needs_numba
def test_compiled_path_matches_numpy_with_the_closed_form_terms():
    rng = np.random.default_rng(13)
    soil = greens.LayeredSoil.from_model(FIVE_LAYER)
    seg = mom.segment_electrodes(pole_electrodes(), 0.5, split_depths=soil.interfaces)
    pts = np.vstack([galerkin_points(seg), grid_12m()[::5], np.column_stack([rng.uniform(-3, 3, 20), rng.uniform(-3, 3, 20), -rng.uniform(0.0, 8.0, 20)])])
    fast = soil.line_potential(pts, seg.a, seg.b, seg.radius, backend="numba")
    ref = soil.line_potential(pts, seg.a, seg.b, seg.radius, backend="numpy")
    assert np.allclose(fast, ref, rtol=1e-10, atol=1e-10 * np.max(np.abs(ref)))
    pieces = soil.source_pieces(pts, seg.a, seg.b)
    assert np.any(pieces > 1) and np.any(pieces == 1)  # the compared pairs exercise both the subdivided and the single-piece branch of kernels._pieces
    fast = soil.point_potential(pts, pts[:7], 0.0079, backend="numba")
    ref = soil.point_potential(pts, pts[:7], 0.0079, backend="numpy")
    assert np.allclose(fast, ref, rtol=1e-10, atol=1e-10 * np.max(np.abs(ref)))
    g = grid_12m()
    table = surface.build_grade_table(soil, seg.a, seg.b, seg.radius, 30.0, soil.n_src_gauss)
    t_fast = surface.grade_line_potential(table, g, seg.a, seg.b, seg.radius, backend="numba")
    t_ref = surface.grade_line_potential(table, g, seg.a, seg.b, seg.radius, backend="numpy")
    assert np.allclose(t_fast, t_ref, rtol=1e-10, atol=1e-10 * np.max(np.abs(t_ref)))
    assert rel_err(t_ref, soil.line_potential(g, seg.a, seg.b, seg.radius, backend="numpy")) < 1e-6


# --------------------------------------------------------------------------------------
# (e) interface split guarantee
# --------------------------------------------------------------------------------------
def _interfaces_inside(seg: mom.Segmentation, interfaces: np.ndarray) -> np.ndarray:
    """True for segments with an interface strictly between their end depths."""
    d_lo = np.minimum(-seg.a[:, 2], -seg.b[:, 2])
    d_hi = np.maximum(-seg.a[:, 2], -seg.b[:, 2])
    return np.any((interfaces[None, :] > d_lo[:, None] + 1e-9) & (interfaces[None, :] < d_hi[:, None] - 1e-9), axis=1)


SPLIT_CASES = [
    ("three_layer_rod", SoilModel((100.0, 300.0, 50.0), (0.3, 0.5)), [mom.Electrode("rod", Polyline(np.array([[0.0, 0.0, -0.5], [0.0, 0.0, -30.0]])), 0.008, 5.8e7, 1.0)], 0.5),
    ("three_layer_rod_from_grade", SoilModel((100.0, 300.0, 50.0), (0.3, 0.5)), [mom.Electrode("rod", Polyline(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -3.0]])), 0.008, 5.8e7, 1.0)], 1.0),
    ("three_layer_slope", SoilModel((100.0, 300.0, 50.0), (0.3, 0.5)), [mom.Electrode("slope", Polyline(np.array([[-4.0, 0.0, -0.1], [4.0, 0.0, -2.0]])), 0.008, 5.8e7, 1.0), mom.Electrode("wire", Polyline(np.array([[-4.0, 0.0, -0.1], [-4.0, 3.0, -0.1]])), 0.008, 5.8e7, 1.0)], 0.7),
    ("five_layer_mixed", FIVE_LAYER, [mom.Electrode("rod", Polyline(np.array([[1.0, 1.0, -0.2], [1.0, 1.0, -7.0]])), 0.008, 5.8e7, 1.0), mom.Electrode("slope", Polyline(np.array([[1.0, 1.0, -0.2], [6.0, 1.0, -1.3]])), 0.008, 5.8e7, 1.0), mom.Electrode("flat", Polyline(np.array([[1.0, 1.0, -0.2], [1.0, 5.0, -0.2]])), 0.008, 5.8e7, 1.0)], 0.9),
]


@pytest.mark.parametrize("name, model, els, seg_m", SPLIT_CASES, ids=[c[0] for c in SPLIT_CASES])
def test_every_solver_path_splits_conductors_at_the_interfaces(name, model, els, seg_m):
    interfaces = np.cumsum(np.asarray(model.thickness))
    seg = mom.segment_electrodes(els, seg_m, split_depths=interfaces)
    assert not np.any(_interfaces_inside(seg, interfaces))
    # without the split the same conductors do cross the interfaces
    unsplit = mom.segment_electrodes(els, seg_m)
    assert np.any(_interfaces_inside(unsplit, interfaces))
    lf = mom.solve_grounding(els, model, 100.0, max_segment_m=seg_m)
    fd = mom.solve_grounding_frequency(els, model, 60.0, max_segment_m=seg_m)
    for sol in (lf, fd):
        s = sol.segmentation
        assert not np.any(_interfaces_inside(s, interfaces))
        lay_a = sol.soil.layer_of(np.minimum(s.a[:, 2], s.b[:, 2]) + 1e-7)  # just inside the deeper end
        lay_b = sol.soil.layer_of(np.maximum(s.a[:, 2], s.b[:, 2]) - 1e-7)  # just inside the shallower end
        lay_m = sol.soil.layer_of(s.mid[:, 2])
        assert np.array_equal(lay_a, lay_m) and np.array_equal(lay_b, lay_m)
        # every interface crossed by a conductor is a segment end
        for depth in interfaces:
            crossed = any(min(-e.geometry.points_m[:, 2]) < depth < max(-e.geometry.points_m[:, 2]) for e in els)
            if crossed:
                assert np.any(np.isclose(-s.nodes[:, 2], depth, atol=1e-9))


def test_rod_pieces_do_not_straddle_the_0p8_m_interface():
    model = SoilModel((100.0, 300.0, 50.0), (0.3, 0.5))
    rod = [mom.Electrode("rod", Polyline(np.array([[0.0, 0.0, -0.5], [0.0, 0.0, -30.0]])), 0.008)]
    unsplit = mom.segment_electrodes(rod, 0.5)
    straddling = _interfaces_inside(unsplit, np.array([0.3, 0.8]))
    assert straddling.sum() == 1 and -unsplit.a[straddling][0, 2] == pytest.approx(0.5) and -unsplit.b[straddling][0, 2] == pytest.approx(1.0)
    sol = mom.solve_grounding(rod, model, 1000.0, max_segment_m=0.5)
    assert not np.any(_interfaces_inside(sol.segmentation, np.array([0.3, 0.8])))
    assert sol.segmentation.n == 60
    # the kernels refuse a segmentation that was not split (before any evaluation)
    with pytest.raises(ValueError, match="interface"):
        sol.soil.line_potential(np.array([[1.0, 0.0, 0.0]]), unsplit.a, unsplit.b, unsplit.radius)
    with pytest.raises(ValueError, match="interface"):
        surface.build_grade_table(sol.soil, unsplit.a, unsplit.b, unsplit.radius, 10.0, sol.soil.n_src_gauss)


def test_segmentation_cut_rule_matches_the_kernel_check_in_metres():
    """``segment_electrodes`` cuts an edge at an interface by the same rule in metres as
    ``LayeredSoil.check_segments`` (``greens.INTERFACE_TOL_M``): an end point carrying float noise
    a few 1e-8 m above an interface on a long edge is cut there (a cut at 1e-9 of the edge
    parameter would leave it uncut, and the solver would refuse its own segmentation)."""
    model = SoilModel((100.0, 300.0, 50.0), (0.3, 0.5))
    interfaces = np.array([0.3, 0.8])
    tol = greens.INTERFACE_TOL_M
    cases = [
        ([mom.Electrode("rod", Polyline(np.array([[0.0, 0.0, -0.3 + 2e-8], [0.0, 0.0, -30.3]])), 0.008, 5.8e7, 1.0)], 0.5),
        ([mom.Electrode("slope", Polyline(np.array([[0.0, 0.0, -0.29999998], [100.0, 0.0, -50.3]])), 0.008, 5.8e7, 1.0)], 5.0),
    ]
    for els, seg_m in cases:
        for sol in (mom.solve_grounding(els, model, 100.0, max_segment_m=seg_m), mom.solve_grounding_frequency(els, model, 60.0, max_segment_m=seg_m)):
            s = sol.segmentation
            assert not np.any(_interfaces_inside(s, interfaces))
            sol.soil.check_segments(s.a, s.b)
            assert np.any(np.isclose(-s.nodes[:, 2], 0.3, atol=tol))  # the 2e-8 m sliver above the interface is its own segment
            assert np.all(np.isfinite(sol.leakage_a))
    # a straddle below the tolerance is accepted by both: no cut, no refusal, one segment per layer
    rod = [mom.Electrode("rod", Polyline(np.array([[0.0, 0.0, -0.3 + 5e-10], [0.0, 0.0, -30.3]])), 0.008)]
    seg = mom.segment_electrodes(rod, 0.5, split_depths=interfaces)
    assert not np.any(-seg.nodes[:, 2] == 0.3) and seg.n == mom.segment_electrodes(rod, 0.5, split_depths=[0.8]).n
    greens.LayeredSoil.from_model(model).check_segments(seg.a, seg.b)
    # the reference solve with the end exactly on the interface agrees with the slivered one to the segmentation error
    exact = mom.solve_grounding([mom.Electrode("rod", Polyline(np.array([[0.0, 0.0, -0.3], [0.0, 0.0, -30.3]])), 0.008)], model, 100.0, max_segment_m=0.5)
    noisy = mom.solve_grounding(cases[0][0], model, 100.0, max_segment_m=0.5)
    assert abs(noisy.resistance_ohm / exact.resistance_ohm - 1.0) < 1e-3


# --------------------------------------------------------------------------------------
# same-layer remainder: the ratio-of-exponentials identities with subnormal divisors
# --------------------------------------------------------------------------------------
SUBNORMAL_CASES = [
    # thin layer under a thick one: points within 5 mm of the 5 m interface, e_t = exp(-lam (zo + zs)) subnormal for lam > 71
    (SoilModel((100.0, 1000.0, 10.0), (5.0, 0.01)), -4.995, 0.1),
    (SoilModel((100.0, 1000.0, 10.0), (5.0, 0.01)), -4.9995, 0.1),
    (SoilModel((300.0, 50.0, 500.0, 20.0), (0.5, 20.0, 0.1)), -20.499, 0.3),
]


def _reference_secondary_kernel(soil: greens.LayeredSoil):
    """The remainder as the full kernel minus every closed-form term as a direct exponential
    (no ratio identities): the definition of ``_secondary_kernel`` without its shortcuts."""
    _rho, _rloc, _top, _bot, _thick, cf_n, _cf_w, cf_plane, cf_wk, _floors = soil._compiled_tables()

    def ref(lam, zo, zs, o, s):
        sec = soil._full_kernel(lam, zo, zs, o, s)
        for q in range(int(cf_n[o, s])):
            plane = cf_plane[o, s, q]
            dist = np.abs(zo - zs) if np.isnan(plane) else np.abs(zo + zs - 2.0 * plane)
            sec = sec - cf_wk[o, s, q] * np.exp(-lam * dist)
        return sec

    return ref


@pytest.mark.parametrize("model, z, r", SUBNORMAL_CASES)
def test_same_layer_remainder_identities_survive_subnormal_divisors(model, z, r, monkeypatch):
    """``e_b = e2_s / e_t`` divides two subnormals once ``lam (zo + zs - 2t)`` exceeds about 708,
    while ``e_b`` itself is O(1) for points near the bottom of a layer much thicker than the one
    below it and its coefficient ``Rd_s - r_s`` is not small: the identity must fall back to the
    direct exponential there (``kernels.EXP_RATIO_FLOOR``). Checked at the kernel level, on the
    numpy and the compiled potentials against the shortcut-free remainder, and that the abscissae
    of the near filter do reach the subnormal range for these points."""
    soil = greens.LayeredSoil.from_model(model)
    s = int(soil.layer_of(np.array([z]))[0])
    zo = zs = np.array([[-z]])
    top = soil._top(s)
    lam = np.logspace(0.0, 3.5, 400)[None, :]
    assert np.any(np.exp(-lam * (zo + zs - 2.0 * top)) < greens.kernels.EXP_RATIO_FLOOR)
    ref = _reference_secondary_kernel(soil)
    got = soil._secondary_kernel(lam, zo, zs, s, s)
    want = ref(lam, zo, zs, s, s)
    assert np.max(np.abs(got - want)) < 1e-10 * np.max(np.abs(want))
    obs = np.array([[r, 0.0, z]])
    src = np.array([[0.0, 0.0, z]])
    got_np = soil.point_potential(obs, src, 0.0, backend="numpy")
    got_nb = soil.point_potential(obs, src, 0.0, backend="numba") if greens.numba_available() else got_np
    monkeypatch.setattr(greens.LayeredSoil, "_secondary_kernel", lambda self, lam, zo, zs, o, s: ref(lam, zo, zs, o, s))
    want = soil.point_potential(obs, src, 0.0, backend="numpy")
    assert rel_err(got_np, want) < 1e-9
    assert rel_err(got_nb, want) < 1e-9
    # two horizontal 1 m segments 5 mm above the interface seen at the wire radius
    a = np.array([[0.0, 0.0, z], [1.0, 0.0, z]])
    b = np.array([[1.0, 0.0, z], [2.0, 0.0, z]])
    rad = np.array([0.008, 0.008])
    pts = np.array([[0.5, 0.008, z], [1.5, 0.008, z]])
    want_line = soil.line_potential(pts, a, b, rad, backend="numpy")
    monkeypatch.undo()
    assert rel_err(soil.line_potential(pts, a, b, rad, backend="numpy"), want_line) < 1e-9
    if greens.numba_available():
        assert rel_err(soil.line_potential(pts, a, b, rad, backend="numba"), want_line) < 1e-9
