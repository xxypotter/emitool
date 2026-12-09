"""Soil Green's functions for buried electrodes (design 4.4(b)).

Coordinates: x, y horizontal, z vertical with z <= 0 below grade (depth = -z).

Uniform earth with the insulating air interface (positive image, Sunde)::

    g = rho/(4 pi) [ 1/R(source) + 1/R(air image) ]

Two-layer earth (sources and observations in the top layer, interface at depth h,
K = (rho2 - rho1)/(rho2 + rho1)) as the image series::

    V = rho1 I/(4 pi) sum_{n=-N..N} K^|n| [ 1/sqrt(rho_h^2 + (z_o - z_s - 2nh)^2) + 1/sqrt(rho_h^2 + (z_o + z_s - 2nh)^2) ]

i.e. every image order n contributes two point sources at z' = z_s + 2nh and z'' = -z_s + 2nh with
weight K^|n|. The series is truncated at a relative tolerance; near |K| -> 1 it converges slowly,
and beyond order ``max_terms``, ``from_soil_model`` returns the N-layer kernel instead.

N-layer earth (any number of layers, sources and observation points in any layer): the Hankel
transform of the potential is built from the generalised reflection coefficients of the layer
stack (the DC limit of the standard layered-medium recursion, Sunde Ch. 3, Wait)::

    r_k = (rho_{k+1} - rho_k)/(rho_{k+1} + rho_k)                       local coefficient at interface k
    Rd_k = (r_k + Rd_{k+1} e^{-2 lambda h_{k+1}}) / (1 + r_k Rd_{k+1} e^{-2 lambda h_{k+1}}),  Rd_N = 0
    Ru_1 = 1 (air),  Ru_k = (-r_{k-1} + Ru_{k-1} e^{-2 lambda h_{k-1}}) / (1 - r_{k-1} Ru_{k-1} e^{-2 lambda h_{k-1}})

In the source layer (top t, bottom b, thickness h) the potential per unit current is
rho_s/(4 pi) times the J0 transform of::

    e^{-lambda |z - z_s|} + [ Ru e^{-lambda (z + z_s - 2t)} + Rd e^{-lambda (2b - z - z_s)}
                              + Ru Rd ( e^{-lambda (2h - z + z_s)} + e^{-lambda (2h + z - z_s)} ) ] / (1 - Ru Rd e^{-2 lambda h})

and the field is carried into the other layers with the amplitude continuity
``A_{k+1} = D_k (1 + Rd_k) / (1 + Rd_{k+1} e^{-2 lambda h_{k+1}})`` (downwards, and its mirror upwards).
Setting Rd = K and Ru = 1 reproduces the two-layer image series term by term.

Split of the N-layer kernel. Expanded in ray paths, the kernel is a sum of
point images: every path from the source to the observation point contributes
``w e^{-lambda d}`` with ``d`` its vertical length and ``w`` the product of the transmission
factors ``1 + r_k`` (downwards) or ``1 - r_k`` (upwards) at the interfaces it crosses and of
the reflection factors ``r_k`` (from above), ``-r_k`` (from below) or ``+1`` (air) where it
turns. Every path with at most one reflection is taken out in closed form (``_closed_form_terms``):
the direct or transmitted term, the air mirror, and the single reflection at every interface
above or below both points reached through transmission, ``n + 1 - |o - s|`` terms for layers
``o`` and ``s`` of ``n``. Each is a point image at the mirror depth ``2p - z_s`` of the source
about the reflecting plane ``p`` (the direct term for the plane ``None``), so a uniformly
leaking segment gets the finite line-source closed form for every one of them, and the same
``w e^{-lambda d}`` is subtracted from the kernel in the lambda domain, from one table, so the
closed form and the subtraction cannot disagree. The remainder holds the paths with two or more
reflections only: its nearest image lies at least one layer thickness from the observation point
(``remainder_floors``: the thinnest layer between the two points, or twice the thinnest layer
outside their span, whichever is less), it is smooth on that scale, and it goes through a digital
linear filter of Phase 1 (Guptasarma and Singh 1997) at the regularised horizontal distance
``r = sqrt(r_h^2 + a^2)`` (the same thin-wire convention as the closed-form images). The relative
error of such a filter on an image term grows with the ratio of the image's vertical distance
``d`` to ``r``: 1.45e-9 d/r for the 61-point filter, 1.7e-12 d/r for the 120-point one (measured
on ``e^{-lambda d}`` against ``1/sqrt(r^2 + d^2)``; both flatten near 2e-9 and 3e-12 for
``r >= d``), and since every remainder image has ``d >= floor`` the 61-point filter is accurate
to a few 1e-9 of the remainder once ``r`` exceeds the floor and degrades below it; relative to
the potential its error grows with the vertical separation of the two points over ``r`` when
that separation exceeds the floor (the remainder's images then sit that far away while the
potential falls with the separation). Pairs with ``r < near_filter_ratio * max(floor, |zo - zs|)``
therefore take the 120-point filter (``NEAR_FILTER_RATIO`` = 4: at the switch the two filters
agree to a few 1e-9 of the potential for every layer pair of the invented five-layer soil of
``examples/pole_ground_multilayer.toml``, and at the wire radius of a rod under a 0.3 m layer,
d/r up to 400, the 120-point error is 7e-10), the others keep the 61-point filter at its cost.
Inside the remainder ``r`` is clamped at ``R_CLAMP_RATIO`` = 1.3e-4 times that same scale, where
the clamp's bias (the remainder is even and smooth in ``r`` on the scale of its nearest image, at
least the scale away, so it moves by about (r/scale)^2, 1.7e-8) balances the 120-point filter's
error 1.7e-12 scale / r (1.3e-8): zero-radius point sources exactly one above the other, the only
case that reaches the clamp (conductors of any real radius never do), are good to a few 1e-8 of
the potential instead of underflowing to a remainder of zero.
With equal resistivities every reflection factor vanishes and the remainder is identically
zero, so the layered kernel then reproduces the uniform closed form to roundoff.

Uniformly leaking straight segments have the closed-form potential of a finite line source, which
is applied to every closed-form image, so no quadrature is needed for the singular parts::

    V(p) = rho/(4 pi L) [ asinh((L - t)/d) + asinh(t/d) ],  t = (p - a).u,  d^2 = |p - a|^2 - t^2 + a_w^2

with ``a_w`` the wire radius (thin-wire regularisation for observation points on the conductor).
The remainder is integrated along the source segment with Gauss-Legendre points: ``n_src_gauss``
per piece, the segment being cut into ``ceil(near_factor L / D)`` equal pieces (at most
``max_pieces``) where ``D`` is a lower bound of the distance from the observation point to the
nearest remainder image, ``sqrt(d_h^2 + max(h_floor, d_z)^2)`` with ``d_h`` the horizontal
distance to the segment, ``d_z`` the vertical distance to its depth range and ``h_floor`` the
floor of ``remainder_floors`` (numerical controls, see ``source_pieces``). Pairs farther than
``near_factor`` segment lengths keep the single four-point rule and its cost; near pairs are
integrated to about 1e-9 of the total potential coefficient
(``tests/unit/test_layered_accuracy.py``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from emitool.engine.grounding import kernels
from emitool.engine.models import SoilModel
from emitool.engine.soil.filters import HankelFilter, load_filter

LAYERED_FILTER = "gupt_61_1997"  # 61-point J0 filter for the remainder of far pairs: error 1.45e-9 d/r on an image at vertical distance d seen at horizontal distance r
NEAR_FILTER = "gupt_120_1997"  # 120-point J0 filter for near pairs: error 1.7e-12 d/r on the same image, twice the cost
NEAR_FILTER_RATIO = 4.0  # a pair with r < NEAR_FILTER_RATIO * remainder floor takes the 120-point filter (numerical control)
R_CLAMP_RATIO = 1.3e-4  # r is clamped at R_CLAMP_RATIO * max(remainder floor, |zo - zs|) inside the remainder (zero-radius point sources one above the other)
N_SRC_GAUSS = 4  # Gauss-Legendre points per piece of the source segment for the remainder
NEAR_FACTOR = 2.0  # pieces = ceil(NEAR_FACTOR * L / D): a pair closer than this many segment lengths is subdivided
MAX_PIECES = 16  # cap on the subdivision of one source segment
R_FLOOR = 1e-9  # floor of the regularised horizontal distance (closed-form terms of point sources of zero radius)
INTERFACE_TOL_M = 1e-9  # a layer interface more than this (metres) inside a segment's depth range is a crossing: segment_electrodes cuts there and check_segments refuses a segment that was not cut


# --------------------------------------------------------------------------------------
# Kernel backend: numpy (reference) or numba (compiled, ``fast`` extra)
# --------------------------------------------------------------------------------------
BACKENDS = ("auto", "numpy", "numba")
_BACKEND = os.environ.get("EMITOOL_GREENS_BACKEND", "auto").strip().lower() or "auto"
if _BACKEND not in BACKENDS:  # pragma: no cover - environment misuse
    raise ValueError(f"EMITOOL_GREENS_BACKEND must be one of {BACKENDS}, got {_BACKEND!r}")


def numba_available() -> bool:
    """True when the compiled kernels can be used (numba importable: ``pip install emitool[fast]``)."""
    return bool(kernels.AVAILABLE)


def set_backend(name: str) -> None:
    """Select the kernel backend for every soil object: ``"auto"`` (numba when installed, else
    numpy), ``"numpy"`` (the reference path) or ``"numba"`` (compiled; raises when unavailable)."""
    global _BACKEND
    if name not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {name!r}")
    if name == "numba" and not numba_available():
        raise RuntimeError("the numba backend was requested but numba is not installed (fast extra)")
    _BACKEND = name


def active_backend(requested: str | None = None) -> str:
    """The backend that a call will run on: ``"numba"`` or ``"numpy"``. ``requested`` overrides the
    module setting for one call."""
    name = _BACKEND if requested is None else requested
    if name not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {name!r}")
    if name == "numba" and not numba_available():
        raise RuntimeError("the numba backend was requested but numba is not installed (fast extra)")
    if name == "auto":
        return "numba" if numba_available() else "numpy"
    return name


# --------------------------------------------------------------------------------------
# Closed-form electrodes
# --------------------------------------------------------------------------------------
def hemisphere_resistance(rho: float, radius_m: float) -> float:
    return rho / (2.0 * np.pi * radius_m)


def sphere_resistance(rho: float, radius_m: float, depth_m: float | None = None) -> float:
    """Isolated sphere rho/(4 pi a); with the surface image at centre depth d: rho/(4 pi a) (1 + a/(2d))."""
    r = rho / (4.0 * np.pi * radius_m)
    return r if depth_m is None else r * (1.0 + radius_m / (2.0 * depth_m))


def rod_resistance_dwight(rho: float, length_m: float, radius_m: float) -> float:
    """Dwight (1936) vertical rod driven from the surface: rho/(2 pi L) (ln(4L/a) - 1)."""
    return rho / (2.0 * np.pi * length_m) * (np.log(4.0 * length_m / radius_m) - 1.0)


def horizontal_wire_resistance_sunde(rho: float, length_m: float, radius_m: float, depth_m: float) -> float:
    """Sunde: buried horizontal wire, L >> depth: rho/(pi L) (ln(2L / sqrt(2 a h)) - 1)."""
    return rho / (np.pi * length_m) * (np.log(2.0 * length_m / np.sqrt(2.0 * radius_m * depth_m)) - 1.0)


# --------------------------------------------------------------------------------------
# Finite line source closed form (shared by the image series and the layered kernel)
# --------------------------------------------------------------------------------------
def _line_source_factor(obs: np.ndarray, a: np.ndarray, b: np.ndarray, rad2: np.ndarray) -> np.ndarray:
    """(N, M) values of [asinh((L - t)/d) + asinh(t/d)] / L for observation points ``obs`` and
    segments ``a -> b`` (thin-wire regularised with ``rad2`` = radius^2 per segment)."""
    ab = b - a
    length = np.linalg.norm(ab, axis=1)
    u = ab / length[:, None]
    rel = obs[:, None, :] - a[None, :, :]
    t = np.sum(rel * u[None, :, :], axis=2)
    d2 = np.sum(rel * rel, axis=2) - t * t + rad2[None, :]
    d = np.sqrt(np.maximum(d2, 1e-300))
    return (np.arcsinh((length[None, :] - t) / d) + np.arcsinh(t / d)) / length[None, :]


# --------------------------------------------------------------------------------------
# Image-series Green's function
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class ImageSoil:
    """Point- and line-source potentials by images. ``weights[n]`` and ``shifts[n]`` define the
    image orders: sources at z_s + shift (weight) and -z_s + shift (weight)."""

    rho_top: float
    weights: np.ndarray
    shifts: np.ndarray
    kind: str
    rho_bottom: float | None = None
    interface_depth_m: float | None = None

    @property
    def n_orders(self) -> int:
        return int(self.weights.size)

    @property
    def reflection_coefficient(self) -> float:
        if self.rho_bottom is None:
            return 0.0
        return (self.rho_bottom - self.rho_top) / (self.rho_bottom + self.rho_top)

    def rho_at(self, z) -> np.ndarray:
        """Top-layer resistivity (electrodes are restricted to the top layer for the image series)."""
        return np.full(np.shape(np.asarray(z, dtype=float)), self.rho_top)

    def _image_sources(self, src: np.ndarray):
        """Yield (weight, transformed source coordinates, z_sign) for every image."""
        for w, shift in zip(self.weights, self.shifts, strict=True):
            direct = src.copy()
            direct[:, 2] = src[:, 2] + shift
            yield w, direct, 1.0
            mirror = src.copy()
            mirror[:, 2] = -src[:, 2] + shift
            yield w, mirror, -1.0

    def point_potential(self, obs, src, radius_m: float = 0.0, backend: str | None = None) -> np.ndarray:
        """(N, M) potential (V per A) at ``obs`` from unit point sources at ``src``."""
        obs = np.ascontiguousarray(np.atleast_2d(np.asarray(obs, dtype=float)))
        src = np.ascontiguousarray(np.atleast_2d(np.asarray(src, dtype=float)))
        r2 = float(radius_m) ** 2
        if active_backend(backend) == "numba":
            return kernels.image_point(obs, src, r2, np.ascontiguousarray(self.weights, dtype=float), np.ascontiguousarray(self.shifts, dtype=float), float(self.rho_top))
        out = np.zeros((obs.shape[0], src.shape[0]))
        for w, s, _ in self._image_sources(src):
            d = obs[:, None, :] - s[None, :, :]
            out += w / np.sqrt(np.sum(d * d, axis=2) + r2)
        return self.rho_top / (4.0 * np.pi) * out

    def line_potential(self, obs, a, b, radius_m=0.0, backend: str | None = None) -> np.ndarray:
        """(N, M) potential (V per A) at ``obs`` from unit currents leaking uniformly from the
        straight segments ``a[j] -> b[j]`` (thin-wire regularisation with ``radius_m`` per segment)."""
        obs = np.ascontiguousarray(np.atleast_2d(np.asarray(obs, dtype=float)))
        a = np.ascontiguousarray(np.atleast_2d(np.asarray(a, dtype=float)))
        b = np.ascontiguousarray(np.atleast_2d(np.asarray(b, dtype=float)))
        rad2 = np.ascontiguousarray(np.broadcast_to(np.asarray(radius_m, dtype=float), (a.shape[0],)) ** 2)
        if active_backend(backend) == "numba":
            return kernels.image_line(obs, a, b, rad2, np.ascontiguousarray(self.weights, dtype=float), np.ascontiguousarray(self.shifts, dtype=float), float(self.rho_top))
        out = np.zeros((obs.shape[0], a.shape[0]))
        for (w, a_img, _), (_, b_img, _) in zip(self._image_sources(a), self._image_sources(b), strict=True):
            out += w * _line_source_factor(obs, a_img, b_img, rad2)
        return self.rho_top / (4.0 * np.pi) * out


# --------------------------------------------------------------------------------------
# N-layer Green's function by digital-filter Hankel transforms
# --------------------------------------------------------------------------------------
def _gauss01(n: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


@dataclass(frozen=True, eq=False)
class LayeredSoil:
    """N-layer earth: DC potential by digital-filter Hankel transforms, sources and observations in
    any layer (the Sommerfeld path of design 4.4(b)). Depths are positive downwards internally.

    Numerical controls (module defaults, documented in docs/grounding.md): ``n_src_gauss`` Gauss
    points per piece of a source segment, ``near_factor`` and ``max_pieces`` of the adaptive
    subdivision (``source_pieces``; ``near_factor = 0`` keeps the single rule everywhere),
    ``hankel`` and ``hankel_near`` the filters of far and near pairs with the switch at
    ``near_filter_ratio`` remainder floors (0 keeps ``hankel`` everywhere)."""

    rho: np.ndarray
    thickness: np.ndarray
    hankel: HankelFilter
    n_src_gauss: int = N_SRC_GAUSS
    near_factor: float = NEAR_FACTOR
    max_pieces: int = MAX_PIECES
    hankel_near: HankelFilter = field(default_factory=lambda: load_filter(NEAR_FILTER))
    near_filter_ratio: float = NEAR_FILTER_RATIO
    pair_chunk: int = 40_000
    kind: str = "layered"
    interfaces: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        rho = np.asarray(self.rho, dtype=float)
        th = np.asarray(self.thickness, dtype=float)
        if rho.ndim != 1 or th.shape != (rho.size - 1,):
            raise ValueError("LayeredSoil needs N resistivities and N-1 thicknesses")
        if np.any(rho <= 0.0) or np.any(th <= 0.0):
            raise ValueError("resistivities and thicknesses must be > 0")
        if self.n_src_gauss < 1 or self.max_pieces < 1 or self.near_factor < 0.0 or self.near_filter_ratio < 0.0:
            raise ValueError("n_src_gauss and max_pieces must be >= 1, near_factor and near_filter_ratio >= 0")
        object.__setattr__(self, "rho", rho)
        object.__setattr__(self, "thickness", th)
        object.__setattr__(self, "interfaces", np.cumsum(th))
        object.__setattr__(self, "_compiled_args", None)

    # ----- descriptive properties shared with ImageSoil -----
    @property
    def n_layers(self) -> int:
        return int(self.rho.size)

    @property
    def rho_top(self) -> float:
        return float(self.rho[0])

    @property
    def rho_bottom(self) -> float:
        return float(self.rho[-1])

    @property
    def interface_depth_m(self) -> float | None:
        return float(self.interfaces[0]) if self.interfaces.size else None

    @property
    def n_orders(self) -> int:
        return int(self.hankel.n)

    def layer_of(self, z) -> np.ndarray:
        """0-based layer index of points with vertical coordinate ``z`` (<= 0 below grade)."""
        depth = -np.asarray(z, dtype=float)
        return np.searchsorted(self.interfaces, depth, side="right")

    def rho_at(self, z) -> np.ndarray:
        return self.rho[self.layer_of(z)]

    def _top(self, k: int) -> float:
        return 0.0 if k == 0 else float(self.interfaces[k - 1])

    def _bottom(self, k: int) -> float:
        return float(self.interfaces[k]) if k < self.n_layers - 1 else np.inf

    @property
    def _r_loc(self) -> np.ndarray:
        return (self.rho[1:] - self.rho[:-1]) / (self.rho[1:] + self.rho[:-1])

    # ----- closed-form images and the smoothness floor of the remainder -----
    def _closed_form_terms(self, o: int, s: int) -> list[tuple[float, float | None]]:
        """(weight on 1/(4 pi R), reflecting plane depth or None for the direct term) of every ray
        path with at most one reflection from a source in layer ``s`` to a point in layer ``o``:
        the direct or transmitted term, one reflection at the air or at an interface above both
        layers, one reflection at an interface below both layers, each with the transmission
        factors of the interfaces crossed (module docstring). ``n + 1 - |o - s|`` terms."""
        n = self.n_layers
        rho = self.rho
        r = self._r_loc
        lo, hi = min(o, s), max(o, s)
        w = float(rho[s])
        for k in range(lo, hi):  # transmission through the interfaces between the two layers
            w *= (1.0 + r[k]) if o > s else (1.0 - r[k])
        terms: list[tuple[float, float | None]] = [(w, None)]
        for j in range(-1, lo):  # reflector above both points: air (j = -1) or interface j
            plane = 0.0 if j < 0 else float(self.interfaces[j])
            w = float(rho[s]) * (1.0 if j < 0 else -float(r[j]))
            for k in range(j + 1, s):  # up from the source
                w *= 1.0 - r[k]
            for k in range(j + 1, o):  # down to the observation point
                w *= 1.0 + r[k]
            terms.append((w, plane))
        for j in range(hi, n - 1):  # reflector below both points: interface j
            w = float(rho[s]) * float(r[j])
            for k in range(s, j):  # down from the source
                w *= 1.0 + r[k]
            for k in range(o, j):  # up to the observation point
                w *= 1.0 - r[k]
            terms.append((w, float(self.interfaces[j])))
        return terms

    def remainder_floors(self) -> np.ndarray:
        """(n, n) lower bounds, per (observation layer, source layer), of the vertical distance from
        any observation point to the nearest image left in the remainder. Every remaining path
        reflects at least twice, and between two consecutive reflections it crosses at least one
        layer of finite thickness in full: a layer between ``min(o, s)`` and ``max(o, s)`` once
        (bound ``h_k``), a layer outside that span twice, since the path must enter it and come
        back (bound ``2 h_k``; a source and a point in the second layer under a thin first layer
        see the path air, first interface, air at ``4 h_1``, which a bound by the span alone
        would miss). The bottom half-space has no lower reflector and never bounds."""
        n = self.n_layers
        h = self.thickness  # finite layers 0 .. n-2
        out = np.empty((n, n))
        for o in range(n):
            for s in range(n):
                lo, hi = min(o, s), max(o, s)
                inside = h[lo : min(hi, n - 2) + 1]
                outside = np.concatenate([h[:lo], h[hi + 1 : n - 1]])
                cands = [np.min(inside)] if inside.size else []
                if outside.size:
                    cands.append(2.0 * float(np.min(outside)))
                out[o, s] = float(min(cands)) if cands else np.inf
        return out

    def _compiled_tables(self) -> tuple:
        """Layer-stack, closed-form and quadrature tables shared by the numpy and compiled paths
        (built once): rho, local reflection coefficients, layer tops and bottoms, thicknesses,
        the closed-form terms per layer pair (count, weight on 1/(4 pi R), plane depth or NaN,
        weight divided by rho_s for the lambda-domain subtraction) and the remainder floors."""
        if self._compiled_args is None:
            n = self.n_layers
            top = np.array([self._top(k) for k in range(n)])
            bot = np.array([self._bottom(k) for k in range(n)])
            cf_n = np.zeros((n, n), dtype=np.int64)
            cf_w = np.zeros((n, n, n + 1))
            cf_wk = np.zeros((n, n, n + 1))
            cf_plane = np.full((n, n, n + 1), np.nan)
            for o in range(n):
                for s in range(n):
                    terms = self._closed_form_terms(o, s)
                    cf_n[o, s] = len(terms)
                    for q, (wgt, plane) in enumerate(terms):
                        cf_w[o, s, q] = wgt
                        cf_wk[o, s, q] = wgt / self.rho[s]
                        if plane is not None:
                            cf_plane[o, s, q] = plane
            args = (np.ascontiguousarray(self.rho), np.ascontiguousarray(self._r_loc), top, bot, np.ascontiguousarray(self.thickness), cf_n, cf_w, cf_plane, cf_wk, self.remainder_floors())
            object.__setattr__(self, "_compiled_args", args)
        return self._compiled_args

    # ----- Hankel-domain kernel -----
    def _reflections(self, lam: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        """Generalised reflection coefficients ``rd[k]``, ``ru[k]`` and the layer factors
        ``e2[k] = exp(-2 lambda h_k)`` (k = 0 .. n-2) at the abscissae ``lam``."""
        n = self.n_layers
        r_loc = self._r_loc
        e2 = [np.exp(-2.0 * lam * h) for h in self.thickness]  # e2[k] = exp(-2 lam h_k), k = 0..n-2
        rd: list[np.ndarray] = [None] * n  # type: ignore[list-item]
        rd[n - 1] = np.zeros_like(lam)
        for k in range(n - 2, -1, -1):
            nxt = rd[k + 1] * e2[k + 1] if k + 1 <= n - 2 else np.zeros_like(lam)
            rd[k] = (r_loc[k] + nxt) / (1.0 + r_loc[k] * nxt)
        ru: list[np.ndarray] = [None] * n  # type: ignore[list-item]
        ru[0] = np.ones_like(lam)
        for k in range(1, n):
            prev = ru[k - 1] * e2[k - 1]
            ru[k] = (-r_loc[k - 1] + prev) / (1.0 - r_loc[k - 1] * prev)
        return rd, ru, e2

    def _full_kernel(self, lam: np.ndarray, zo: np.ndarray, zs: np.ndarray, o: int, s: int) -> np.ndarray:
        """Complete Hankel-domain potential (per rho_s/(4 pi)), direct term included. ``zo``,
        ``zs``: depths, shape (n, 1); ``lam``: (n, nf)."""
        n = self.n_layers
        rd, ru, _e2 = self._reflections(lam)

        def ex(x):
            return np.exp(-lam * x)

        if o == s:
            t, b = self._top(s), self._bottom(s)
            rt, rb = ru[s], rd[s]
            direct = ex(np.abs(zo - zs))
            if s == n - 1:
                return direct + rt * ex(zo + zs - 2.0 * t)
            h = b - t
            den = 1.0 - rt * rb * np.exp(-2.0 * lam * h)
            return direct + (rt * ex(zo + zs - 2.0 * t) + rb * ex(2.0 * b - zo - zs) + rt * rb * (ex(2.0 * h - zo + zs) + ex(2.0 * h + zo - zs))) / den
        if o > s:
            t, b = self._top(s), self._bottom(s)
            h = b - t
            rt, rb = ru[s], rd[s]
            down = (ex(b - zs) + rt * ex(b + zs - 2.0 * t)) / (1.0 - rt * rb * np.exp(-2.0 * lam * h))
            for k in range(s + 1, o + 1):
                hk = self._bottom(k) - self._top(k)
                e2k = np.exp(-2.0 * lam * hk) if k < n - 1 else 0.0
                amp = down * (1.0 + rd[k - 1]) / (1.0 + rd[k] * e2k)
                if k == o:
                    tk = self._top(k)
                    fld = amp * ex(zo - tk)
                    if k < n - 1:
                        fld = fld + amp * rd[k] * ex(2.0 * self._bottom(k) - tk - zo)
                    return fld
                down = amp * np.exp(-lam * hk)
        # o < s: carry the upgoing amplitude through the layers above the source
        t, b = self._top(s), self._bottom(s)
        rt, rb = ru[s], rd[s]
        if s == n - 1:
            up = ex(zs - t)
        else:
            h = b - t
            up = (ex(zs - t) + rb * ex(2.0 * b - zs - t)) / (1.0 - rt * rb * np.exp(-2.0 * lam * h))
        for k in range(s - 1, o - 1, -1):
            tk, bk = self._top(k), self._bottom(k)
            hk = bk - tk
            amp = up * (1.0 + ru[k + 1]) / (1.0 + ru[k] * np.exp(-2.0 * lam * hk))
            if k == o:
                return amp * (ex(bk - zo) + ru[k] * ex(zo + bk - 2.0 * tk))
            up = amp * np.exp(-lam * hk)
        raise RuntimeError("unreachable")  # pragma: no cover

    def _secondary_kernel(self, lam: np.ndarray, zo: np.ndarray, zs: np.ndarray, o: int, s: int) -> np.ndarray:
        """Hankel-domain remainder (per rho_s/(4 pi)): the full kernel minus the lambda-domain
        image of every closed-form term, ``w/rho_s e^{-lambda d}`` with ``d = |zo - zs|`` for the
        direct term and ``|zo + zs - 2p|`` for the reflection about the plane ``p``.

        For a same-layer pair the direct term cancels exactly and the images at the layer's own
        top and bottom planes are removed symbolically, ``(rt - rt_inf) e_t + (rb - rb_inf) e_b``
        with the asymptotic coefficients ``rt_inf`` (1 at the air, else ``-r_{s-1}``) and
        ``rb_inf = r_s``; the bracket's exponentials come from ``e_t = e^{-lambda (zo + zs - 2t)}``,
        ``D = e^{-lambda |zo - zs|}`` and ``e2_s = e^{-2 lambda h}`` through the exact identities
        ``e_b = e2_s / e_t``, ``e^{-lambda (2h - |zo - zs|)} = e2_s / D`` and
        ``e^{-lambda (2h + |zo - zs|)} = e2_s D`` (direct exponentials when the divisor is below
        ``kernels.EXP_RATIO_FLOOR`` = 1e-290: a subnormal divisor carries a few significant bits
        and the quotient of two subnormals is off by up to tens of percent while ``e_b`` itself
        may be O(1) for points near the bottom of a layer much thicker than the one below it);
        only the transmitted closed-form terms (planes other than the pair's own) are subtracted
        as explicit exponentials. Cross-layer pairs subtract every term from the full kernel.
        The compiled ``kernels._sec_lambda`` repeats this arithmetic in the same order."""
        n = self.n_layers
        _rho, rloc, _top, _bot, _thick, cf_n, _cf_w, cf_plane, cf_wk, _floors = self._compiled_tables()
        if o != s:
            sec = self._full_kernel(lam, zo, zs, o, s)
            for q in range(int(cf_n[o, s])):
                plane = cf_plane[o, s, q]
                dist = np.abs(zo - zs) if np.isnan(plane) else np.abs(zo + zs - 2.0 * plane)
                sec = sec - cf_wk[o, s, q] * np.exp(-lam * dist)
            return sec
        rd, ru, e2 = self._reflections(lam)
        t, b = self._top(s), self._bottom(s)
        rt, rb = ru[s], rd[s]
        rt_inf = 1.0 if s == 0 else -float(rloc[s - 1])
        e_t = np.exp(-lam * (zo + zs - 2.0 * t))
        if s == n - 1:
            sec = (rt - rt_inf) * e_t
        else:
            rb_inf = float(rloc[s])
            h = b - t
            dz = np.abs(zo - zs)
            e2s = e2[s]
            d_ = np.exp(-lam * dz)
            ok_t = e_t > kernels.EXP_RATIO_FLOOR
            ok_d = d_ > kernels.EXP_RATIO_FLOOR
            e_b = np.where(ok_t, e2s / np.where(ok_t, e_t, 1.0), np.exp(-lam * (2.0 * b - zo - zs)))
            e_near = np.where(ok_d, e2s / np.where(ok_d, d_, 1.0), np.exp(-lam * (2.0 * h - dz)))
            e_far = e2s * d_
            den = 1.0 - rt * rb * e2s
            sec = (rt * e_t + rb * e_b + rt * rb * (e_near + e_far)) / den - rt_inf * e_t - rb_inf * e_b
        for q in range(int(cf_n[o, s])):
            plane = cf_plane[o, s, q]
            if np.isnan(plane) or plane == t or plane == b:
                continue
            sec = sec - cf_wk[o, s, q] * np.exp(-lam * np.abs(zo + zs - 2.0 * plane))
        return sec

    def _filter_pair_args(self) -> tuple:
        """Filter tables of the remainder in the order the compiled kernels take them: far base
        and weights, near base and weights, remainder floors, clamp ratio, near-filter ratio."""
        return (self.hankel.base, self.hankel.weights["j0"], self.hankel_near.base, self.hankel_near.weights["j0"], self._compiled_tables()[9], R_CLAMP_RATIO, float(self.near_filter_ratio))

    def _secondary_pairs(self, r: np.ndarray, zo: np.ndarray, zs: np.ndarray, lo: np.ndarray, ls: np.ndarray) -> np.ndarray:
        """Remainder potential per unit current for flattened pairs (r > 0, depths positive).
        With ``scale`` the larger of the remainder floor and the vertical separation ``|zo - zs|``
        (the filters' errors relative to the potential grow with that scale over ``r``): ``r``
        clamped at ``R_CLAMP_RATIO`` scales, the near filter below ``near_filter_ratio`` scales,
        the far filter beyond (the compiled ``kernels._secondary`` repeats this)."""
        out = np.zeros(r.shape[0])
        floors = self._compiled_tables()[9]
        for o in np.unique(lo):
            for s in np.unique(ls):
                mask = np.flatnonzero((lo == o) & (ls == s))
                if mask.size == 0:
                    continue
                scale = np.maximum(float(floors[int(o), int(s)]), np.abs(zo[mask] - zs[mask]))
                r_all = np.maximum(r[mask], R_CLAMP_RATIO * scale)
                near = r_all < self.near_filter_ratio * scale
                for hf, sel in ((self.hankel_near, near), (self.hankel, ~near)):
                    base, w = hf.base, hf.weights["j0"]
                    for k0 in range(0, int(sel.sum()), self.pair_chunk):
                        idx = mask[sel][k0 : k0 + self.pair_chunk]
                        rr = r_all[sel][k0 : k0 + self.pair_chunk]
                        lam = base[None, :] / rr[:, None]
                        sec = self._secondary_kernel(lam, zo[idx][:, None], zs[idx][:, None], int(o), int(s))
                        out[idx] = (sec @ w) / rr * (self.rho[int(s)] / (4.0 * np.pi))
        return out

    # ----- adaptive source quadrature -----
    def source_pieces(self, obs, a, b) -> np.ndarray:
        """(N, M) number of equal pieces the remainder's source quadrature cuts segment ``j`` into
        for observation point ``i``: ``min(max_pieces, ceil(near_factor L / D))`` with
        ``D = sqrt(d_h^2 + max(h_floor, d_z)^2)``, ``d_h`` the horizontal distance from the point
        to the segment's plan projection, ``d_z`` the vertical distance to the segment's depth
        range and ``h_floor`` the remainder floor of the layer pair. ``D`` is a lower bound of the
        distance to the nearest remainder image, so each piece sees that image at least
        ``near_factor`` piece lengths away. One piece (the plain rule) beyond ``near_factor``
        segment lengths."""
        obs = np.atleast_2d(np.asarray(obs, dtype=float))
        a = np.atleast_2d(np.asarray(a, dtype=float))
        b = np.atleast_2d(np.asarray(b, dtype=float))
        lo = self.layer_of(obs[:, 2])
        ls = self.layer_of(0.5 * (a[:, 2] + b[:, 2]))
        return self._pieces_numpy(obs, a, b, lo, ls, self.remainder_floors())

    def _pieces_numpy(self, obs, a, b, lo, ls, floors) -> np.ndarray:
        """The piece counts of ``source_pieces`` in the arithmetic order of ``kernels._pieces``."""
        d = b - a
        dx, dy = d[:, 0], d[:, 1]
        length = np.sqrt(dx * dx + dy * dy + d[:, 2] * d[:, 2])
        hxy = dx * dx + dy * dy
        ex = obs[:, None, 0] - a[None, :, 0]
        ey = obs[:, None, 1] - a[None, :, 1]
        t = (ex * dx[None, :] + ey * dy[None, :]) / np.where(hxy > 0.0, hxy, 1.0)[None, :]
        t = np.minimum(np.maximum(t, 0.0), 1.0)
        qx = ex - t * dx[None, :]
        qy = ey - t * dy[None, :]
        dh2 = qx * qx + qy * qy
        z_lo = np.minimum(a[:, 2], b[:, 2])[None, :]
        z_hi = np.maximum(a[:, 2], b[:, 2])[None, :]
        pz = obs[:, 2][:, None]
        dz = np.maximum(np.maximum(z_lo - pz, pz - z_hi), 0.0)
        c = np.maximum(floors[lo[:, None], ls[None, :]], dz)
        m = np.ceil((self.near_factor * length[None, :]) / np.sqrt(dh2 + c * c))
        return np.clip(m, 1, self.max_pieces).astype(np.int64)

    def check_segments(self, a: np.ndarray, b: np.ndarray) -> None:
        """Refuse a segment with a layer interface more than ``INTERFACE_TOL_M`` inside its depth
        range: the kernels assume one layer per segment, and ``mom.segment_electrodes`` with
        ``split_depths`` cuts edges by the same rule in metres, so the solver never refuses its own
        segmentation (a residual straddle below the tolerance is physically indistinguishable)."""
        d_lo = np.minimum(-a[:, 2], -b[:, 2])
        d_hi = np.maximum(-a[:, 2], -b[:, 2])
        inside = (self.interfaces[None, :] > d_lo[:, None] + INTERFACE_TOL_M) & (self.interfaces[None, :] < d_hi[:, None] - INTERFACE_TOL_M)
        if np.any(inside):
            j, k = np.argwhere(inside)[0]
            raise ValueError(f"segment {j} (depths {d_lo[j]:.4g} to {d_hi[j]:.4g} m) crosses the layer interface at {self.interfaces[k]:.4g} m: split conductors at the interfaces before evaluating the layered kernel (segment_electrodes(split_depths=...))")

    # ----- potentials -----
    @staticmethod
    def _reflect(points: np.ndarray, plane_depth: float | None) -> np.ndarray:
        if plane_depth is None:
            return points
        out = points.copy()
        out[:, 2] = -2.0 * plane_depth - points[:, 2]
        return out

    def point_potential(self, obs, src, radius_m: float = 0.0, backend: str | None = None) -> np.ndarray:
        """(N, M) potential (V per A) at ``obs`` from unit point sources at ``src``."""
        obs = np.ascontiguousarray(np.atleast_2d(np.asarray(obs, dtype=float)))
        src = np.ascontiguousarray(np.atleast_2d(np.asarray(src, dtype=float)))
        no, ns = obs.shape[0], src.shape[0]
        r2 = float(radius_m) ** 2
        lo = self.layer_of(obs[:, 2])
        ls = self.layer_of(src[:, 2])
        tables = self._compiled_tables()
        if active_backend(backend) == "numba":
            return kernels.layered_point(obs, src, r2, lo.astype(np.int64), ls.astype(np.int64), *tables[:9], *self._filter_pair_args())
        d = obs[:, None, :] - src[None, :, :]
        hxy = d[:, :, 0] * d[:, :, 0] + d[:, :, 1] * d[:, :, 1]
        lo_b = np.broadcast_to(lo[:, None], (no, ns))
        ls_b = np.broadcast_to(ls[None, :], (no, ns))
        zo = np.broadcast_to(-obs[:, 2][:, None], (no, ns))
        zs = np.broadcast_to(-src[:, 2][None, :], (no, ns))
        r = np.maximum(np.sqrt(hxy + r2), R_FLOOR)
        out = self._secondary_pairs(r.ravel(), zo.ravel(), zs.ravel(), lo_b.ravel(), ls_b.ravel()).reshape(no, ns)
        for o in np.unique(lo):
            for s_ in np.unique(ls):
                mask = (lo_b == o) & (ls_b == s_)
                for wgt, plane in self._closed_form_terms(int(o), int(s_)):
                    img = self._reflect(src, plane)
                    dd = obs[:, None, :] - img[None, :, :]
                    out += np.where(mask, wgt / (4.0 * np.pi) / np.sqrt(np.sum(dd * dd, axis=2) + r2), 0.0)
        return out

    def line_potential(self, obs, a, b, radius_m=0.0, backend: str | None = None) -> np.ndarray:
        """(N, M) potential (V per A) at ``obs`` from unit currents leaking uniformly from the
        straight segments ``a[j] -> b[j]``; every segment must lie within one layer
        (``check_segments``)."""
        obs = np.ascontiguousarray(np.atleast_2d(np.asarray(obs, dtype=float)))
        a = np.ascontiguousarray(np.atleast_2d(np.asarray(a, dtype=float)))
        b = np.ascontiguousarray(np.atleast_2d(np.asarray(b, dtype=float)))
        no, ns = obs.shape[0], a.shape[0]
        radius = np.ascontiguousarray(np.broadcast_to(np.asarray(radius_m, dtype=float), (ns,)))
        rad2 = radius**2
        self.check_segments(a, b)
        ls = self.layer_of(0.5 * (a[:, 2] + b[:, 2]))
        lo = self.layer_of(obs[:, 2])
        tables = self._compiled_tables()
        xi, wq = _gauss01(self.n_src_gauss)
        if active_backend(backend) == "numba":
            return kernels.layered_line(obs, a, b, rad2, lo.astype(np.int64), ls.astype(np.int64), *tables, float(self.near_factor), int(self.max_pieces), xi, wq, *self._filter_pair_args())
        lo_b = np.broadcast_to(lo[:, None], (no, ns))
        ls_b = np.broadcast_to(ls[None, :], (no, ns))
        out = np.zeros((no, ns))
        for o in np.unique(lo):
            for s_ in np.unique(ls):
                mask = (lo_b == o) & (ls_b == s_)
                for wgt, plane in self._closed_form_terms(int(o), int(s_)):
                    out += np.where(mask, wgt / (4.0 * np.pi) * _line_source_factor(obs, self._reflect(a, plane), self._reflect(b, plane), rad2), 0.0)
        pieces = self._pieces_numpy(obs, a, b, lo, ls, tables[9])
        zo_b = np.broadcast_to(-obs[:, 2][:, None], (no, ns))
        for m in np.unique(pieces):
            sel = pieces == m
            idx = np.flatnonzero(sel)
            for k in range(int(m)):
                for x, w in zip(xi, wq, strict=True):
                    tt = (k + x) / m
                    src = a + tt * (b - a)
                    ex = obs[:, None, 0] - src[None, :, 0]
                    ey = obs[:, None, 1] - src[None, :, 1]
                    r = np.maximum(np.sqrt(ex * ex + ey * ey + rad2[None, :]), R_FLOOR)
                    zs_b = np.broadcast_to(-src[:, 2][None, :], (no, ns))
                    wgt = w / m
                    out.ravel()[idx] += wgt * self._secondary_pairs(r.ravel()[idx], zo_b.ravel()[idx], zs_b.ravel()[idx], lo_b.ravel()[idx], ls_b.ravel()[idx])
        return out

    @classmethod
    def from_model(cls, model: SoilModel, filter_name: str = LAYERED_FILTER, n_src_gauss: int = N_SRC_GAUSS, near_factor: float = NEAR_FACTOR, max_pieces: int = MAX_PIECES) -> LayeredSoil:
        return cls(np.asarray(model.rho, dtype=float), np.asarray(model.thickness, dtype=float), load_filter(filter_name), n_src_gauss, near_factor, max_pieces)


def from_soil_model(model: SoilModel, tol: float = 1e-9, max_terms: int = 200_000, layered: bool = False) -> ImageSoil | LayeredSoil:
    """Image series for uniform and two-layer soils (electrodes in the top layer); the digital-filter
    N-layer kernel for three or more layers, when ``layered`` is requested (electrodes reaching
    below the two-layer interface) or when the image series would run beyond order ``max_terms``
    (|K| close to 1)."""
    if model.n_layers >= 3 or (layered and model.n_layers == 2):
        return LayeredSoil.from_model(model)
    if model.n_layers == 1:
        return ImageSoil(float(model.rho[0]), np.array([1.0]), np.array([0.0]), "uniform")
    rho1, rho2 = (float(x) for x in model.rho)
    h = float(model.thickness[0])
    k = (rho2 - rho1) / (rho2 + rho1)
    if k == 0.0:
        return ImageSoil(rho1, np.array([1.0]), np.array([0.0]), "two_layer", rho2, h)
    # K^N / (1 - |K|) < tol / 100 (images sit at >= 2Nh, so this is conservative for r <~ 100 h)
    n_terms = int(np.ceil(np.log(tol * (1.0 - abs(k)) / 100.0) / np.log(abs(k))))
    n_terms = max(n_terms, 2)
    if n_terms > max_terms:
        return LayeredSoil.from_model(model)
    orders = np.arange(-n_terms, n_terms + 1)
    weights = np.abs(k) ** np.abs(orders) * np.sign(k) ** np.abs(orders)
    shifts = 2.0 * orders * h
    return ImageSoil(rho1, weights.astype(float), shifts.astype(float), "two_layer", rho2, h)
