"""Two-layer closed-form reference: the Sunde (1949) image series as reproduced in IEEE Std 81.

Surface potential of a point source ``I`` at the surface of a two-layer earth (``rho1`` over
``rho2``, interface depth ``h``), with ``k = (rho2 - rho1) / (rho2 + rho1)``::

    V(r) = (I rho1 / 2 pi) [ 1/r + 2 sum_{n>=1} k^n / sqrt(r^2 + (2 n h)^2) ]

Every array response follows by superposing the four electrodes:

* Wenner (spacing a)::

      rho_a = rho1 [ 1 + 4 sum k^n ( 1/sqrt(1 + (2nh/a)^2) - 1/sqrt(4 + (2nh/a)^2) ) ]

* Schlumberger, ideal MN -> 0 (s = AB/2)::

      rho_a = rho1 [ 1 + 2 sum k^n / (1 + (2nh/s)^2)^(3/2) ]

* Finite MN or any four-electrode geometry: potential differences of ``V(r)`` times the
  geometric factor.

The terms decay like ``k^n / n^3``, so the series converges slowly as ``|k| -> 1``. It is summed
in vectorised blocks with a relative tolerance and a geometric tail bound. This module is the
primary reference for checking the digital-filter forward model; it is not the production path.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from emitool.engine.models import SoilModel, Sounding, geometric_factor


def reflection_coefficient(rho1: float, rho2: float) -> float:
    return (rho2 - rho1) / (rho2 + rho1)


def _image_sum(
    f: Callable[[np.ndarray], np.ndarray],
    k: float,
    n_points: int,
    rtol: float = 1e-12,
    max_terms: int = 4_000_000,
) -> np.ndarray:
    """sum_{n>=1} k^n f(n) with f(n) -> array (len(n), n_points), f decreasing in n."""
    total = np.zeros(n_points)
    if k == 0.0:
        return total
    absk = abs(k)
    n0, block = 1, 256
    while n0 <= max_terms:
        n = np.arange(n0, n0 + block)
        kn = np.power(k, n.astype(float))
        fn = f(n)
        contrib = (kn[:, None] * fn).sum(axis=0)
        total = total + contrib
        scale = np.maximum(np.abs(total), 1e-300)
        last = np.abs(fn[-1])
        tail = (absk ** (n0 + block)) / max(1.0 - absk, 1e-300) * last
        if np.all(np.abs(contrib) <= rtol * scale) and np.all(tail <= rtol * scale):
            return total
        n0 += block
        block = min(block * 2, 1 << 16)
    raise RuntimeError("two-layer image series did not converge (|k| too close to 1)")


def surface_potential_two_layer(r, rho1: float, rho2: float, h: float, rtol: float = 1e-12) -> np.ndarray:
    """U(r) = 2 pi V / I for a surface point source on a two-layer earth."""
    r = np.atleast_1d(np.asarray(r, dtype=float))
    k = reflection_coefficient(rho1, rho2)

    def f(n: np.ndarray) -> np.ndarray:
        return 1.0 / np.sqrt(r[None, :] ** 2 + (2.0 * n[:, None] * h) ** 2)

    return rho1 * (1.0 / r + 2.0 * _image_sum(f, k, r.size, rtol))


def wenner_two_layer(a, rho1: float, rho2: float, h: float, rtol: float = 1e-12) -> np.ndarray:
    a = np.atleast_1d(np.asarray(a, dtype=float))
    k = reflection_coefficient(rho1, rho2)

    def f(n: np.ndarray) -> np.ndarray:
        x2 = (2.0 * n[:, None] * h / a[None, :]) ** 2
        return 1.0 / np.sqrt(1.0 + x2) - 1.0 / np.sqrt(4.0 + x2)

    return rho1 * (1.0 + 4.0 * _image_sum(f, k, a.size, rtol))


def schlumberger_two_layer(s, rho1: float, rho2: float, h: float, mn=None, rtol: float = 1e-12) -> np.ndarray:
    s = np.atleast_1d(np.asarray(s, dtype=float))
    if mn is None:
        k = reflection_coefficient(rho1, rho2)

        def f(n: np.ndarray) -> np.ndarray:
            x2 = (2.0 * n[:, None] * h / s[None, :]) ** 2
            return 1.0 / (1.0 + x2) ** 1.5

        return rho1 * (1.0 + 2.0 * _image_sum(f, k, s.size, rtol))
    b = 0.5 * np.broadcast_to(np.asarray(mn, dtype=float), s.shape)
    return general_two_layer(s - b, s + b, s + b, s - b, rho1, rho2, h, rtol)


def general_two_layer(r_am, r_bm, r_an, r_bn, rho1: float, rho2: float, h: float, rtol: float = 1e-12) -> np.ndarray:
    r_am, r_bm, r_an, r_bn = (np.atleast_1d(np.asarray(x, dtype=float)) for x in (r_am, r_bm, r_an, r_bn))
    u = lambda r: surface_potential_two_layer(r, rho1, rho2, h, rtol)  # noqa: E731
    k_geo = geometric_factor(r_am, r_bm, r_an, r_bn)
    return k_geo / (2.0 * np.pi) * (u(r_am) - u(r_bm) - u(r_an) + u(r_bn))


def apparent_resistivity_two_layer(model: SoilModel, sounding: Sounding, rtol: float = 1e-12) -> np.ndarray:
    if model.n_layers != 2:
        raise ValueError("the image-series reference is for two-layer models")
    rho1, rho2 = model.rho
    h = float(model.thickness[0])
    if sounding.array == "wenner":
        return wenner_two_layer(sounding.spacing_m, rho1, rho2, h, rtol)
    if sounding.array == "schlumberger":
        return schlumberger_two_layer(sounding.spacing_m, rho1, rho2, h, sounding.mn_m, rtol)
    return general_two_layer(*sounding.electrode_distances_m, rho1, rho2, h, rtol)
