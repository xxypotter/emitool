"""Layered-earth forward model (design 4.1(b)).

The resistivity transform ``T(lambda)`` is built bottom-up with the Pekeris / Sunde recursion::

    T_N = rho_N
    T_i = ( T_{i+1} + rho_i tanh(lambda h_i) ) / ( 1 + T_{i+1} tanh(lambda h_i) / rho_i )

and the surface potential of a unit point source is ``V(r) = (I / 2 pi) int_0^inf T(lambda)
J0(lambda r) dlambda``. The half-space part is taken analytically (``T -> rho1`` as
``lambda -> inf`` and ``int J0(lambda r) dlambda = 1/r``) and only the exponentially decaying
perturbation ``T(lambda) - rho1`` goes through the digital linear filter::

    U(r) = 2 pi V / I = rho1 / r + int_0^inf (T - rho1) J0(lambda r) dlambda

    Wenner:        rho_a(a) = rho1 + 2 a [ U~(a) - U~(2a) ]
    Schlumberger:  rho_a(s) = rho1 + s^2 int_0^inf (T - rho1) lambda J1(lambda s) dlambda   (ideal MN -> 0)
    general:       rho_a = K / (2 pi) [ U(r_AM) - U(r_BM) - U(r_AN) + U(r_BN) ]

A slow ``scipy.integrate.quad`` reference path is provided for tests.
"""

from __future__ import annotations

import numpy as np

from emitool.engine.models import SoilModel, Sounding, geometric_factor
from emitool.engine.soil.filters import FilterPair


def resistivity_transform(lam, rho, thickness) -> np.ndarray:
    """T(lambda) for a layered earth; vectorised over any-shaped ``lam``."""
    lam = np.asarray(lam, dtype=float)
    rho = np.asarray(rho, dtype=float)
    thickness = np.asarray(thickness, dtype=float)
    t = np.full(lam.shape, rho[-1])
    for i in range(thickness.size - 1, -1, -1):
        th = np.tanh(lam * thickness[i])
        t = (t + rho[i] * th) / (1.0 + t * th / rho[i])
    return t


def kernel_perturbation(lam, model: SoilModel) -> np.ndarray:
    """T(lambda) - rho1: decays like exp(-2 lambda h1); zero for a uniform earth."""
    return resistivity_transform(lam, model.rho, model.thickness) - model.rho[0]


def _filters(filters: FilterPair | None) -> FilterPair:
    return filters if filters is not None else FilterPair.default()


def potential_perturbation(model: SoilModel, r, filters: FilterPair | None = None) -> np.ndarray:
    """U~(r) = int_0^inf (T - rho1) J0(lambda r) dlambda."""
    r = np.atleast_1d(np.asarray(r, dtype=float))
    if model.n_layers == 1:
        return np.zeros_like(r)
    return _filters(filters).hankel0(lambda lam: kernel_perturbation(lam, model), r)


def surface_potential_coefficient(model: SoilModel, r, filters: FilterPair | None = None) -> np.ndarray:
    """U(r) = 2 pi V / I for a unit surface point source."""
    r = np.atleast_1d(np.asarray(r, dtype=float))
    return model.rho[0] / r + potential_perturbation(model, r, filters)


def apparent_resistivity_general(model: SoilModel, r_am, r_bm, r_an, r_bn, filters: FilterPair | None = None) -> np.ndarray:
    r_am, r_bm, r_an, r_bn = (np.atleast_1d(np.asarray(x, dtype=float)) for x in (r_am, r_bm, r_an, r_bn))
    u = lambda r: surface_potential_coefficient(model, r, filters)  # noqa: E731
    k_geo = geometric_factor(r_am, r_bm, r_an, r_bn)
    return k_geo / (2.0 * np.pi) * (u(r_am) - u(r_bm) - u(r_an) + u(r_bn))


def apparent_resistivity_wenner(model: SoilModel, a, filters: FilterPair | None = None) -> np.ndarray:
    a = np.atleast_1d(np.asarray(a, dtype=float))
    if model.n_layers == 1:
        return np.full_like(a, model.rho[0])
    return model.rho[0] + 2.0 * a * (potential_perturbation(model, a, filters) - potential_perturbation(model, 2.0 * a, filters))


def apparent_resistivity_schlumberger(model: SoilModel, s, mn=None, filters: FilterPair | None = None) -> np.ndarray:
    s = np.atleast_1d(np.asarray(s, dtype=float))
    if mn is not None:
        b = 0.5 * np.broadcast_to(np.asarray(mn, dtype=float), s.shape)
        return apparent_resistivity_general(model, s - b, s + b, s + b, s - b, filters)
    if model.n_layers == 1:
        return np.full_like(s, model.rho[0])
    kern = lambda lam: kernel_perturbation(lam, model) * lam  # noqa: E731
    return model.rho[0] + s * s * _filters(filters).hankel1(kern, s)


def apparent_resistivity(model: SoilModel, sounding: Sounding, filters: FilterPair | None = None) -> np.ndarray:
    """Dispatch on the sounding's array type."""
    if sounding.array == "wenner":
        return apparent_resistivity_wenner(model, sounding.spacing_m, filters)
    if sounding.array == "schlumberger":
        return apparent_resistivity_schlumberger(model, sounding.spacing_m, sounding.mn_m, filters)
    return apparent_resistivity_general(model, *sounding.electrode_distances_m, filters)


# --------------------------------------------------------------------------------------
# Slow quadrature reference (tests only)
# --------------------------------------------------------------------------------------
def potential_perturbation_quad(model: SoilModel, r, rel_tol: float = 1e-10) -> np.ndarray:
    """U~(r) by adaptive quadrature over [0, lambda_max] where the perturbation has decayed."""
    from scipy.integrate import quad
    from scipy.special import j0

    r = np.atleast_1d(np.asarray(r, dtype=float))
    if model.n_layers == 1:
        return np.zeros_like(r)
    rho, th = model.rho, model.thickness
    rho1 = rho[0]
    lam_max = 25.0 / th[0]  # exp(-2 lam h1) < 2e-22
    out = np.empty_like(r)
    for i, ri in enumerate(r):
        f = lambda lam, ri=ri: (resistivity_transform(lam, rho, th) - rho1) * j0(lam * ri)  # noqa: E731
        # split at the first zero crossings scale to help the oscillatory tail
        val, _ = quad(f, 0.0, lam_max, limit=4000, epsabs=0.0, epsrel=rel_tol)
        out[i] = val
    return out


def apparent_resistivity_quad(model: SoilModel, sounding: Sounding) -> np.ndarray:
    r_am, r_bm, r_an, r_bn = sounding.electrode_distances_m
    if sounding.array == "schlumberger" and sounding.mn_m is None:
        # ideal Schlumberger: numerically differentiate the potential (central, relative step)
        s = sounding.spacing_m
        eps = 1e-4
        up = surface_potential_quad(model, s * (1.0 + eps))
        dn = surface_potential_quad(model, s * (1.0 - eps))
        e_field = -(up - dn) / (2.0 * eps * s)
        return s * s * e_field
    u = lambda rr: surface_potential_quad(model, rr)  # noqa: E731
    return geometric_factor(r_am, r_bm, r_an, r_bn) / (2.0 * np.pi) * (u(r_am) - u(r_bm) - u(r_an) + u(r_bn))


def surface_potential_quad(model: SoilModel, r) -> np.ndarray:
    r = np.atleast_1d(np.asarray(r, dtype=float))
    return model.rho[0] / r + potential_perturbation_quad(model, r)
