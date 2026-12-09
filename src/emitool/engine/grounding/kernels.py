"""Compiled kernels (numba, ``fast`` extra) for the grounding Green's functions of ``greens.py``.

Every function here is a transliteration of the numpy path in ``greens.py`` into explicit loops
that numba compiles once per machine (``cache=True`` writes the machine code next to this
module) and runs in parallel over the observation points. The arithmetic is kept in the same
order as the numpy expressions, so the results agree with the reference path to roundoff
(tests require 1e-10 relative; see ``tests/unit/test_greens_fast.py``). The numpy path is the
reference and the fallback when numba is not installed: ``AVAILABLE`` is False then and
``greens`` never calls into this module.

Kernels
-------
``image_point`` / ``image_line``   two-layer (and uniform) image series, point and finite line sources
``layered_point`` / ``layered_line`` N-layer digital-filter kernel with every path of at most one
                                     reflection in closed form and the remainder's adaptive
                                     source quadrature (``greens.LayeredSoil``)
``layered_line_grade``               the same line sources seen from grade (z = 0), smooth remainder
                                     from the table of ``surface.GradeTable`` by cubic interpolation
``grade_table_values``               fills that table (remainder at grade on the r and depth nodes)
"""

from __future__ import annotations

import math

import numpy as np

try:  # pragma: no cover - exercised through the tests that need numba
    import numba

    AVAILABLE = True
except ImportError:  # pragma: no cover
    numba = None
    AVAILABLE = False

FOUR_PI = 4.0 * math.pi
EXP_RATIO_FLOOR = 1e-290  # below this a divisor exponential is subnormal (few significant bits): the ratio-of-exponentials identities of the same-layer remainder fall back to direct exponentials


def _jit(**kw):
    if not AVAILABLE:  # pragma: no cover

        def deco(f):
            return f

        return deco
    return numba.njit(cache=True, fastmath=False, **kw)


if AVAILABLE:
    prange = numba.prange
else:  # pragma: no cover
    prange = range


# --------------------------------------------------------------------------------------
# Shared scalar pieces
# --------------------------------------------------------------------------------------
@_jit(inline="always")
def _line_factor(px, py, pz, ax, ay, az, dx, dy, dz, length, rad2):
    """[asinh((L - t)/d) + asinh(t/d)] / L for one observation point and one segment a -> a + d
    (the numpy ``_line_source_factor`` element by element)."""
    ux = dx / length
    uy = dy / length
    uz = dz / length
    rx = px - ax
    ry = py - ay
    rz = pz - az
    t = rx * ux + ry * uy + rz * uz
    d2 = (rx * rx + ry * ry + rz * rz) - t * t + rad2
    d = math.sqrt(max(d2, 1e-300))
    return (math.asinh((length - t) / d) + math.asinh(t / d)) / length


# --------------------------------------------------------------------------------------
# Image series
# --------------------------------------------------------------------------------------
@_jit(parallel=True)
def image_point(obs, src, r2, weights, shifts, rho_top):
    """(N, M) potential per unit current at ``obs`` from unit point sources ``src`` through the
    image orders (sources at z_s + shift and -z_s + shift with the same weight)."""
    n = obs.shape[0]
    m = src.shape[0]
    k = weights.shape[0]
    out = np.empty((n, m))
    scale = rho_top / FOUR_PI
    for i in prange(n):
        px = obs[i, 0]
        py = obs[i, 1]
        pz = obs[i, 2]
        for j in range(m):
            dx = px - src[j, 0]
            dy = py - src[j, 1]
            hxy = dx * dx + dy * dy
            acc = 0.0
            for q in range(k):
                w = weights[q]
                sh = shifts[q]
                dz = pz - (src[j, 2] + sh)
                acc += w / math.sqrt(hxy + dz * dz + r2)
                dz = pz - (-src[j, 2] + sh)
                acc += w / math.sqrt(hxy + dz * dz + r2)
            out[i, j] = scale * acc
    return out


@_jit(parallel=True)
def image_line(obs, a, b, rad2, weights, shifts, rho_top):
    """(N, M) potential per unit current at ``obs`` from uniformly leaking segments a -> b through
    the image orders (every image of a segment is again a straight segment)."""
    n = obs.shape[0]
    m = a.shape[0]
    k = weights.shape[0]
    out = np.empty((n, m))
    scale = rho_top / FOUR_PI
    for i in prange(n):
        px = obs[i, 0]
        py = obs[i, 1]
        pz = obs[i, 2]
        for j in range(m):
            ax = a[j, 0]
            ay = a[j, 1]
            az = a[j, 2]
            dx = b[j, 0] - ax
            dy = b[j, 1] - ay
            dz = b[j, 2] - az
            length = math.sqrt(dx * dx + dy * dy + dz * dz)
            acc = 0.0
            for q in range(k):
                w = weights[q]
                sh = shifts[q]
                acc += w * _line_factor(px, py, pz, ax, ay, az + sh, dx, dy, dz, length, rad2[j])
                acc += w * _line_factor(px, py, pz, ax, ay, -az + sh, dx, dy, -dz, length, rad2[j])
            out[i, j] = scale * acc
    return out




# --------------------------------------------------------------------------------------
# N-layer digital-filter kernel
# --------------------------------------------------------------------------------------
@_jit()
def _full_lambda(lam, zo, zs, o, s, n, rho, rloc, top, bot, thick, rd, ru, e2):
    """Complete Hankel-domain kernel for one abscissa, direct term included
    (``LayeredSoil._full_kernel``)."""
    for k in range(n - 1):
        e2[k] = math.exp(-2.0 * lam * thick[k])
    rd[n - 1] = 0.0
    for k in range(n - 2, -1, -1):
        nxt = rd[k + 1] * e2[k + 1] if k + 1 <= n - 2 else 0.0
        rd[k] = (rloc[k] + nxt) / (1.0 + rloc[k] * nxt)
    ru[0] = 1.0
    for k in range(1, n):
        prev = ru[k - 1] * e2[k - 1]
        ru[k] = (-rloc[k - 1] + prev) / (1.0 - rloc[k - 1] * prev)

    if o == s:
        t = top[s]
        bb = bot[s]
        rt = ru[s]
        rb = rd[s]
        direct = math.exp(-lam * abs(zo - zs))
        if s == n - 1:
            return direct + rt * math.exp(-lam * (zo + zs - 2.0 * t))
        h = bb - t
        den = 1.0 - rt * rb * math.exp(-2.0 * lam * h)
        return direct + (rt * math.exp(-lam * (zo + zs - 2.0 * t)) + rb * math.exp(-lam * (2.0 * bb - zo - zs)) + rt * rb * (math.exp(-lam * (2.0 * h - zo + zs)) + math.exp(-lam * (2.0 * h + zo - zs)))) / den

    if o > s:
        t = top[s]
        bb = bot[s]
        h = bb - t
        rt = ru[s]
        rb = rd[s]
        down = (math.exp(-lam * (bb - zs)) + rt * math.exp(-lam * (bb + zs - 2.0 * t))) / (1.0 - rt * rb * math.exp(-2.0 * lam * h))
        for k in range(s + 1, o + 1):
            hk = bot[k] - top[k]
            e2k = math.exp(-2.0 * lam * hk) if k < n - 1 else 0.0
            amp = down * (1.0 + rd[k - 1]) / (1.0 + rd[k] * e2k)
            if k == o:
                tk = top[k]
                fld = amp * math.exp(-lam * (zo - tk))
                if k < n - 1:
                    fld = fld + amp * rd[k] * math.exp(-lam * (2.0 * bot[k] - tk - zo))
                return fld
            down = amp * math.exp(-lam * hk)
    # o < s
    t = top[s]
    bb = bot[s]
    rt = ru[s]
    rb = rd[s]
    if s == n - 1:
        up = math.exp(-lam * (zs - t))
    else:
        h = bb - t
        up = (math.exp(-lam * (zs - t)) + rb * math.exp(-lam * (2.0 * bb - zs - t))) / (1.0 - rt * rb * math.exp(-2.0 * lam * h))
    for k in range(s - 1, o - 1, -1):
        tk = top[k]
        bk = bot[k]
        hk = bk - tk
        amp = up * (1.0 + ru[k + 1]) / (1.0 + ru[k] * math.exp(-2.0 * lam * hk))
        if k == o:
            return amp * (math.exp(-lam * (bk - zo)) + ru[k] * math.exp(-lam * (zo + bk - 2.0 * tk)))
        up = amp * math.exp(-lam * hk)
    return 0.0  # unreachable


@_jit()
def _sec_lambda(lam, zo, zs, o, s, n, rho, rloc, top, bot, thick, cf_n, cf_wk, cf_plane, rd, ru, e2):
    """Hankel-domain remainder for one abscissa (``LayeredSoil._secondary_kernel``, same
    arithmetic): cross-layer pairs as the full kernel minus every closed-form term; same-layer
    pairs with the direct term cancelled, the own top and bottom images removed symbolically,
    the bracket from two exponentials and ``e2[s]`` by exact identities, and only the
    transmitted terms as explicit exponentials."""
    if o != s:
        sec = _full_lambda(lam, zo, zs, o, s, n, rho, rloc, top, bot, thick, rd, ru, e2)
        for q in range(cf_n[o, s]):
            plane = cf_plane[o, s, q]
            dist = abs(zo - zs) if math.isnan(plane) else abs(zo + zs - 2.0 * plane)
            sec = sec - cf_wk[o, s, q] * math.exp(-lam * dist)
        return sec
    for k in range(n - 1):
        e2[k] = math.exp(-2.0 * lam * thick[k])
    rd[n - 1] = 0.0
    for k in range(n - 2, -1, -1):
        nxt = rd[k + 1] * e2[k + 1] if k + 1 <= n - 2 else 0.0
        rd[k] = (rloc[k] + nxt) / (1.0 + rloc[k] * nxt)
    ru[0] = 1.0
    for k in range(1, n):
        prev = ru[k - 1] * e2[k - 1]
        ru[k] = (-rloc[k - 1] + prev) / (1.0 - rloc[k - 1] * prev)
    t = top[s]
    bb = bot[s]
    rt = ru[s]
    rb = rd[s]
    rt_inf = 1.0 if s == 0 else -rloc[s - 1]
    e_t = math.exp(-lam * (zo + zs - 2.0 * t))
    if s == n - 1:
        sec = (rt - rt_inf) * e_t
    else:
        rb_inf = rloc[s]
        h = bb - t
        dz = abs(zo - zs)
        e2s = e2[s]
        d_ = math.exp(-lam * dz)
        e_b = e2s / e_t if e_t > EXP_RATIO_FLOOR else math.exp(-lam * (2.0 * bb - zo - zs))
        e_near = e2s / d_ if d_ > EXP_RATIO_FLOOR else math.exp(-lam * (2.0 * h - dz))
        e_far = e2s * d_
        den = 1.0 - rt * rb * e2s
        sec = (rt * e_t + rb * e_b + rt * rb * (e_near + e_far)) / den - rt_inf * e_t - rb_inf * e_b
    for q in range(cf_n[o, s]):
        plane = cf_plane[o, s, q]
        if math.isnan(plane) or plane == t or plane == bb:
            continue
        sec = sec - cf_wk[o, s, q] * math.exp(-lam * abs(zo + zs - 2.0 * plane))
    return sec


@_jit()
def _secondary(r, zo, zs, o, s, n, rho, rloc, top, bot, thick, cf_n, cf_wk, cf_plane, base, fw, base2, fw2, floors, clamp_ratio, near_ratio, rd, ru, e2):
    """Remainder potential per unit current for one pair: (sum_j W_j K(b_j / r)) / r * rho_s / (4 pi),
    with ``scale`` the larger of the remainder floor and the vertical separation: ``r`` clamped
    at ``clamp_ratio`` scales, the near filter ``base2`` / ``fw2`` below ``near_ratio`` scales,
    the far filter ``base`` / ``fw`` beyond (``LayeredSoil._secondary_pairs``)."""
    scale = max(floors[o, s], abs(zo - zs))
    r = max(r, clamp_ratio * scale)
    acc = 0.0
    if r < near_ratio * scale:
        for j in range(base2.shape[0]):
            acc += fw2[j] * _sec_lambda(base2[j] / r, zo, zs, o, s, n, rho, rloc, top, bot, thick, cf_n, cf_wk, cf_plane, rd, ru, e2)
    else:
        for j in range(base.shape[0]):
            acc += fw[j] * _sec_lambda(base[j] / r, zo, zs, o, s, n, rho, rloc, top, bot, thick, cf_n, cf_wk, cf_plane, rd, ru, e2)
    return acc / r * (rho[s] / FOUR_PI)


@_jit(inline="always")
def _pieces(px, py, pz, ax, ay, az, bz, dx, dy, length, floor, kappa, mmax):
    """Number of equal pieces of the source segment for one pair (``LayeredSoil._pieces_numpy``)."""
    hxy = dx * dx + dy * dy
    ex = px - ax
    ey = py - ay
    t = (ex * dx + ey * dy) / hxy if hxy > 0.0 else 0.0
    t = min(max(t, 0.0), 1.0)
    qx = ex - t * dx
    qy = ey - t * dy
    dh2 = qx * qx + qy * qy
    z_lo = min(az, bz)
    z_hi = max(az, bz)
    dz = max(max(z_lo - pz, pz - z_hi), 0.0)
    c = max(floor, dz)
    m = int(math.ceil((kappa * length) / math.sqrt(dh2 + c * c)))
    return min(max(m, 1), mmax)


@_jit(parallel=True)
def layered_point(obs, src, r2, lo, ls, rho, rloc, top, bot, thick, cf_n, cf_w, cf_plane, cf_wk, base, fw, base2, fw2, floors, clamp_ratio, near_ratio):
    """(N, M) potential per unit current at ``obs`` from unit point sources ``src`` in an N-layer
    soil (``LayeredSoil.point_potential``). ``lo`` / ``ls``: layer index per point; ``cf_*``: the
    closed-form terms per (observation layer, source layer); ``base`` / ``fw`` and ``base2`` /
    ``fw2``: far and near J0 filters, ``floors``, ``clamp_ratio`` and ``near_ratio`` as in
    ``_secondary``."""
    n_obs = obs.shape[0]
    n_src = src.shape[0]
    n = rho.shape[0]
    out = np.empty((n_obs, n_src))
    for i in prange(n_obs):
        rd = np.empty(n)
        ru = np.empty(n)
        e2 = np.empty(max(n - 1, 1))
        px = obs[i, 0]
        py = obs[i, 1]
        pz = obs[i, 2]
        o = lo[i]
        for j in range(n_src):
            s = ls[j]
            dx = px - src[j, 0]
            dy = py - src[j, 1]
            hxy = dx * dx + dy * dy
            r = max(math.sqrt(hxy + r2), 1e-9)
            val = _secondary(r, -pz, -src[j, 2], o, s, n, rho, rloc, top, bot, thick, cf_n, cf_wk, cf_plane, base, fw, base2, fw2, floors, clamp_ratio, near_ratio, rd, ru, e2)
            for q in range(cf_n[o, s]):
                plane = cf_plane[o, s, q]
                zimg = src[j, 2] if math.isnan(plane) else -2.0 * plane - src[j, 2]
                dz = pz - zimg
                val += cf_w[o, s, q] / FOUR_PI / math.sqrt(hxy + dz * dz + r2)
            out[i, j] = val
    return out


@_jit(parallel=True)
def layered_line(obs, a, b, rad2, lo, ls, rho, rloc, top, bot, thick, cf_n, cf_w, cf_plane, cf_wk, floors, kappa, mmax, xi, wq, base, fw, base2, fw2, floors2, clamp_ratio, near_ratio):
    """(N, M) potential per unit current at ``obs`` from uniformly leaking segments a -> b in an
    N-layer soil (``LayeredSoil.line_potential``): closed-form images applied to the reflected
    segments, the remainder by Gauss-Legendre points ``xi`` / ``wq`` on each of the
    ``_pieces`` equal pieces of the source segment, through the far or near filter of
    ``_secondary`` (``floors2`` is the same table as ``floors``, passed with the filter
    arguments)."""
    n_obs = obs.shape[0]
    n_seg = a.shape[0]
    n = rho.shape[0]
    n_q = xi.shape[0]
    out = np.empty((n_obs, n_seg))
    for i in prange(n_obs):
        rd = np.empty(n)
        ru = np.empty(n)
        e2 = np.empty(max(n - 1, 1))
        px = obs[i, 0]
        py = obs[i, 1]
        pz = obs[i, 2]
        o = lo[i]
        for j in range(n_seg):
            s = ls[j]
            ax = a[j, 0]
            ay = a[j, 1]
            az = a[j, 2]
            dx = b[j, 0] - ax
            dy = b[j, 1] - ay
            dz = b[j, 2] - az
            length = math.sqrt(dx * dx + dy * dy + dz * dz)
            val = 0.0
            for q in range(cf_n[o, s]):
                plane = cf_plane[o, s, q]
                if math.isnan(plane):
                    val += cf_w[o, s, q] / FOUR_PI * _line_factor(px, py, pz, ax, ay, az, dx, dy, dz, length, rad2[j])
                else:
                    val += cf_w[o, s, q] / FOUR_PI * _line_factor(px, py, pz, ax, ay, -2.0 * plane - az, dx, dy, -dz, length, rad2[j])
            m = _pieces(px, py, pz, ax, ay, az, b[j, 2], dx, dy, length, floors[o, s], kappa, mmax)
            for k in range(m):
                for q in range(n_q):
                    tt = (k + xi[q]) / m
                    sx = ax + tt * dx
                    sy = ay + tt * dy
                    sz = az + tt * dz
                    ex = px - sx
                    ey = py - sy
                    r = max(math.sqrt(ex * ex + ey * ey + rad2[j]), 1e-9)
                    wgt = wq[q] / m
                    val += wgt * _secondary(r, -pz, -sz, o, s, n, rho, rloc, top, bot, thick, cf_n, cf_wk, cf_plane, base, fw, base2, fw2, floors2, clamp_ratio, near_ratio, rd, ru, e2)
            out[i, j] = val
    return out


# --------------------------------------------------------------------------------------
# Grade-level tabulated remainder (``surface.py``)
# --------------------------------------------------------------------------------------
@_jit(parallel=True)
def grade_table_values(r_nodes, z_nodes, s, rho, rloc, top, bot, thick, cf_n, cf_wk, cf_plane, base, fw, base2, fw2, floors, clamp_ratio, near_ratio):
    """(n_r, n_z) smooth remainder S(r_i, z_l) at grade (observation layer 0, depth 0) for unit
    point sources at depth ``z_nodes[l]`` in layer ``s``: the compiled fill of
    ``surface.GradeTable.table[s]`` (the numpy reference is ``LayeredSoil._secondary_pairs``),
    with the same far and near filters as the direct path."""
    n_r = r_nodes.shape[0]
    n_zz = z_nodes.shape[0]
    n = rho.shape[0]
    out = np.empty((n_r, n_zz))
    for i in prange(n_r):
        rd = np.empty(n)
        ru = np.empty(n)
        e2 = np.empty(max(n - 1, 1))
        for ll in range(n_zz):
            out[i, ll] = _secondary(r_nodes[i], 0.0, z_nodes[ll], 0, s, n, rho, rloc, top, bot, thick, cf_n, cf_wk, cf_plane, base, fw, base2, fw2, floors, clamp_ratio, near_ratio, rd, ru, e2)
    return out


@_jit(parallel=True)
def layered_line_grade(obs, a, b, rad2, ls, cf_n, cf_w, cf_plane, floors, kappa, mmax, xi, wq, u0, du, tab, z_nodes, n_z):
    """(N, M) potential per unit current at grade-level points ``obs`` (z = 0, first layer) from
    uniformly leaking segments a -> b in an N-layer soil: the closed-form images as in
    ``layered_line`` and the smooth remainder from the table ``tab[s, i, l]`` (``surface.GradeTable``:
    ``r_i = exp(u0 + i du)``, depth nodes ``z_nodes[s, :n_z[s]]``) by cubic Lagrange interpolation
    in ln r and in depth (degree min(3, n_z - 1)) at the Gauss points of the ``_pieces`` equal
    pieces of the source segment, in the arithmetic order of the numpy path
    (``surface._grade_line_numpy``)."""
    n_obs = obs.shape[0]
    n_seg = a.shape[0]
    n_q = xi.shape[0]
    n_r = tab.shape[1]
    out = np.empty((n_obs, n_seg))
    for i in prange(n_obs):
        wu = np.empty(4)
        wz = np.empty(4)
        px = obs[i, 0]
        py = obs[i, 1]
        pz = obs[i, 2]
        for j in range(n_seg):
            s = ls[j]
            ax = a[j, 0]
            ay = a[j, 1]
            az = a[j, 2]
            dx = b[j, 0] - ax
            dy = b[j, 1] - ay
            dz = b[j, 2] - az
            length = math.sqrt(dx * dx + dy * dy + dz * dz)
            val = 0.0
            for q in range(cf_n[0, s]):
                plane = cf_plane[0, s, q]
                if math.isnan(plane):
                    val += cf_w[0, s, q] / FOUR_PI * _line_factor(px, py, pz, ax, ay, az, dx, dy, dz, length, rad2[j])
                else:
                    val += cf_w[0, s, q] / FOUR_PI * _line_factor(px, py, pz, ax, ay, -2.0 * plane - az, dx, dy, -dz, length, rad2[j])
            m_nodes = n_z[s]
            p = min(3, m_nodes - 1)
            m = _pieces(px, py, pz, ax, ay, az, b[j, 2], dx, dy, length, floors[0, s], kappa, mmax)
            for k in range(m):
                for q in range(n_q):
                    tt = (k + xi[q]) / m
                    sx = ax + tt * dx
                    sy = ay + tt * dy
                    sz = az + tt * dz
                    ex = px - sx
                    ey = py - sy
                    r = max(math.sqrt(ex * ex + ey * ey + rad2[j]), 1e-9)
                    fu = (math.log(r) - u0) / du
                    i0 = int(math.floor(fu)) - 1
                    if i0 < 0:
                        i0 = 0
                    elif i0 > n_r - 4:
                        i0 = n_r - 4
                    t = fu - i0
                    wu[0] = -(t - 1.0) * (t - 2.0) * (t - 3.0) / 6.0
                    wu[1] = t * (t - 2.0) * (t - 3.0) / 2.0
                    wu[2] = -t * (t - 1.0) * (t - 3.0) / 2.0
                    wu[3] = t * (t - 1.0) * (t - 2.0) / 6.0
                    z = -sz
                    kk = 0
                    while kk < m_nodes and z_nodes[s, kk] < z:
                        kk += 1
                    k0 = kk - 1 - p // 2
                    if k0 < 0:
                        k0 = 0
                    elif k0 > m_nodes - p - 1:
                        k0 = m_nodes - p - 1
                    for lq in range(p + 1):
                        wl = 1.0
                        for mq in range(p + 1):
                            if mq != lq:
                                wl = wl * (z - z_nodes[s, k0 + mq]) / (z_nodes[s, k0 + lq] - z_nodes[s, k0 + mq])
                        wz[lq] = wl
                    acc = 0.0
                    for ku in range(4):
                        for lq in range(p + 1):
                            acc += wu[ku] * wz[lq] * tab[s, i0 + ku, k0 + lq]
                    wgt = wq[q] / m
                    val += wgt * acc
            out[i, j] = val
    return out
