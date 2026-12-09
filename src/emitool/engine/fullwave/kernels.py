"""Retarded thin-wire kernels for the full-wave grounding solve (Phase 9c).

Medium. A homogeneous earth of resistivity rho (sigma = 1 / rho) and relative permittivity
eps_r, or free space. With the e^{j omega t} convention the complex wavenumber is::

    k^2 = omega^2 mu0 (eps - j sigma / omega) = omega^2 mu0 eps - j omega mu0 sigma,   Im k <= 0

so that the retarded Green's function g(R) = e^{-j k R} / (4 pi R) decays with distance. In a
good conductor k = (1 - j) / delta with the skin depth delta = sqrt(2 rho / (omega mu0)); in
free space k = omega / c. The "complex wavelength" 2 pi / |k| is the length scale of the
segment-length rule of ``solve``.

Generalised circuit formulation (Grcev and Dawalibi 1990). Every
segment j carries a uniform longitudinal current I_j and leaks a uniform current I_leak,j into
the medium. The segments are series branches with the partial impedances::

    Z_ij = j omega mu0 / (4 pi) [ (t_i . t_j) N_ij + Gamma (t_i . t_j') N_ij' ] + delta_ij Z_int,i L_i

    N_ij = int_i int_j e^{-j k R} / R dl dl',   R = sqrt(|r - r'|^2 + a^2)   (thin-wire kernel)

and the leakage drives the scalar potential through the potential coefficients::

    P_ij = 1 / (4 pi (sigma + j omega eps)) < int_j e^{-j k R} / R dl' / L_j >_i  + image

where < >_i is the Galerkin average over the testing segment i (as ``mom.potential_matrix``).
P follows from the Lorenz gauge in a medium of complex permittivity eps_c = eps - j sigma / omega:
the continuity equation on the wire gives the effective charge q = I_leak / (j omega) and
phi = q g / eps_c = I_leak g / (sigma + j omega eps), which is rho I_leak / (4 pi R) at low
frequency, the static kernel of the grounding engine.

Earth-air interface by the modified image theory (Takashima, Nakae and Ishibashi, IEEE Trans.
Electrical Insulation EI-15(1), 1980, and IEEE Trans. Power Apparatus and Systems PAS-100(4),
1981). For source and observation points in the earth the image across the interface carries::

    Gamma = (eps_e* - eps_0) / (eps_e* + eps_0),   eps_e* = eps_e - j sigma / omega

for the scalar potential of a charge: Gamma -> +1 at low frequency (the insulating-air image of
the static kernel) and -> (eps_r - 1) / (eps_r + 1) at high frequency. A current element images as
the mirror image of its end charges weighted by Gamma, which is +Gamma for a horizontal element
(the mirror keeps its direction) and -Gamma for a vertical one (the mirror reverses it): the
engine applies +Gamma to the mirrored segment, so t_i . t_j' with t_j' = mirror(t_j) carries the
sign rule for any orientation. This is the only consistent choice with the charge images in the
Lorenz gauge (the vector potential image and the scalar potential image of the same dipole), and
it reduces to the static kernel's air image when Gamma -> 1.

Limitation of the vector-potential image. The +Gamma image of
a horizontal current element is the limit of the exact half-space solution for length scales large
against the skin depth: the spectral image coefficient of the horizontal vector potential across an
interface with the same mu0 on both sides is the TE reflection coefficient (u1 - u0) / (u1 + u0),
u = sqrt(lambda^2 + gamma^2), which tends to +1 for lambda << |k_earth| and to 0 for lambda >>
|k_earth| (Sommerfeld half-space theory; Wait, Electromagnetic Waves in Stratified Media). At
electrode dimensions small against the skin depth the exact solution therefore carries no
vector-potential image, which is what the complex-depth (Deri) image of the quasi-static
``mom.partial_inductance_matrix`` reproduces (its image sits about sqrt(2) delta away and
contributes little). The modified image theory is kept as the full-wave model; its consequence is
that the inductance of horizontal elements is over-estimated against ``freq_grounding`` while the
electrode is small against the skin depth, by about (ln(l / h) - 1) / (ln(2 l / a) - 1) for a wire
of length l and radius a at depth h (the ratio of the uniform-current mutual Neumann integral with
the mirror at distance 2 h to the self integral, Grover's straight-filament formulas): 1.34 for the
20 m, 5 mm, 0.5 m deep wire, measured 1.37 at 60 Hz, 1.36 at 1 kHz, 1.35 at 10 kHz and 1.23 at
100 kHz, where the skin depth (16 m) is below the wire length. The resistive part agrees with
``freq_grounding`` (1e-6 at 60 Hz, 1e-4 at 1 kHz) and a vertical rod's reactance within 1.5 % at
1 kHz (its image is collinear and adjacent). The low-frequency agreement with the quasi-static
solve stated below therefore holds for the resistance, the potentials and the currents, and for
vertical elements, not for the reactance of horizontal elements (``tests/unit/test_fullwave.py``,
the horizontal-wire reactance acceptance test states the expected ratio).

Static subtraction. The singular 1 / R part of every kernel has the closed forms the grounding
engine already uses: the finite line-source potential ``greens._line_source_factor`` (inner
integral in closed form, Gauss points along the testing segment) for the potential coefficients
and, times L_i L_j, for the Neumann integrals of distinct segments (the Gauss product rule of the
quasi-static engine loses about 2 % on adjacent segments, where 1 / R peaks at the shared end),
and ``mom.neumann_direct_self`` for the exact direct self term. The smooth remainder
(e^{-j k R} - 1) / R is integrated by the Gauss product rule over both segments, once per
frequency for P and Z together (``matrices``).
The static Galerkin estimate is symmetrised, 1/2 (G + G^T), so that P is symmetric to roundoff
(reciprocity); on configurations with an exchange symmetry (collinear equal segments, equal
perpendicular pieces) the two estimates coincide and P equals ``mom.potential_matrix`` bit for
bit, elsewhere the two differ by the outer quadrature error of the quasi-static scheme. The
thin-wire distance of a pair is regularised with a^2 = (a_i^2 + a_j^2) / 2 so that mixed radii keep
the symmetry.

Lorenz-gauge term. Expanding e^{-j k R} / R = 1 / R - j k + O(k^2 R), the potential coefficients
carry the uniform first-order term -j k (1 + Gamma) / (4 pi sigma_c), which shifts every node
potential by that amount times the total injected current and leaves the currents unchanged. It
is the only first-order difference between the Lorenz-gauge scalar potential of the full-wave
model at the feed (the harmonic impedance as Grcev and Dawalibi 1990 define it, V / I with V the
scalar potential of the feed point computed from the leakage currents in the Lorenz gauge) and the
static potential of the quasi-static grounding engine; for a 10 m rod in 100 ohm m soil at 60 Hz
it is -(1 + j) 0.0245 ohm, 2e-3 of the resistance. ``Medium.gauge_offset_ohm`` returns it and
every solution reports it; the expansion holds only while |k| R is small over the electrode and
its images, so ``solve`` reports the static reference only below a stated bound on |k| D.

Conductors at grade. A horizontal segment at z = 0 is its own mirror image: its image self term
gets the same exact-minus-Gauss correction as the direct self term (potential factor and Neumann
integral), so that a wire at grade carries no systematic error in its image diagonal (the Gauss
average of the log end-point behaviour sits 0.5 % high on a 0.5 m piece of a 5 mm wire).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from emitool.engine.grounding import greens, mom
from emitool.engine.impedance import internal as internal_z
from emitool.engine.units import EPS0, MU0

C0 = 299_792_458.0  # m/s, exact
PAIR_CHUNK = 64  # observation segments per block of the pair fills (memory control)
GRADE_TOL_M = 1e-9  # a segment with both ends within this of z = 0 is its own mirror image (the burial tolerance of ``solve``)


# --------------------------------------------------------------------------------------
# Medium
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Medium:
    """Homogeneous medium: conductivity (S/m), relative permittivity, and whether the earth-air
    interface is present (images with the MIT coefficient; conductors must then be buried)."""

    sigma_s_per_m: float
    eps_r: float
    interface: bool = True

    def __post_init__(self) -> None:
        if not np.isfinite(self.sigma_s_per_m) or self.sigma_s_per_m < 0.0:
            raise ValueError("sigma_s_per_m must be finite and >= 0")
        if not np.isfinite(self.eps_r) or self.eps_r <= 0.0:
            raise ValueError("eps_r must be finite and > 0")

    @classmethod
    def earth(cls, rho_ohm_m: float, eps_r: float) -> Medium:
        if rho_ohm_m <= 0.0:
            raise ValueError("rho_ohm_m must be > 0")
        return cls(1.0 / float(rho_ohm_m), float(eps_r), True)

    @classmethod
    def free_space(cls) -> Medium:
        return cls(0.0, 1.0, False)

    @property
    def rho_ohm_m(self) -> float | None:
        return None if self.sigma_s_per_m == 0.0 else 1.0 / self.sigma_s_per_m

    @property
    def eps_f_per_m(self) -> float:
        return self.eps_r * EPS0

    def complex_conductivity(self, frequency_hz: float) -> complex:
        """sigma + j omega eps (S/m)."""
        return complex(self.sigma_s_per_m + 1j * 2.0 * np.pi * frequency_hz * self.eps_f_per_m)

    def complex_permittivity(self, frequency_hz: float) -> complex:
        """eps - j sigma / omega (F/m)."""
        omega = 2.0 * np.pi * frequency_hz
        return complex(self.eps_f_per_m - 1j * self.sigma_s_per_m / omega)

    def wavenumber(self, frequency_hz: float) -> complex:
        """k with k^2 = omega^2 mu0 eps - j omega mu0 sigma and Im k <= 0 (1/m)."""
        omega = 2.0 * np.pi * frequency_hz
        k = complex(np.sqrt(omega**2 * MU0 * self.eps_f_per_m - 1j * omega * MU0 * self.sigma_s_per_m))
        return -k if k.imag > 0.0 else k

    def skin_depth_m(self, frequency_hz: float) -> float:
        k = self.wavenumber(frequency_hz)
        return float("inf") if k.imag == 0.0 else -1.0 / k.imag

    def wavelength_m(self, frequency_hz: float) -> float:
        """The complex wavelength 2 pi / |k|: the wavelength in free space, 2 pi delta / sqrt(2) in a
        good conductor."""
        return 2.0 * np.pi / abs(self.wavenumber(frequency_hz))

    def mit_coefficient(self, frequency_hz: float) -> complex:
        """Modified image theory coefficient Gamma = (eps_e* - eps_0) / (eps_e* + eps_0); 0 without
        an interface."""
        if not self.interface:
            return 0.0 + 0.0j
        eps_c = self.complex_permittivity(frequency_hz)
        return (eps_c - EPS0) / (eps_c + EPS0)

    def gauge_offset_ohm(self, frequency_hz: float) -> complex:
        """Uniform first-order Lorenz-gauge term of the potential coefficients,
        -j k (1 + Gamma) / (4 pi sigma_c) (ohm per ampere of total injected current)."""
        return -1j * self.wavenumber(frequency_hz) * (1.0 + self.mit_coefficient(frequency_hz)) / (4.0 * np.pi * self.complex_conductivity(frequency_hz))

    def summary(self) -> dict:
        return {"rho_ohm_m": self.rho_ohm_m, "sigma_s_per_m": self.sigma_s_per_m, "eps_r": self.eps_r, "interface": self.interface}


# --------------------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------------------
def mirror(points: np.ndarray) -> np.ndarray:
    """Mirror image across the earth surface z = 0 (z -> -z); works on points and directions."""
    out = np.array(points, dtype=float, copy=True)
    out[..., 2] = -out[..., 2]
    return out


def vector_image_sign(directions: np.ndarray) -> np.ndarray:
    """t . mirror(t) = tx^2 + ty^2 - tz^2: +1 for a horizontal element, -1 for a vertical one."""
    t = np.atleast_2d(np.asarray(directions, dtype=float))
    return t[:, 0] ** 2 + t[:, 1] ** 2 - t[:, 2] ** 2


def dynamic_green(k: complex, r) -> np.ndarray:
    """(e^{-j k R} - 1) / R: the smooth remainder once the static 1 / R is taken out
    (``expm1`` keeps it accurate at small k R, where it tends to -j k)."""
    r = np.asarray(r, dtype=float)
    return np.expm1(-1j * k * r) / r


def _gauss01(n: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def _pair_distances(pts_obs: np.ndarray, pts_src: np.ndarray, rad2: np.ndarray) -> np.ndarray:
    """(c, M, q, q) thin-wire distances between the Gauss points of observation segments
    ``pts_obs`` (c, q, 3) and source segments ``pts_src`` (M, q, 3), regularised with ``rad2``
    (c, M)."""
    d = pts_obs[:, None, :, None, :] - pts_src[None, :, None, :, :]
    return np.sqrt(np.sum(d * d, axis=-1) + rad2[:, :, None, None])


def _pair_fill(pts_obs: np.ndarray, pts_src: np.ndarray, rad2: np.ndarray, w2: np.ndarray, func, dtype, chunk: int = PAIR_CHUNK) -> np.ndarray:
    """sum_{q, q'} w_q w_q' func(R) over the Gauss points of every (observation, source) pair."""
    n, m = pts_obs.shape[0], pts_src.shape[0]
    out = np.empty((n, m), dtype=dtype)
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        r = _pair_distances(pts_obs[i0:i1], pts_src, rad2[i0:i1])
        out[i0:i1] = np.einsum("kl,cjkl->cj", w2, func(r))
    return out


def neumann_integral(a_obs, b_obs, a_src, b_src, radius_obs, k: complex, n_gauss: int = 4, radius_src=None) -> np.ndarray:
    """(N, M) double line integrals int int e^{-j k R} dl dl' / R between the segments
    ``a_obs -> b_obs`` and ``a_src -> b_src`` by the Gauss product rule, the static part and the
    smooth remainder added (no closed-form self term: use ``StaticParts`` for a segmentation)."""
    a_obs, b_obs, a_src, b_src = (np.atleast_2d(np.asarray(v, dtype=float)) for v in (a_obs, b_obs, a_src, b_src))
    r_obs = np.broadcast_to(np.asarray(radius_obs, dtype=float), (a_obs.shape[0],))
    r_src = r_obs if radius_src is None else np.broadcast_to(np.asarray(radius_src, dtype=float), (a_src.shape[0],))
    rad2 = 0.5 * (r_obs[:, None] ** 2 + r_src[None, :] ** 2)
    xi, w = _gauss01(n_gauss)
    pts_obs = a_obs[:, None, :] + xi[None, :, None] * (b_obs - a_obs)[:, None, :]
    pts_src = a_src[:, None, :] + xi[None, :, None] * (b_src - a_src)[:, None, :]
    w2 = w[:, None] * w[None, :]
    length = np.linalg.norm(b_obs - a_obs, axis=1)[:, None] * np.linalg.norm(b_src - a_src, axis=1)[None, :]
    static = _pair_fill(pts_obs, pts_src, rad2, w2, lambda r: 1.0 / r, float)
    dyn = _pair_fill(pts_obs, pts_src, rad2, w2, lambda r: dynamic_green(k, r), complex)
    return (static + dyn) * length


# --------------------------------------------------------------------------------------
# Frequency-independent parts of a segmentation
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class StaticParts:
    """Static (k -> 0) kernels of a segmentation, built once per sweep.

    ``g_direct`` / ``g_image``: Galerkin potential factors (1/m) per unit leakage current of the
    source segment and its mirror, symmetrised, the exact direct self term on the diagonal (times
    rho / (4 pi) they are ``mom.potential_matrix`` for a uniform soil). ``n_direct`` / ``n_image``:
    Neumann integrals int int dl dl' / R (m) with the direct self term in closed form, and the
    image self term of a horizontal segment at grade (its own mirror) in the same closed form.
    """

    n_gauss: int
    xi: np.ndarray
    w: np.ndarray
    pts: np.ndarray  # (N, q, 3) Gauss points along every segment
    pts_mirror: np.ndarray
    rad2_pair: np.ndarray  # (N, N) symmetric thin-wire regularisation (a_i^2 + a_j^2) / 2
    length_pair: np.ndarray  # (N, N) L_i L_j
    g_direct: np.ndarray
    g_image: np.ndarray
    n_direct: np.ndarray
    n_image: np.ndarray

    @property
    def n(self) -> int:
        return int(self.pts.shape[0])

    @property
    def w2(self) -> np.ndarray:
        return self.w[:, None] * self.w[None, :]

    @classmethod
    def build(cls, seg: mom.Segmentation, n_gauss: int = 4) -> StaticParts:
        xi, w = _gauss01(n_gauss)
        a, b = seg.a, seg.b
        pts = a[:, None, :] + xi[None, :, None] * (b - a)[:, None, :]
        pts_mirror = mirror(pts)
        rad2 = seg.radius**2
        rad2_pair = 0.5 * (rad2[:, None] + rad2[None, :])
        length = seg.length
        length_pair = length[:, None] * length[None, :]
        # Galerkin potential factors: closed-form inner integral (source radius, as mom), Gauss outer
        obs = pts.reshape(-1, 3)
        g_direct = np.tensordot(w, greens._line_source_factor(obs, a, b, rad2).reshape(seg.n, n_gauss, seg.n), axes=(0, 1))
        g_image = np.tensordot(w, greens._line_source_factor(obs, mirror(a), mirror(b), rad2).reshape(seg.n, n_gauss, seg.n), axes=(0, 1))
        t = xi[None, :] * length[:, None]
        direct_gauss = (np.arcsinh((length[:, None] - t) / seg.radius[:, None]) + np.arcsinh(t / seg.radius[:, None])) @ w / length
        direct_exact = (2.0 / length**2) * (length * np.arcsinh(length / seg.radius) - np.sqrt(length**2 + seg.radius**2) + seg.radius)
        diag = np.arange(seg.n)
        g_direct[diag, diag] += direct_exact - direct_gauss
        # a horizontal segment at grade is its own mirror image: the same exact self term
        at_grade = (np.abs(a[:, 2]) <= GRADE_TOL_M) & (np.abs(b[:, 2]) <= GRADE_TOL_M)
        g_image[diag[at_grade], diag[at_grade]] += (direct_exact - direct_gauss)[at_grade]
        g_direct = 0.5 * (g_direct + g_direct.T)
        g_image = 0.5 * (g_image + g_image.T)
        # Neumann integrals int int dl dl' / R = L_i L_j times the Galerkin factors: the inner
        # integral in closed form (the product rule of the quasi-static engine loses 1e-2 on
        # adjacent segments, where 1 / R peaks at the shared end), the direct self term exact
        n_self = mom.neumann_direct_self(length, seg.radius)
        n_direct = g_direct * length_pair
        n_direct[diag, diag] = n_self
        n_image = g_image * length_pair
        n_image[diag[at_grade], diag[at_grade]] = n_self[at_grade]
        return cls(n_gauss, xi, w, pts, pts_mirror, rad2_pair, length_pair, g_direct, g_image, n_direct, n_image)

    def dynamic(self, k: complex, mirrored: bool) -> np.ndarray:
        """(N, N) int int (e^{-j k R} - 1) / R dl dl' for the direct or the mirrored source segments."""
        src = self.pts_mirror if mirrored else self.pts
        return _pair_fill(self.pts, src, self.rad2_pair, self.w2, lambda r: dynamic_green(k, r), complex) * self.length_pair


def _static_for(seg: mom.Segmentation, n_gauss: int, static: StaticParts | None) -> StaticParts:
    if static is None:
        return StaticParts.build(seg, n_gauss)
    if static.n != seg.n or static.n_gauss != n_gauss:
        raise ValueError("StaticParts do not match the segmentation or the Gauss order")
    return static


# --------------------------------------------------------------------------------------
# Matrices
# --------------------------------------------------------------------------------------
def _dynamic_pair(st: StaticParts, medium: Medium, frequency_hz: float) -> tuple[np.ndarray, np.ndarray | None]:
    """The two dynamic double integrals of one frequency (direct, mirrored or ``None`` without an
    interface); the same integrals enter P (per L_i L_j) and Z (times t_i . t_j)."""
    k = medium.wavenumber(frequency_hz)
    return st.dynamic(k, False), st.dynamic(k, True) if medium.interface else None


def _potential_from(st: StaticParts, medium: Medium, frequency_hz: float, dyn: tuple[np.ndarray, np.ndarray | None]) -> np.ndarray:
    out = st.g_direct + dyn[0] / st.length_pair
    if medium.interface:
        out = out + medium.mit_coefficient(frequency_hz) * (st.g_image + dyn[1] / st.length_pair)
    return out / (4.0 * np.pi * medium.complex_conductivity(frequency_hz))


def _impedance_parts_from(seg: mom.Segmentation, st: StaticParts, medium: Medium, frequency_hz: float, dyn: tuple[np.ndarray, np.ndarray | None]) -> dict[str, np.ndarray]:
    scale = 1j * 2.0 * np.pi * frequency_hz * MU0 / (4.0 * np.pi)
    u = seg.direction
    direct = scale * (u @ u.T) * (st.n_direct + dyn[0])
    if medium.interface:
        image = scale * medium.mit_coefficient(frequency_hz) * (u @ mirror(u).T) * (st.n_image + dyn[1])
    else:
        image = np.zeros_like(direct)
    return {"direct": direct, "image": image}


def potential_matrix(seg: mom.Segmentation, medium: Medium, frequency_hz: float, n_gauss: int = 4, static: StaticParts | None = None) -> np.ndarray:
    """(N, N) complex potential coefficients: Galerkin-averaged scalar potential of segment i per
    unit leakage current of segment j, direct plus MIT image, Lorenz gauge (module docstring)."""
    st = _static_for(seg, n_gauss, static)
    return _potential_from(st, medium, frequency_hz, _dynamic_pair(st, medium, frequency_hz))


def impedance_parts(seg: mom.Segmentation, medium: Medium, frequency_hz: float, n_gauss: int = 4, static: StaticParts | None = None) -> dict[str, np.ndarray]:
    """``{"direct", "image"}`` parts of the partial impedance matrix (ohm, no internal impedance):
    j omega mu0 / (4 pi) (t_i . t_j) N_ij and j omega mu0 / (4 pi) Gamma (t_i . t_j') N_ij'."""
    st = _static_for(seg, n_gauss, static)
    return _impedance_parts_from(seg, st, medium, frequency_hz, _dynamic_pair(st, medium, frequency_hz))


def matrices(seg: mom.Segmentation, electrodes: list[mom.Electrode], medium: Medium, frequency_hz: float, n_gauss: int = 4, static: StaticParts | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``(P, Z)`` of one frequency with the dynamic double integrals evaluated once for both
    (the solver's fill; ``potential_matrix`` and ``impedance_matrix`` give the same matrices)."""
    st = _static_for(seg, n_gauss, static)
    dyn = _dynamic_pair(st, medium, frequency_hz)
    parts = _impedance_parts_from(seg, st, medium, frequency_hz, dyn)
    z = parts["direct"] + parts["image"]
    z[np.arange(seg.n), np.arange(seg.n)] += internal_impedances(seg, electrodes, frequency_hz)
    return _potential_from(st, medium, frequency_hz, dyn), z


def internal_impedances(seg: mom.Segmentation, electrodes: list[mom.Electrode], frequency_hz: float) -> np.ndarray:
    """Internal impedance of every segment (ohm): Bessel solid round conductor; an electrode
    without ``sigma_s_per_m`` is a lossless wire (antenna checks; the case file always gives
    the conductor material)."""
    z_int = np.zeros(seg.n, dtype=complex)
    for k, e_idx in enumerate(seg.electrode):
        e = electrodes[e_idx]
        if e.sigma_s_per_m is None:
            continue
        z_int[k] = internal_z.solid_round(seg.radius[k], e.sigma_s_per_m, e.mu_r, frequency_hz) * seg.length[k]
    return z_int


def impedance_matrix(seg: mom.Segmentation, electrodes: list[mom.Electrode], medium: Medium, frequency_hz: float, n_gauss: int = 4, static: StaticParts | None = None) -> np.ndarray:
    """(N, N) complex series impedance matrix: partial self and mutual impedances with the MIT
    image plus the internal impedance on the diagonal."""
    parts = impedance_parts(seg, medium, frequency_hz, n_gauss, static)
    z = parts["direct"] + parts["image"]
    z[np.arange(seg.n), np.arange(seg.n)] += internal_impedances(seg, electrodes, frequency_hz)
    return z


def potential_rows(points, seg: mom.Segmentation, medium: Medium, frequency_hz: float, n_gauss: int = 4, chunk: int = 512) -> np.ndarray:
    """(M, N) scalar potential at ``points`` per unit leakage current of every segment, through the
    same kernel as the potential matrix (closed-form static line source plus the smooth
    remainder by Gauss points along the source, direct plus MIT image)."""
    pts = np.atleast_2d(np.asarray(points, dtype=float))
    k = medium.wavenumber(frequency_hz)
    gamma = medium.mit_coefficient(frequency_hz) if medium.interface else 0.0
    xi, w = _gauss01(n_gauss)
    a, b = seg.a, seg.b
    rad2 = seg.radius**2
    src = a[:, None, :] + xi[None, :, None] * (b - a)[:, None, :]  # (N, q, 3)
    sources = [(1.0, a, b, src)]
    if medium.interface:
        sources.append((gamma, mirror(a), mirror(b), mirror(src)))
    out = np.zeros((pts.shape[0], seg.n), dtype=complex)
    for p0 in range(0, pts.shape[0], chunk):
        blk = pts[p0 : p0 + chunk]
        for weight, aa, bb, ss in sources:
            if weight == 0.0:
                continue
            static = greens._line_source_factor(blk, aa, bb, rad2)
            d = blk[:, None, None, :] - ss[None, :, :, :]
            r = np.sqrt(np.sum(d * d, axis=-1) + rad2[None, :, None])
            dyn = np.tensordot(dynamic_green(k, r), w, axes=(2, 0))
            out[p0 : p0 + chunk] += weight * (static + dyn)
    return out / (4.0 * np.pi * medium.complex_conductivity(frequency_hz))
