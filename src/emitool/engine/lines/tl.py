"""Source-augmented transmission-line two-port (design 4.3.4).

Telegrapher's equations with a distributed series EMF ``E`` (V/m), current ``I`` in +x::

    dV/dx = -Z I + E,     dI/dx = -Y V

Solution on a uniform segment of length l (gamma = sqrt(ZY), Z0 = Z / gamma)::

    V(x) = A e^{-gamma x} + B e^{gamma x},   I(x) = E/Z + (A e^{-gamma x} - B e^{gamma x}) / Z0

Chain (ABCD) form with V1, I1 at x = 0 and V2, I2 at x = l::

    V1 = cosh(gl) V2 + Z0 sinh(gl) I2 - (E/gamma) sinh(gl)
    I1 = sinh(gl)/Z0 V2 + cosh(gl) I2 + (E/Z)(1 - cosh(gl))

Nodal (pi) form, currents entering the segment from its two nodes [I1, -I2]::

    [I1; -I2] = [[coth(gl)/Z0, -1/(Z0 sinh(gl))], [-1/(Z0 sinh(gl)), coth(gl)/Z0]] [V1; V2] + [E/Z; -E/Z]

so in a global assembly ``Y V = J`` the distributed EMF appears as Norton injections ``-E/Z`` at the
start node and ``+E/Z`` at the end node, independent of segment length (re-derived here and checked
against the ABCD form in the tests).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from emitool.engine.lines.pul import propagation


@dataclass(frozen=True)
class Segment:
    """Uniform segment: length, p.u.l. series impedance, shunt admittance, driving field."""

    length_m: float
    z_ohm_per_m: complex
    y_s_per_m: complex
    e_v_per_m: complex = 0j
    start_m: float = 0.0
    label: str = ""

    def __post_init__(self) -> None:
        if self.length_m <= 0.0:
            raise ValueError("segment length must be > 0")

    @property
    def gamma(self) -> complex:
        return propagation(self.z_ohm_per_m, self.y_s_per_m)[0]

    @property
    def z0(self) -> complex:
        return propagation(self.z_ohm_per_m, self.y_s_per_m)[1]

    @property
    def end_m(self) -> float:
        return self.start_m + self.length_m

    def split(self, n: int) -> list[Segment]:
        """n equal sub-segments carrying the same E (exact for a uniform segment)."""
        sub = self.length_m / n
        return [
            Segment(sub, self.z_ohm_per_m, self.y_s_per_m, self.e_v_per_m, self.start_m + k * sub, self.label)
            for k in range(n)
        ]


def abcd(seg: Segment) -> tuple[complex, complex, complex, complex, complex, complex]:
    """(A, B, C, D, sv, si): V1 = A V2 + B I2 + sv,  I1 = C V2 + D I2 + si."""
    gamma, z0 = propagation(seg.z_ohm_per_m, seg.y_s_per_m)
    gl = gamma * seg.length_m
    ch, sh = np.cosh(gl), np.sinh(gl)
    sv = -(seg.e_v_per_m / gamma) * sh
    si = (seg.e_v_per_m / seg.z_ohm_per_m) * (1.0 - ch)
    return complex(ch), complex(z0 * sh), complex(sh / z0), complex(ch), complex(sv), complex(si)


def pi_stamp(seg: Segment) -> tuple[np.ndarray, np.ndarray]:
    """2x2 nodal admittance block and the Norton injection vector [-E/Z, +E/Z] into the nodes."""
    gamma, z0 = propagation(seg.z_ohm_per_m, seg.y_s_per_m)
    gl = gamma * seg.length_m
    y11 = 1.0 / (z0 * np.tanh(gl))
    y12 = -1.0 / (z0 * np.sinh(gl))
    y = np.array([[y11, y12], [y12, y11]], dtype=complex)
    j = seg.e_v_per_m / seg.z_ohm_per_m
    return y, np.array([-j, +j], dtype=complex)


def terminal_currents(seg: Segment, v1: complex, v2: complex) -> tuple[complex, complex]:
    """(I1, I2) in +x at the segment ends from the two node potentials."""
    y, _ = pi_stamp(seg)
    j = seg.e_v_per_m / seg.z_ohm_per_m
    i1 = y[0, 0] * v1 + y[0, 1] * v2 + j
    i2 = -(y[1, 0] * v1 + y[1, 1] * v2) + j
    return complex(i1), complex(i2)


def profile(seg: Segment, v1: complex, i1: complex, x) -> tuple[np.ndarray, np.ndarray]:
    """V(x), I(x) inside the segment (x measured from its start) from the start-node state."""
    gamma, z0 = propagation(seg.z_ohm_per_m, seg.y_s_per_m)
    x = np.atleast_1d(np.asarray(x, dtype=float))
    j = seg.e_v_per_m / seg.z_ohm_per_m
    a = 0.5 * (v1 + z0 * (i1 - j))
    b = 0.5 * (v1 - z0 * (i1 - j))
    em, ep = np.exp(-gamma * x), np.exp(gamma * x)
    v = a * em + b * ep
    i = j + (a * em - b * ep) / z0
    return v, i


def input_impedance(seg: Segment, termination: str) -> complex:
    gamma, z0 = propagation(seg.z_ohm_per_m, seg.y_s_per_m)
    gl = gamma * seg.length_m
    if termination == "short":
        return complex(z0 * np.tanh(gl))
    if termination == "open":
        return complex(z0 / np.tanh(gl))
    raise ValueError("termination must be 'short' or 'open'")


def uniform_open_line_potential(e: complex, gamma: complex, length_m: float, x) -> np.ndarray:
    """Closed form for a uniform exposure of length L with both ends open (I = 0):
    V(x) = (E/gamma) sinh(gamma (x - L/2)) / cosh(gamma L/2)."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    return (e / gamma) * np.sinh(gamma * (x - 0.5 * length_m)) / np.cosh(0.5 * gamma * length_m)


def uniform_open_line_current(e: complex, z: complex, gamma: complex, length_m: float, x) -> np.ndarray:
    x = np.atleast_1d(np.asarray(x, dtype=float))
    return (e / z) * (1.0 - np.cosh(gamma * (x - 0.5 * length_m)) / np.cosh(0.5 * gamma * length_m))


# --------------------------------------------------------------------------------------
# Coupled multi-conductor segment (Phase 8 part 2: pipe plus a bare mitigation ribbon)
# --------------------------------------------------------------------------------------
# Telegrapher's equations for N mutually coupled conductors with a constant driving field E (N,)::
#
#     dV/dx = -Z I + E,     dI/dx = -Y V          (Z, Y: N x N per-unit-length matrices)
#
# Particular solution V = 0, I = Z^-1 E (the Norton injection generalises to J = Z^-1 E).
# Homogeneous part by modal decomposition of Z Y = T diag(gamma_k^2) T^-1 (Wedepohl 1963; the
# multiconductor two-port of Paul, Analysis of Multiconductor Transmission Lines, ch. 4):
#
#     Gamma = T diag(gamma_k) T^-1,   Y_c = Z^-1 Gamma,
#     [I1; -I2] = [[Y_c coth(Gamma l), -Y_c csch(Gamma l)],
#                  [-Y_c csch(Gamma l), Y_c coth(Gamma l)]] [V1; V2] + [-J; +J]
#
# where f(Gamma) = T diag(f(gamma_k)) T^-1. For N = 1 this is the scalar pi stamp above.


@dataclass(frozen=True, eq=False)
class CoupledSegment:
    """Uniform segment of N coupled conductors: N x N series impedance and shunt admittance
    matrices per metre and the driving field vector (V/m). Node order of the 2N stamp:
    [start conductor 0, ..., start conductor N-1, end conductor 0, ..., end conductor N-1]."""

    length_m: float
    z_ohm_per_m: np.ndarray
    y_s_per_m: np.ndarray
    e_v_per_m: np.ndarray
    start_m: float = 0.0
    label: str = ""

    def __post_init__(self) -> None:
        z = np.atleast_2d(np.asarray(self.z_ohm_per_m, dtype=complex))
        y = np.atleast_2d(np.asarray(self.y_s_per_m, dtype=complex))
        e = np.atleast_1d(np.asarray(self.e_v_per_m, dtype=complex))
        n = z.shape[0]
        if z.shape != (n, n) or y.shape != (n, n) or e.shape != (n,):
            raise ValueError("coupled segment needs N x N Z and Y matrices and an N-vector E")
        if self.length_m <= 0.0:
            raise ValueError("segment length must be > 0")
        object.__setattr__(self, "z_ohm_per_m", z)
        object.__setattr__(self, "y_s_per_m", y)
        object.__setattr__(self, "e_v_per_m", e)

    @property
    def n(self) -> int:
        return int(self.z_ohm_per_m.shape[0])

    @property
    def end_m(self) -> float:
        return self.start_m + self.length_m

    @property
    def gamma_max_real(self) -> float:
        """Largest attenuation constant over the modes (for the subdivision rule)."""
        return float(np.max(_modes(self.z_ohm_per_m, self.y_s_per_m)[0].real))

    def split(self, n: int) -> list[CoupledSegment]:
        sub = self.length_m / n
        return [
            CoupledSegment(sub, self.z_ohm_per_m, self.y_s_per_m, self.e_v_per_m, self.start_m + k * sub, self.label)
            for k in range(n)
        ]


def _modes(z: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(gamma_k, T, T^-1) of Z Y with Re(gamma_k) >= 0."""
    w, t = np.linalg.eig(np.asarray(z, dtype=complex) @ np.asarray(y, dtype=complex))
    gamma = np.sqrt(w.astype(complex))
    gamma = np.where(gamma.real < 0.0, -gamma, gamma)
    return gamma, t, np.linalg.inv(t)


def _matrix_function(t: np.ndarray, tinv: np.ndarray, values: np.ndarray) -> np.ndarray:
    return t @ np.diag(values) @ tinv


def coupled_pi_stamp(seg: CoupledSegment) -> tuple[np.ndarray, np.ndarray]:
    """2N x 2N nodal admittance block and the Norton injections [-J, +J], J = Z^-1 E."""
    gamma, t, tinv = _modes(seg.z_ohm_per_m, seg.y_s_per_m)
    gl = gamma * seg.length_m
    y_c = np.linalg.solve(seg.z_ohm_per_m, _matrix_function(t, tinv, gamma))
    y11 = y_c @ _matrix_function(t, tinv, 1.0 / np.tanh(gl))
    y12 = -y_c @ _matrix_function(t, tinv, 1.0 / np.sinh(gl))
    y11 = 0.5 * (y11 + y11.T)  # analytically symmetric; keep the assembled system exactly so
    y12 = 0.5 * (y12 + y12.T)
    y = np.block([[y11, y12], [y12, y11]])
    j = np.linalg.solve(seg.z_ohm_per_m, seg.e_v_per_m)
    return y, np.concatenate([-j, +j])


def coupled_terminal_currents(seg: CoupledSegment, v1, v2) -> tuple[np.ndarray, np.ndarray]:
    """(I1, I2) in +x (N-vectors) at the segment ends from the two node potential vectors."""
    y, _ = coupled_pi_stamp(seg)
    n = seg.n
    j = np.linalg.solve(seg.z_ohm_per_m, seg.e_v_per_m)
    v1 = np.asarray(v1, dtype=complex)
    v2 = np.asarray(v2, dtype=complex)
    i1 = y[:n, :n] @ v1 + y[:n, n:] @ v2 + j
    i2 = -(y[n:, :n] @ v1 + y[n:, n:] @ v2) + j
    return i1, i2


def coupled_profile(seg: CoupledSegment, v1, i1, x) -> tuple[np.ndarray, np.ndarray]:
    """V(x), I(x) (shape (len(x), N)) inside the segment from the start-node state:

    V = T (a e^{-gamma x} + b e^{gamma x}),  I = J + Z^-1 T diag(gamma) (a e^{-gamma x} - b e^{gamma x})
    with a + b = T^-1 V1 and a - b = diag(1/gamma) T^-1 Z (I1 - J).
    """
    gamma, t, tinv = _modes(seg.z_ohm_per_m, seg.y_s_per_m)
    x = np.atleast_1d(np.asarray(x, dtype=float))
    j = np.linalg.solve(seg.z_ohm_per_m, seg.e_v_per_m)
    s = tinv @ np.asarray(v1, dtype=complex)
    d = (tinv @ (seg.z_ohm_per_m @ (np.asarray(i1, dtype=complex) - j))) / gamma
    a = 0.5 * (s + d)
    b = 0.5 * (s - d)
    em = np.exp(-np.outer(x, gamma))
    ep = np.exp(np.outer(x, gamma))
    vm = a[None, :] * em + b[None, :] * ep
    im = gamma[None, :] * (a[None, :] * em - b[None, :] * ep)
    v = vm @ t.T
    zinv_t = np.linalg.solve(seg.z_ohm_per_m, t)
    i = j[None, :] + im @ zinv_t.T
    return v, i
