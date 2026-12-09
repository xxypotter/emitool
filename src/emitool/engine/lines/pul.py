"""Per-unit-length pipeline parameters (design 4.3.1).

    Z = Z_int(steel, skin effect) + Z_self_earth(Carson-Clem | Deri | exact Pollaczek)
    Y = G + j omega C,  G = pi D / r_c,  C = eps0 eps_r pi D / t_c
    gamma = sqrt(Z Y) with Re(gamma) >= 0,  Z0 = Z / gamma,  leakage length = 1 / Re(gamma)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from emitool.engine.impedance import EarthModel, mutual_impedance, self_impedance
from emitool.engine.impedance import internal as internal_z
from emitool.engine.units import EPS0

InternalModel = Literal["thin_skin", "tubular"]


# --------------------------------------------------------------------------------------
# Multi-conductor line constants and bundle equivalents (Phase 5)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LineConductor:
    """One (possibly bundled) conductor of an overhead line cross-section."""

    name: str
    x_m: float
    z_m: float
    radius_m: float
    gmr_m: float
    r_ac_ohm_per_m: float | None = None
    sigma_s_per_m: float | None = None
    mu_r: float = 1.0
    kind: str = "phase"  # phase | shield | neutral
    phase: str | None = None
    bundle_n: int = 1
    bundle_spacing_m: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in ("phase", "shield", "neutral"):
            raise ValueError(f"conductor {self.name!r}: kind must be phase, shield or neutral")
        if self.bundle_n < 1 or (self.bundle_n > 1 and self.bundle_spacing_m <= 0.0):
            raise ValueError(f"conductor {self.name!r}: a bundle needs n >= 1 and a positive spacing")
        if self.r_ac_ohm_per_m is None and self.sigma_s_per_m is None:
            raise ValueError(f"conductor {self.name!r}: give r_ac_ohm_per_m or sigma_s_per_m")


@dataclass(frozen=True)
class BundleEquivalent:
    radius_m: float
    gmr_m: float
    resistance_factor: float


def bundle_equivalent(radius_m: float, gmr_m: float, n: int, spacing_m: float) -> BundleEquivalent:
    """Equivalent single conductor of n subconductors on a circle (adjacent spacing ``spacing_m``):
    GMR_b = (n GMR R^(n-1))^(1/n), r_b = (n r R^(n-1))^(1/n), R = s / (2 sin(pi/n)); resistance / n."""
    if n == 1:
        return BundleEquivalent(radius_m, gmr_m, 1.0)
    big_r = spacing_m / (2.0 * np.sin(np.pi / n))
    gmr_b = (n * gmr_m * big_r ** (n - 1)) ** (1.0 / n)
    r_b = (n * radius_m * big_r ** (n - 1)) ** (1.0 / n)
    return BundleEquivalent(float(r_b), float(gmr_b), 1.0 / n)


def _effective(c: LineConductor, frequency_hz: float) -> tuple[float, float, float]:
    """(radius, GMR, R_ac) per unit length after bundling."""
    b = bundle_equivalent(c.radius_m, c.gmr_m, c.bundle_n, c.bundle_spacing_m)
    if c.r_ac_ohm_per_m is not None:
        r_ac = float(c.r_ac_ohm_per_m)
    else:
        r_ac = float(internal_z.solid_round(c.radius_m, c.sigma_s_per_m, c.mu_r, frequency_hz).real)
    return b.radius_m, b.gmr_m, r_ac * b.resistance_factor


def series_impedance_matrix(conductors: list[LineConductor], frequency_hz: float, rho_ohm_m: float, method: EarthModel = "carson_clem") -> np.ndarray:
    """(N, N) series impedance per unit length, Ohm/m (resistance via R_ac, inductance via GMR)."""
    n = len(conductors)
    eff = [_effective(c, frequency_hz) for c in conductors]
    z = np.empty((n, n), dtype=complex)
    for i, ci in enumerate(conductors):
        r_i, gmr_i, r_ac_i = eff[i]
        z[i, i] = self_impedance(frequency_hz, rho_ohm_m, ci.z_m, r_i, method=method, z_int=complex(r_ac_i), gmr_m=gmr_i)
        for j in range(i + 1, n):
            cj = conductors[j]
            z[i, j] = z[j, i] = mutual_impedance(frequency_hz, rho_ohm_m, ci.z_m, cj.z_m, ci.x_m - cj.x_m, method)
    return z


def potential_coefficient_matrix(conductors: list[LineConductor], frequency_hz: float = 0.0) -> np.ndarray:
    """Maxwell potential coefficients with the perfect-earth image, m/F: P_ii = ln(2h/r)/(2 pi eps0),
    P_ij = ln(D'_ij / D_ij)/(2 pi eps0). Overhead conductors only (z > 0)."""
    n = len(conductors)
    p = np.empty((n, n))
    for i, ci in enumerate(conductors):
        if ci.z_m <= 0.0:
            raise NotImplementedError("capacitance of buried conductors needs a cable model (not in scope)")
        r_i = _effective(ci, frequency_hz)[0]
        p[i, i] = np.log(2.0 * ci.z_m / r_i)
        for j in range(i + 1, n):
            cj = conductors[j]
            d = np.hypot(ci.x_m - cj.x_m, ci.z_m - cj.z_m)
            d_img = np.hypot(ci.x_m - cj.x_m, ci.z_m + cj.z_m)
            p[i, j] = p[j, i] = np.log(d_img / d)
    return p / (2.0 * np.pi * EPS0)


def kron_reduce(matrix: np.ndarray, keep: list[int], eliminate: list[int]) -> np.ndarray:
    """M_kk - M_ke M_ee^-1 M_ek (grounded / zero-voltage elimination of the ``eliminate`` rows)."""
    if not eliminate:
        return matrix[np.ix_(keep, keep)]
    m_kk = matrix[np.ix_(keep, keep)]
    m_ke = matrix[np.ix_(keep, eliminate)]
    m_ee = matrix[np.ix_(eliminate, eliminate)]
    m_ek = matrix[np.ix_(eliminate, keep)]
    return m_kk - m_ke @ np.linalg.solve(m_ee, m_ek)


def sequence_matrix() -> np.ndarray:
    a = np.exp(2j * np.pi / 3.0)
    return np.array([[1.0, 1.0, 1.0], [1.0, a * a, a], [1.0, a, a * a]], dtype=complex)


def sequence_components(m3: np.ndarray) -> tuple[complex, complex, complex]:
    """Diagonal of A^-1 M A (zero, positive, negative); off-diagonal coupling of untransposed
    lines is dropped here and available from the full transform."""
    amat = sequence_matrix()
    m012 = np.linalg.inv(amat) @ np.asarray(m3, dtype=complex) @ amat
    return complex(m012[0, 0]), complex(m012[1, 1]), complex(m012[2, 2])


@dataclass(frozen=True, eq=False)
class LineConstants:
    conductors: tuple[LineConductor, ...]
    frequency_hz: float
    rho_ohm_m: float
    method: str
    z_ohm_per_m: np.ndarray
    p_m_per_f: np.ndarray
    phase_idx: tuple[int, ...]
    shield_idx: tuple[int, ...]

    @property
    def c_f_per_m(self) -> np.ndarray:
        return np.linalg.inv(self.p_m_per_f)

    @property
    def z_phase_ohm_per_m(self) -> np.ndarray:
        return kron_reduce(self.z_ohm_per_m, list(self.phase_idx), list(self.shield_idx))

    @property
    def p_phase_m_per_f(self) -> np.ndarray:
        return kron_reduce(self.p_m_per_f, list(self.phase_idx), list(self.shield_idx))

    @property
    def c_phase_f_per_m(self) -> np.ndarray:
        return np.linalg.inv(self.p_phase_m_per_f)

    @property
    def y_phase_s_per_m(self) -> np.ndarray:
        return 1j * 2.0 * np.pi * self.frequency_hz * self.c_phase_f_per_m

    @property
    def shield_current_factors(self) -> np.ndarray:
        """I_shield = F @ I_phase for grounded shields: F = -Z_ss^-1 Z_sp (n_shield x n_phase)."""
        if not self.shield_idx:
            return np.zeros((0, len(self.phase_idx)), dtype=complex)
        z = self.z_ohm_per_m
        z_ss = z[np.ix_(self.shield_idx, self.shield_idx)]
        z_sp = z[np.ix_(self.shield_idx, self.phase_idx)]
        return -np.linalg.solve(z_ss, z_sp)

    def _three_phase(self, m: np.ndarray) -> np.ndarray:
        if len(self.phase_idx) != 3:
            raise ValueError("sequence quantities need exactly three phase conductors")
        labels = [self.conductors[i].phase for i in self.phase_idx]
        if all(lab in ("A", "B", "C") for lab in labels) and len(set(labels)) == 3:
            order = [labels.index(lab) for lab in ("A", "B", "C")]
            return m[np.ix_(order, order)]
        return m

    @property
    def sequence_impedances_ohm_per_m(self) -> tuple[complex, complex, complex]:
        return sequence_components(self._three_phase(self.z_phase_ohm_per_m))

    @property
    def sequence_capacitances_f_per_m(self) -> tuple[float, float, float]:
        c0, c1, c2 = sequence_components(self._three_phase(self.c_phase_f_per_m))
        return float(c0.real), float(c1.real), float(c2.real)

    def summary(self) -> dict:
        out = {
            "frequency_hz": self.frequency_hz,
            "rho_ohm_m": self.rho_ohm_m,
            "method": self.method,
            "n_conductors": len(self.conductors),
            "n_phase": len(self.phase_idx),
            "n_shield": len(self.shield_idx),
            "z_phase_ohm_per_km": [[str(v * 1e3) for v in row] for row in self.z_phase_ohm_per_m],
            "c_phase_nf_per_km": [[float(v * 1e12) for v in row] for row in self.c_phase_f_per_m],
        }
        if len(self.phase_idx) == 3:
            z0, z1, z2 = self.sequence_impedances_ohm_per_m
            c0, c1, c2 = self.sequence_capacitances_f_per_m
            out.update({"z0_ohm_per_km": str(z0 * 1e3), "z1_ohm_per_km": str(z1 * 1e3), "z2_ohm_per_km": str(z2 * 1e3), "c0_nf_per_km": c0 * 1e12, "c1_nf_per_km": c1 * 1e12, "c2_nf_per_km": c2 * 1e12})
        if self.shield_idx:
            out["shield_current_factors"] = [[str(v) for v in row] for row in self.shield_current_factors]
        return out


def line_constants(conductors: list[LineConductor], frequency_hz: float, rho_ohm_m: float, method: EarthModel = "carson_clem") -> LineConstants:
    """Series impedance and potential-coefficient matrices of a cross-section, with Kron reduction
    of shield/neutral conductors (assumed continuously grounded) exposed through properties."""
    if not conductors:
        raise ValueError("no conductors")
    names = [c.name for c in conductors]
    if len(set(names)) != len(names):
        raise ValueError("conductor names must be unique")
    z = series_impedance_matrix(conductors, frequency_hz, rho_ohm_m, method)
    p = potential_coefficient_matrix(conductors, frequency_hz)
    phase_idx = tuple(i for i, c in enumerate(conductors) if c.kind == "phase")
    shield_idx = tuple(i for i, c in enumerate(conductors) if c.kind != "phase")
    return LineConstants(tuple(conductors), float(frequency_hz), float(rho_ohm_m), method, z, p, phase_idx, shield_idx)


def propagation(z_ohm_per_m: complex, y_s_per_m: complex) -> tuple[complex, complex]:
    """(gamma, Z0) with the attenuating branch Re(gamma) >= 0."""
    gamma = np.sqrt(complex(z_ohm_per_m) * complex(y_s_per_m))
    if gamma.real < 0.0:
        gamma = -gamma
    return complex(gamma), complex(z_ohm_per_m / gamma)


def coating_admittance(od_m: float, resistance_ohm_m2: float, thickness_m: float, eps_r: float, frequency_hz: float) -> tuple[float, float, complex]:
    """(G, C, Y) per unit length of a coated pipe of outer diameter D."""
    g = np.pi * od_m / resistance_ohm_m2
    c = EPS0 * eps_r * np.pi * od_m / thickness_m
    return float(g), float(c), complex(g, 2.0 * np.pi * frequency_hz * c)


def pipe_internal_impedance(
    od_m: float,
    sigma_s_per_m: float,
    mu_r: float,
    frequency_hz: float,
    model: InternalModel = "thin_skin",
    wall_m: float | None = None,
) -> complex:
    if model == "thin_skin":
        return internal_z.pipe_thin_skin(od_m, sigma_s_per_m, mu_r, frequency_hz)
    if model == "tubular":
        if wall_m is None:
            raise ValueError("the tubular internal-impedance model needs the pipe wall thickness")
        b = od_m / 2.0
        return internal_z.tubular(b - wall_m, b, sigma_s_per_m, mu_r, frequency_hz, "outer")
    raise ValueError(f"unknown internal impedance model {model!r}")


@dataclass(frozen=True)
class PipeParameters:
    frequency_hz: float
    z_int_ohm_per_m: complex
    z_earth_ohm_per_m: complex
    z_ohm_per_m: complex
    g_s_per_m: float
    c_f_per_m: float
    y_s_per_m: complex
    gamma_per_m: complex
    z0_ohm: complex
    earth_model: str
    internal_model: str

    @property
    def leakage_length_m(self) -> float:
        return 1.0 / self.gamma_per_m.real

    def summary(self) -> dict[str, float | str]:
        return {
            "frequency_hz": self.frequency_hz,
            "z_ohm_per_km": self.z_ohm_per_m * 1e3,
            "z_int_ohm_per_km": self.z_int_ohm_per_m * 1e3,
            "z_earth_ohm_per_km": self.z_earth_ohm_per_m * 1e3,
            "y_s_per_km": self.y_s_per_m * 1e3,
            "gamma_per_km": self.gamma_per_m * 1e3,
            "z0_ohm": self.z0_ohm,
            "leakage_length_km": self.leakage_length_m / 1e3,
            "earth_model": self.earth_model,
            "internal_model": self.internal_model,
        }


def pipe_pul(
    od_m: float,
    depth_m: float,
    sigma: float,
    mu_r: float,
    coating_resistance_ohm_m2: float,
    coating_thickness_m: float,
    coating_eps_r: float,
    frequency_hz: float,
    rho: float,
    earth_model: EarthModel = "carson_clem",
    internal_model: InternalModel = "thin_skin",
    wall_m: float | None = None,
    gmr_m: float | None = None,
) -> PipeParameters:
    """Assemble Z, Y, gamma, Z0 for a coated buried pipe (depth to centre line, metres)."""
    z_int = pipe_internal_impedance(od_m, sigma, mu_r, frequency_hz, internal_model, wall_m)
    radius = od_m / 2.0
    z_earth = self_impedance(frequency_hz, rho, -abs(depth_m), radius, method=earth_model, z_int=0j, gmr_m=gmr_m or radius)
    z = z_int + z_earth
    g, c, y = coating_admittance(od_m, coating_resistance_ohm_m2, coating_thickness_m, coating_eps_r, frequency_hz)
    gamma, z0 = propagation(z, y)
    return PipeParameters(
        frequency_hz=frequency_hz,
        z_int_ohm_per_m=complex(z_int),
        z_earth_ohm_per_m=complex(z_earth),
        z_ohm_per_m=complex(z),
        g_s_per_m=g,
        c_f_per_m=c,
        y_s_per_m=y,
        gamma_per_m=gamma,
        z0_ohm=z0,
        earth_model=earth_model,
        internal_model=internal_model,
    )
