"""Fault current distribution along a shield-wired line (Phase 6, ladder network).

Published basis: Endrenyi (1967), Sverak, IEEE Std 80 Annex C (ladder network and coupling
factor), IEEE Std 367 (split factor). The line is a ladder: shield wire spans (series impedance
``Z_s,j``, carrying the EMF induced by the faulted-phase current through the mutual impedance
``Z_m,j``) between tower nodes with footing resistances, terminated by the station grounds. The
fault current (contributions from both terminals) enters the network at the faulted tower.

Nodal equations with the LEF sign convention (``E = -Z_m I``): for span j from node j to node
j + 1, ``I_s,j = (V_j - V_j+1 + e_j) / Z_s,j`` with ``e_j = -Z_m,j I_phase,j``; KCL at every node with
the earth current ``V_n / R_n``. Outputs: node potentials (tower GPRs), shield current per span,
earth current per node, the current into the faulted footing and the resulting split factor, and
the net inducing current per span (phase plus shield) for the LEF engine.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from emitool.engine.impedance import EarthModel, mutual_impedance, self_impedance
from emitool.engine.lines.pul import LineConductor, _effective


@dataclass(frozen=True, eq=False)
class LadderLine:
    span_impedances_ohm: np.ndarray  # (N,) complex, shield self impedance per span
    mutual_impedances_ohm: np.ndarray  # (N,) complex, faulted phase to shield per span
    tower_resistances_ohm: np.ndarray  # (N-1,) intermediate tower footings
    terminal_resistances_ohm: tuple[float, float]  # nodes 0 and N
    span_lengths_m: np.ndarray  # (N,)

    def __post_init__(self) -> None:
        n = self.span_impedances_ohm.size
        if n < 1:
            raise ValueError("a line needs at least one span")
        if self.mutual_impedances_ohm.size != n or self.span_lengths_m.size != n:
            raise ValueError("mutual impedances and span lengths must have one entry per span")
        if self.tower_resistances_ohm.size != n - 1:
            raise ValueError("tower resistances must have one entry per intermediate tower (N - 1)")
        if np.any(self.tower_resistances_ohm <= 0.0) or min(self.terminal_resistances_ohm) <= 0.0:
            raise ValueError("footing and terminal resistances must be > 0")

    @property
    def n_spans(self) -> int:
        return int(self.span_impedances_ohm.size)

    @property
    def n_nodes(self) -> int:
        return self.n_spans + 1

    @property
    def node_resistances_ohm(self) -> np.ndarray:
        return np.concatenate([[self.terminal_resistances_ohm[0]], self.tower_resistances_ohm, [self.terminal_resistances_ohm[1]]])

    @property
    def node_chainage_m(self) -> np.ndarray:
        return np.concatenate([[0.0], np.cumsum(self.span_lengths_m)])


def semi_infinite_ladder_impedance(z_span: complex, r_tower: float) -> complex:
    """Input impedance of a uniform semi-infinite ladder: Z = Z_s + R Z / (R + Z)."""
    z = complex(z_span)
    root = np.sqrt(z * z + 4.0 * z * r_tower)
    cand = [(z + root) / 2.0, (z - root) / 2.0]
    return complex(max(cand, key=lambda c: c.real))


@dataclass(frozen=True, eq=False)
class FaultDistribution:
    line: LadderLine
    fault_tower: int
    i_from_terminal_1: complex
    i_from_terminal_2: complex
    node_potentials: np.ndarray
    shield_currents: np.ndarray  # (N,) complex, +x from node j to node j + 1
    earth_currents: np.ndarray  # (N + 1,) complex, into the earth at every node

    @property
    def fault_current(self) -> float:
        return float(abs(self.i_from_terminal_1 + self.i_from_terminal_2))

    @property
    def tower_currents(self) -> np.ndarray:
        out = self.earth_currents.copy()
        out[0] = 0.0
        out[-1] = 0.0
        return out

    @property
    def terminal_currents(self) -> tuple[complex, complex]:
        return complex(self.earth_currents[0]), complex(self.earth_currents[-1])

    @property
    def footing_current(self) -> complex:
        return complex(self.earth_currents[self.fault_tower])

    @property
    def split_factor(self) -> float:
        """Fraction of the fault current entering the earth at the faulted structure (GPR share)."""
        return float(abs(self.footing_current) / self.fault_current) if self.fault_current > 0 else float("nan")

    @property
    def gpr_fault_v(self) -> float:
        return float(abs(self.node_potentials[self.fault_tower]))

    def phase_span_currents(self) -> np.ndarray:
        """Faulted-phase current per span: +I1 towards the fault from terminal 1, -I2 beyond it."""
        k = self.fault_tower
        n = self.line.n_spans
        return np.concatenate([np.full(k, self.i_from_terminal_1, dtype=complex), np.full(n - k, -self.i_from_terminal_2, dtype=complex)])

    def net_span_currents(self, phase_span_currents=None) -> np.ndarray:
        """Phase plus shield current per span: the net inducing current seen by a parallel pipe."""
        p = self.phase_span_currents() if phase_span_currents is None else np.asarray(phase_span_currents, dtype=complex)
        return p + self.shield_currents

    def shield_current_at(self, chainage_m) -> np.ndarray:
        """Shield current of the span containing each chainage (piecewise constant)."""
        edges = self.line.node_chainage_m
        idx = np.clip(np.searchsorted(edges, np.atleast_1d(np.asarray(chainage_m, float)), side="right") - 1, 0, self.line.n_spans - 1)
        return self.shield_currents[idx]

    def summary(self) -> dict:
        mags = np.abs(self.tower_currents)
        return {
            "n_spans": self.line.n_spans,
            "fault_tower": self.fault_tower,
            "fault_chainage_m": float(self.line.node_chainage_m[self.fault_tower]),
            "fault_current_a": self.fault_current,
            "i_from_terminal_1_a": abs(self.i_from_terminal_1),
            "i_from_terminal_2_a": abs(self.i_from_terminal_2),
            "footing_current_a": abs(self.footing_current),
            "split_factor": self.split_factor,
            "gpr_fault_v": self.gpr_fault_v,
            "terminal_currents_a": [abs(self.terminal_currents[0]), abs(self.terminal_currents[1])],
            "shield_current_max_a": float(np.max(np.abs(self.shield_currents))),
            "shield_current_at_fault_a": [abs(self.shield_currents[max(self.fault_tower - 1, 0)]), abs(self.shield_currents[min(self.fault_tower, self.line.n_spans - 1)])],
            "tower_current_max_a": float(np.max(mags)) if mags.size else 0.0,
            "earth_share_within_10_spans": float(np.sum(mags[max(self.fault_tower - 10, 0) : self.fault_tower + 11]) / self.fault_current) if self.fault_current > 0 else float("nan"),
        }


def solve_fault(line: LadderLine, fault_tower: int, i_from_terminal_1: complex, i_from_terminal_2: complex) -> FaultDistribution:
    """Nodal solve of the ladder for a fault at node ``fault_tower`` (0 = terminal 1, N = terminal 2)."""
    n = line.n_spans
    if not 0 <= fault_tower <= n:
        raise ValueError(f"fault_tower must be between 0 and {n}")
    if i_from_terminal_1 is None or i_from_terminal_2 is None:
        raise ValueError("the fault current contributions are not resolved: solve the source model first (lines.source) or give fault_ladder.i_from_terminal_1_a and i_from_terminal_2_a")
    i1, i2 = complex(i_from_terminal_1), complex(i_from_terminal_2)
    phase = np.concatenate([np.full(fault_tower, i1), np.full(n - fault_tower, -i2)])
    z_s = line.span_impedances_ohm.astype(complex)
    emf = -line.mutual_impedances_ohm.astype(complex) * phase  # e_j = -Z_m I_phase
    y = np.zeros((n + 1, n + 1), dtype=complex)
    rhs = np.zeros(n + 1, dtype=complex)
    g = 1.0 / z_s
    for j in range(n):
        y[j, j] += g[j]
        y[j + 1, j + 1] += g[j]
        y[j, j + 1] -= g[j]
        y[j + 1, j] -= g[j]
        rhs[j] -= emf[j] * g[j]
        rhs[j + 1] += emf[j] * g[j]
    y[np.arange(n + 1), np.arange(n + 1)] += 1.0 / line.node_resistances_ohm
    rhs[fault_tower] += i1 + i2
    v = np.linalg.solve(y, rhs)
    shield = (v[:-1] - v[1:] + emf) * g
    earth = v / line.node_resistances_ohm
    return FaultDistribution(line, int(fault_tower), i1, i2, v, shield, earth)


def parallel_shield_equivalent(z_ss: np.ndarray, z_sp: np.ndarray) -> tuple[complex, np.ndarray]:
    """Several shield wires bonded at both ends of a span act as one conductor:
    Z_eq = 1 / (1ᵀ Z_ss⁻¹ 1), Z_m,eq = (1ᵀ Z_ss⁻¹ Z_sp) / (1ᵀ Z_ss⁻¹ 1)."""
    z_ss = np.atleast_2d(np.asarray(z_ss, dtype=complex))
    ones = np.ones(z_ss.shape[0], dtype=complex)
    inv_sum = ones @ np.linalg.solve(z_ss, ones)
    z_eq = 1.0 / inv_sum
    z_m = (ones @ np.linalg.solve(z_ss, np.atleast_2d(np.asarray(z_sp, dtype=complex)).reshape(z_ss.shape[0], -1))) / inv_sum
    return complex(z_eq), np.atleast_1d(z_m)


def split_shield_currents(z_ss: np.ndarray, z_sp: np.ndarray, i_total: complex, i_phase: complex) -> np.ndarray:
    """Per-shield currents of parallel shields carrying ``i_total`` with the phase current ``i_phase``:
    I_s = Z_ss^-1 (V 1 - Z_sp I_p) with V chosen so that the currents sum to ``i_total``."""
    z_ss = np.atleast_2d(np.asarray(z_ss, dtype=complex))
    z_sp = np.asarray(z_sp, dtype=complex).reshape(-1)
    ones = np.ones(z_ss.shape[0], dtype=complex)
    inv_ones = np.linalg.solve(z_ss, ones)
    inv_zsp = np.linalg.solve(z_ss, z_sp)
    v = (i_total + ones @ inv_zsp * i_phase) / (ones @ inv_ones)
    return v * inv_ones - inv_zsp * i_phase


@dataclass(frozen=True)
class FaultLadderSpec:
    """Case-level description of the faulted line for the ladder solve."""

    faulted_phase: str
    shields: tuple[str, ...]
    span_lengths_m: np.ndarray
    tower_resistances_ohm: np.ndarray
    terminal_resistances_ohm: tuple[float, float]
    fault_tower: int
    i_from_terminal_1_a: complex | None  # None only until a source model (lines.source) has solved the split
    i_from_terminal_2_a: complex | None
    origin_chainage_m: float = 0.0

    @property
    def n_spans(self) -> int:
        return int(self.span_lengths_m.size)

    @property
    def node_chainage_m(self) -> np.ndarray:
        return self.origin_chainage_m + np.concatenate([[0.0], np.cumsum(self.span_lengths_m)])


def ladder_from_geometry(
    faulted_phase: LineConductor,
    shields: LineConductor | list[LineConductor],
    frequency_hz: float,
    rho_ohm_m: float,
    span_lengths_m,
    tower_resistances_ohm,
    terminal_resistances_ohm: tuple[float, float],
    method: EarthModel = "carson_clem",
) -> LadderLine:
    """Span impedances from the Phase 2 kernels (self of the shield equivalent, mutual to the phase)."""
    sh = [shields] if isinstance(shields, LineConductor) else list(shields)
    n_s = len(sh)
    z_ss = np.empty((n_s, n_s), dtype=complex)
    z_sp = np.empty(n_s, dtype=complex)
    for i, si in enumerate(sh):
        r_i, gmr_i, r_ac_i = _effective(si, frequency_hz)
        z_ss[i, i] = self_impedance(frequency_hz, rho_ohm_m, si.z_m, r_i, method=method, z_int=complex(r_ac_i), gmr_m=gmr_i)
        for j in range(i + 1, n_s):
            z_ss[i, j] = z_ss[j, i] = mutual_impedance(frequency_hz, rho_ohm_m, si.z_m, sh[j].z_m, si.x_m - sh[j].x_m, method)
        z_sp[i] = mutual_impedance(frequency_hz, rho_ohm_m, si.z_m, faulted_phase.z_m, si.x_m - faulted_phase.x_m, method)
    z_eq, z_m_eq = parallel_shield_equivalent(z_ss, z_sp)
    spans = np.asarray(span_lengths_m, dtype=float)
    return LadderLine(
        span_impedances_ohm=z_eq * spans,
        mutual_impedances_ohm=complex(z_m_eq[0]) * spans,
        tower_resistances_ohm=np.asarray(tower_resistances_ohm, dtype=float),
        terminal_resistances_ohm=(float(terminal_resistances_ohm[0]), float(terminal_resistances_ohm[1])),
        span_lengths_m=spans,
    )
