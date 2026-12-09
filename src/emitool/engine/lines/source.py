"""Voltage-and-impedance energization of the inductive LEF source (Phase 5 follow-on, the source
model): the phase currents follow from a circuit instead of being entered.

The energized circuit runs between terminal 1 and terminal 2 over ``line_length_m``. Each terminal
is a Thevenin source (balanced positive-sequence EMF behind a per-phase or sequence impedance), a
passive grounded-wye load, or open. The line is the phase-domain series impedance matrix of the
cross-section with the shield wires Kron-reduced (continuously grounded shields, earth return
inside the self terms) times the length, and, with ``charging`` on, its shunt admittance
Y = j omega C per metre (Kron-reduced capacitance matrix) as a nominal pi per section: half of the
section's admittance at each of its ends (Grainger and Stevenson, Power System Analysis, chapter 6,
the medium-length line). Sources and loads are grounded wye, so the loop closes through the
earth-return terms of the line matrix.

Steady state (series current I positive from terminal 1 to terminal 2, V_1 and V_2 the terminal
node voltages, Y_2 = Y L / 2)::

    E_1 = Z_t1 (I + Y_2 V_1) + V_1        (open terminal 1: I + Y_2 V_1 = 0)
    E_2 = V_2 - Z_t2 (I - Y_2 V_2)        (open terminal 2: I - Y_2 V_2 = 0)
    V_1 - Z_line I = V_2

which with charging off reduces to (Z_t1 + Z_line + Z_t2) I = E_1 - E_2.

Single-phase-to-ground fault on phase k at chainage x_f from terminal 1 through Z_f, with I_1 the
section-1 currents (terminal 1 towards the fault), I_2 the section-2 currents (terminal 2 towards
the fault), V_f the fault-node voltages of all phases and I_f the fault current; Z_a = z x_f,
Z_b = z (L - x_f), Y_a2 = Y x_f / 2, Y_b2 = Y (L - x_f) / 2. ``fault_solve = "full"`` solves the
coupled phase-domain system directly (3 n + 1 unknowns)::

    E_1 = (Z_t1 + Z_a + Z_t1 Y_a2 Z_a) I_1 + (1 + Z_t1 Y_a2) V_f    (open: (1 + Y_a2 Z_a) I_1 + Y_a2 V_f = 0)
    E_2 = (Z_t2 + Z_b + Z_t2 Y_b2 Z_b) I_2 + (1 + Z_t2 Y_b2) V_f    (open: (1 + Y_b2 Z_b) I_2 + Y_b2 V_f = 0)
    I_1 + I_2 - (Y_a2 + Y_b2) V_f = e_k I_f                          (KCL at the fault node, every phase)
    V_f,k = Z_f I_f

A load terminal has E = 0 and Z_t = Z_load; the terminal node voltages are V_1 = V_f + Z_a I_1 and
V_2 = V_f + Z_b I_2, the terminal currents I_t1 = I_1 + Y_a2 V_1 and I_t2 = I_2 + Y_b2 V_2.
``fault_solve = "frozen_prefault"`` is the series-only comparison model: the unfaulted phases keep
their pre-fault current and only the faulted phase's two contributions and I_f are solved::

    (Z_t1 + Z_a)_kk I_1,k + Z_f I_f = E_1,k - [(Z_t1 + Z_a) I_1,pre]_k
    (Z_t2 + Z_b)_kk I_2,k + Z_f I_f = E_2,k - [(Z_t2 + Z_b) I_2,pre]_k
    I_1,k + I_2,k = I_f

exact for a radial unloaded line (where both models give 3 E / (Z0 + Z1 + Z2 + 3 Zf)) and a few
percent off on I_f with a heavy pre-fault load.

Symmetrical components (Fortescue): a source given by its sequence impedances has the phase
matrix Z_abc = A diag(Z0, Z1, Z2) A^-1 with Z2 = Z1 (static equipment), that is (Z0 + 2 Z1) / 3 on
the diagonal and (Z0 - Z1) / 3 off it (Grainger and Stevenson, 11.6).

Conventions stated here and in docs/source_model.md: ``voltage_kv_ll`` is the line-to-line
voltage, the phase EMF is V_ll / sqrt(3) at angles 0, -120, +120 degrees in the case order of the
phase conductors (a one-conductor line is one phase of that system); ``angle_deg`` of a source is
never defaulted here (with two sources the angle difference is the project quantity that sets the
power transfer; the loader records when a lone source is taken as the 0 degree reference); the
fault phasor handed to the LEF engine keeps its solved angle; the LEF engine receives the series
(conductor) currents, the charging current changes only the terminal and fault currents; no
transformer models, one circuit per case.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from emitool.engine import models as em
from emitool.engine.impedance import EarthModel
from emitool.engine.lines import pul

TerminalKind = Literal["source", "load", "open"]
FaultSolve = Literal["full", "frozen_prefault"]
FAULT_SOLVES = ("full", "frozen_prefault")
SHIELD_KINDS = ("shield", "neutral")
NOMINAL_PI_LENGTH_M = 80_000.0  # validity of the nominal pi at 60 Hz (Grainger and Stevenson, chapter 6)
NOMINAL_PI_FREQUENCY_HZ = 60.0


def sequence_to_phase(z0: complex, z1: complex, z2: complex | None = None) -> np.ndarray:
    """Z_abc = A diag(Z0, Z1, Z2) A^-1 with the Fortescue matrix of ``pul.sequence_matrix``; Z2 = Z1
    unless given (static equipment has equal positive- and negative-sequence impedances)."""
    a = pul.sequence_matrix()
    z012 = np.diag([complex(z0), complex(z1), complex(z1 if z2 is None else z2)])
    return a @ z012 @ np.linalg.inv(a)


def _polar(c: complex) -> dict[str, float]:
    return {"magnitude": float(abs(c)), "angle_deg": float(np.degrees(np.angle(c)))}


def _zstr(z: complex | None) -> str | None:
    return None if z is None else f"{z.real:g}{z.imag:+g}j"


@dataclass(frozen=True)
class Terminal:
    """One end of the energized circuit: Thevenin source, grounded-wye load, or open."""

    kind: TerminalKind
    voltage_kv_ll: float | None = None
    angle_deg: float | None = None  # required for a source: no engine-side default (traceability)
    z_source_ohm: complex | None = None
    z1_ohm: complex | None = None
    z0_ohm: complex | None = None
    load_impedance_ohm: complex | None = None

    def __post_init__(self) -> None:
        if self.kind == "source":
            if self.voltage_kv_ll is None or self.voltage_kv_ll <= 0.0:
                raise ValueError("a source terminal needs voltage_kv_ll > 0")
            per_phase = self.z_source_ohm is not None
            seq = self.z1_ohm is not None or self.z0_ohm is not None
            if per_phase and seq:
                raise ValueError("give z_source_ohm or the sequence pair z1_ohm and z0_ohm, not both")
            if not per_phase and (self.z1_ohm is None or self.z0_ohm is None):
                raise ValueError("a source terminal needs z_source_ohm or both z1_ohm and z0_ohm")
            if self.load_impedance_ohm is not None:
                raise ValueError("a source terminal does not take load_impedance_ohm")
            if self.angle_deg is None:
                raise ValueError("a source terminal needs angle_deg (0 for the phase reference; with two sources the angle difference sets the power transfer and is never defaulted)")
        elif self.kind == "load":
            if self.load_impedance_ohm is None:
                raise ValueError("a load terminal needs load_impedance_ohm")
            if any(v is not None for v in (self.voltage_kv_ll, self.angle_deg, self.z_source_ohm, self.z1_ohm, self.z0_ohm)):
                raise ValueError("a load terminal takes load_impedance_ohm only")
        elif self.kind == "open":
            if any(v is not None for v in (self.voltage_kv_ll, self.angle_deg, self.z_source_ohm, self.z1_ohm, self.z0_ohm, self.load_impedance_ohm)):
                raise ValueError("an open terminal takes no voltage or impedance")
        else:
            raise ValueError(f"terminal kind must be source, load or open, not {self.kind!r}")

    @property
    def is_open(self) -> bool:
        return self.kind == "open"

    def emf_v(self, n_phase: int) -> np.ndarray:
        """Phase-to-ground EMF vector: V_ll / sqrt(3) at 0, -120, +120 degrees plus ``angle_deg``."""
        if self.kind != "source":
            return np.zeros(n_phase, dtype=complex)
        v_ph = float(self.voltage_kv_ll) * 1e3 / np.sqrt(3.0)
        shifts = np.array([0.0, -120.0, 120.0])[:n_phase] if n_phase <= 3 else None
        if shifts is None or n_phase not in (1, 3):
            raise ValueError("the balanced source needs one or three phase conductors")
        return v_ph * np.exp(1j * np.radians(self.angle_deg + shifts))

    def impedance_matrix(self, n_phase: int) -> np.ndarray:
        """(n, n) terminal impedance: diagonal per-phase value, Fortescue matrix for a sequence
        pair (its (Z0 + 2 Z1) / 3 self term for a one-conductor line), or the load per phase."""
        if self.kind == "open":
            raise ValueError("an open terminal has no impedance matrix")
        if self.kind == "load":
            return complex(self.load_impedance_ohm) * np.eye(n_phase, dtype=complex)
        if self.z_source_ohm is not None:
            return complex(self.z_source_ohm) * np.eye(n_phase, dtype=complex)
        z_abc = sequence_to_phase(self.z0_ohm, self.z1_ohm)
        if n_phase == 3:
            return z_abc
        if n_phase == 1:
            return z_abc[:1, :1]
        raise ValueError("sequence impedances need one or three phase conductors")

    def summary(self) -> dict:
        return {
            "kind": self.kind,
            "voltage_kv_ll": self.voltage_kv_ll,
            "angle_deg": self.angle_deg if self.kind == "source" else None,
            "z_source_ohm": _zstr(self.z_source_ohm),
            "z1_ohm": _zstr(self.z1_ohm),
            "z0_ohm": _zstr(self.z0_ohm),
            "load_impedance_ohm": _zstr(self.load_impedance_ohm),
        }

    def describe(self) -> str:
        if self.kind == "source":
            z = f"Z={_zstr(self.z_source_ohm)}" if self.z_source_ohm is not None else f"Z1={_zstr(self.z1_ohm)} Z0={_zstr(self.z0_ohm)}"
            return f"{self.voltage_kv_ll:g} kV source /_{self.angle_deg:g} deg behind {z} ohm"
        if self.kind == "load":
            return f"load {_zstr(self.load_impedance_ohm)} ohm per phase"
        return "open"


@dataclass(frozen=True)
class SourceModel:
    """Energized circuit between two terminals; project data, nothing engineering defaulted (the
    loader records where the line length and the fault chainage came from when the case does not
    state them). ``fault_solve`` and ``charging`` are modelling switches with physically complete
    defaults (the coupled full solve, the nominal-pi charging current), documented in
    docs/source_model.md; the series-only comparison model is ``frozen_prefault`` with
    ``charging = False``."""

    terminal_1: Terminal
    terminal_2: Terminal
    line_length_m: float
    line_length_source: str = "case file"
    faulted_phase: str | None = None
    fault_chainage_m: float | None = None
    fault_impedance_ohm: complex | None = None
    fault_chainage_source: str = "case file"
    notes: tuple[str, ...] = ()
    fault_solve: FaultSolve = "full"
    charging: bool = True

    def __post_init__(self) -> None:
        if self.terminal_1.kind != "source" and self.terminal_2.kind != "source":
            raise ValueError("at least one terminal must be a source")
        if not np.isfinite(self.line_length_m) or self.line_length_m <= 0.0:
            raise ValueError("line_length_m must be > 0")
        fault_fields = (self.faulted_phase, self.fault_chainage_m, self.fault_impedance_ohm)
        given = [v is not None for v in fault_fields]
        if any(given) and not all(given):
            raise ValueError("a fault needs faulted_phase, fault_chainage_m and fault_impedance_ohm together")
        if self.fault_chainage_m is not None and not 0.0 <= self.fault_chainage_m <= self.line_length_m:
            raise ValueError(f"fault_chainage_m must lie between 0 and line_length_m = {self.line_length_m:g} m")
        if self.fault_solve not in FAULT_SOLVES:
            raise ValueError(f"fault_solve must be one of {', '.join(FAULT_SOLVES)}, not {self.fault_solve!r}")
        if self.fault_solve == "frozen_prefault" and self.charging:
            raise ValueError("fault_solve = 'frozen_prefault' is the series-only comparison model: set charging = false with it (the full solve takes the charging current)")

    @property
    def is_fault(self) -> bool:
        return self.faulted_phase is not None


@dataclass(frozen=True, eq=False)
class SourceSolution:
    """Result of ``solve_source``: series currents positive from terminal 1 towards terminal 2
    (steady state) and towards the fault from each terminal (fault); terminal currents through the
    terminal impedance with the same sign as the adjacent section current; charging currents
    positive into the shunt admittance (Y_2 V at the node)."""

    model: SourceModel
    frequency_hz: float
    phase_names: tuple[str, ...]
    shield_names: tuple[str, ...]
    z_line_ohm: np.ndarray
    z_terminal_1_ohm: np.ndarray | None
    z_terminal_2_ohm: np.ndarray | None
    emf_1_v: np.ndarray
    emf_2_v: np.ndarray
    phase_currents_a: np.ndarray  # steady state or pre-fault series currents, terminal 1 -> terminal 2
    v_terminal_1_v: np.ndarray
    v_terminal_2_v: np.ndarray
    shield_factors: np.ndarray
    y_line_s: np.ndarray | None = None  # total shunt admittance Y L (zero matrix with charging off)
    i_terminal_1_a: np.ndarray | None = None
    i_terminal_2_a: np.ndarray | None = None
    i_charging_1_a: np.ndarray | None = None  # shunt current of the half pi at terminal 1
    i_charging_2_a: np.ndarray | None = None  # shunt current of the half pi at terminal 2
    i_section_1_a: np.ndarray | None = None  # fault: terminal 1 -> fault
    i_section_2_a: np.ndarray | None = None  # fault: terminal 2 -> fault
    v_fault_node_v: np.ndarray | None = None  # fault: node voltages of all phases at the fault
    i_charging_fault_a: np.ndarray | None = None  # fault: shunt current of both half pis at the fault node
    i_fault_branch_a: complex | None = None  # fault: current through Z_f (I_1 + I_2 less the faulted phase's lumped charging at the node)
    v_fault_v: complex | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def faulted_index(self) -> int | None:
        return None if not self.model.is_fault else self.phase_names.index(self.model.faulted_phase)

    @property
    def i_from_terminal_1_a(self) -> complex | None:
        k = self.faulted_index
        return None if k is None else complex(self.i_section_1_a[k])

    @property
    def i_from_terminal_2_a(self) -> complex | None:
        k = self.faulted_index
        return None if k is None else complex(self.i_section_2_a[k])

    @property
    def i_fault_a(self) -> complex | None:
        """Fault current arriving at the fault node by the faulted phase, I_1,k + I_2,k: what the LEF
        engine and the ladder receive. With charging it differs from the current through Z_f
        (``i_fault_branch_a``) by the phasor of the faulted phase's lumped charging current at the
        node, I_1,k + I_2,k = I_f + I_c,k, a fraction of an amp whose phase decides whether the
        magnitude handed on is above or below |I_f|; both magnitudes are recorded in the summary."""
        k = self.faulted_index
        return None if k is None else complex(self.i_section_1_a[k] + self.i_section_2_a[k])

    @property
    def lef_currents_a(self) -> dict[str, complex]:
        """Per-conductor series currents for the LEF engine: the steady-state currents, or in a fault
        the total fault current on the faulted phase (both contributions, the exposure is assumed to
        face the full current; shield model ``fault_ladder`` resolves it per span) and the section-1
        currents on the other phases (the pre-fault currents in the frozen model; with charging the
        section-2 currents differ by the fault-node charging current and are in the summary)."""
        k = self.faulted_index
        if k is None:
            vec = self.phase_currents_a.copy()
        else:
            vec = self.i_section_1_a.copy()
            vec[k] = self.i_fault_a
        return {nm: complex(v) for nm, v in zip(self.phase_names, vec, strict=True)}

    @property
    def shield_currents_a(self) -> dict[str, complex]:
        """Shield currents implied by the Kron reduction, F @ I_phase (``shield_model = "computed"``)."""
        if not self.shield_names:
            return {}
        i_p = np.array(list(self.lef_currents_a.values()), dtype=complex)
        i_s = self.shield_factors @ i_p
        return {nm: complex(v) for nm, v in zip(self.shield_names, i_s, strict=True)}

    def energization(self, mode: str, frequency_hz: float, harmonics_hz=(), split_factor: float | None = None) -> em.EnergizationCase:
        """The equivalent given-current energization (phasors as magnitude and angle, exactly as a
        case file would state them); a fault carries ``FaultSpec`` with the total fault current and
        its solved angle, so ``lef.energized_currents`` rebuilds exactly ``lef_currents_a``."""
        currents = []
        fault = None
        for nm, c in self.lef_currents_a.items():
            if self.model.is_fault and nm == self.model.faulted_phase:
                continue
            currents.append(em.PhasorCurrent(nm, float(abs(c)), float(np.degrees(np.angle(c)))))
        if self.model.is_fault:
            if split_factor is None:
                raise ValueError("a fault energization needs the split factor from [energization.fault]")
            fault = em.FaultSpec(self.model.faulted_phase, float(abs(self.i_fault_a)), float(split_factor), angle_deg=float(np.degrees(np.angle(self.i_fault_a))))
        return em.EnergizationCase(mode=mode, frequency_hz=float(frequency_hz), currents=tuple(currents), harmonics_hz=tuple(harmonics_hz), fault=fault)

    def _model_label(self) -> str:
        m = self.model
        parts = [f"charging {'on' if m.charging else 'off'}"]
        if m.is_fault:
            parts.insert(0, f"fault solve {m.fault_solve}")
        return ", ".join(parts)

    def headline(self) -> str:
        m = self.model
        parts = [f"source model: voltage_impedance ({self._model_label()}), terminal 1 {m.terminal_1.describe()}, terminal 2 {m.terminal_2.describe()}, line {m.line_length_m:g} m ({m.line_length_source})"]
        if m.is_fault:
            parts.append(f"fault on {m.faulted_phase} at {m.fault_chainage_m:g} m ({m.fault_chainage_source}) through {_zstr(m.fault_impedance_ohm)} ohm: I_f = {abs(self.i_fault_a):.4g} A = {abs(self.i_from_terminal_1_a):.4g} A from terminal 1 + {abs(self.i_from_terminal_2_a):.4g} A from terminal 2")
        else:
            cur = ", ".join(f"{nm} {abs(c):.4g} A /_{np.degrees(np.angle(c)):.1f}" for nm, c in self.lef_currents_a.items())
            parts.append(f"currents {cur}")
        if m.charging:
            share = ", ".join(f"{nm} {abs(c):.4g} A" for nm, c in zip(self.phase_names, self.i_charging_1_a, strict=True))
            parts.append(f"charging current at terminal 1 {share}")
        return "; ".join(parts)

    def _terminal_summary(self, t: Terminal, v, i_t, i_c, sign: str) -> dict:
        """Terminal block: the share |I_c| / |I_t| is undefined at an open terminal (its terminal
        current is exactly zero) and is reported as ``None`` there."""
        names = self.phase_names
        share: dict[str, float | None] = {}
        for nm, a, b in zip(names, i_c, i_t, strict=True):
            if t.is_open:
                share[nm] = None
            else:
                share[nm] = float(abs(a) / abs(b)) if abs(b) > 0.0 else 0.0
        return {
            **t.summary(),
            "voltage_v": {nm: _polar(complex(x)) for nm, x in zip(names, v, strict=True)},
            "terminal_current_a": {nm: _polar(complex(x)) for nm, x in zip(names, i_t, strict=True)},
            "terminal_current_sign": sign,
            "charging_current_a": {nm: _polar(complex(x)) for nm, x in zip(names, i_c, strict=True)},
            "charging_share": share,
        }

    @property
    def terminal_current_signs(self) -> tuple[str, str]:
        """Sign convention of ``i_terminal_1_a`` and ``i_terminal_2_a``: the adjacent section
        current's, so terminal 2 flips by 180 degrees between the two modes of the same circuit."""
        if self.model.is_fault:
            return ("positive from terminal 1 into the line towards the fault", "positive from terminal 2 into the line towards the fault")
        return ("positive from terminal 1 into the line towards terminal 2", "positive from the line into terminal 2 (the terminal 1 to terminal 2 series direction)")

    def summary(self) -> dict:
        m = self.model
        names = self.phase_names

        def vec(v) -> dict:
            return {nm: _polar(complex(x)) for nm, x in zip(names, v, strict=True)}

        def mat(z) -> list[list[str]] | None:
            return None if z is None else [[_zstr(complex(v)) for v in row] for row in z]

        out = {
            "model": "voltage_impedance",
            "mode": "fault" if m.is_fault else "steady_state",
            "fault_solve": m.fault_solve if m.is_fault else None,
            "charging": bool(m.charging),
            "model_label": self._model_label(),
            "frequency_hz": self.frequency_hz,
            "line_length_m": m.line_length_m,
            "line_length_source": m.line_length_source,
            "phases": list(names),
            "shields": list(self.shield_names),
            "terminal_1": self._terminal_summary(m.terminal_1, self.v_terminal_1_v, self.i_terminal_1_a, self.i_charging_1_a, self.terminal_current_signs[0]),
            "terminal_2": self._terminal_summary(m.terminal_2, self.v_terminal_2_v, self.i_terminal_2_a, self.i_charging_2_a, self.terminal_current_signs[1]),
            "z_line_ohm": mat(self.z_line_ohm),
            "y_line_s": mat(self.y_line_s),
            "z_terminal_1_ohm": mat(self.z_terminal_1_ohm),
            "z_terminal_2_ohm": mat(self.z_terminal_2_ohm),
            "currents_a": {nm: _polar(c) for nm, c in self.lef_currents_a.items()},
            "shield_currents_a": {nm: _polar(c) for nm, c in self.shield_currents_a.items()},
            "fault": None,
            "headline": self.headline(),
            "notes": list(m.notes) + list(self.notes),
        }
        if m.is_fault:
            out["fault"] = {
                "faulted_phase": m.faulted_phase,
                "chainage_m": m.fault_chainage_m,
                "chainage_source": m.fault_chainage_source,
                "impedance_ohm": _zstr(m.fault_impedance_ohm),
                "fault_solve": m.fault_solve,
                "i_from_terminal_1_a": _polar(self.i_from_terminal_1_a),
                "i_from_terminal_2_a": _polar(self.i_from_terminal_2_a),
                "i_fault_a": _polar(self.i_fault_a),
                "i_fault_branch_a": _polar(self.i_fault_branch_a),
                "v_fault_v": _polar(self.v_fault_v),
                "v_fault_node_v": vec(self.v_fault_node_v),
                "charging_current_at_fault_a": vec(self.i_charging_fault_a),
                "pre_fault_currents_a": vec(self.phase_currents_a),
                "section_1_currents_a": vec(self.i_section_1_a),
                "section_2_currents_a": vec(self.i_section_2_a),
            }
        return out


# --------------------------------------------------------------------------------------
# Circuit solves
# --------------------------------------------------------------------------------------
def _terminal_current(zt: np.ndarray | None, i_t: np.ndarray) -> np.ndarray:
    """Current through the terminal impedance; exactly zero at an open terminal (``zt`` None),
    where the solved equation I + Y_2 V = 0 leaves only roundoff of the dense solve."""
    return np.zeros_like(i_t) if zt is None else np.asarray(i_t, dtype=complex)


def _steady_state_series(z_line: np.ndarray, e1, e2, zt1, zt2, notes: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(I, V_1, V_2) of the series loop (charging off); an open terminal carries no current."""
    n = z_line.shape[0]
    if zt1 is None or zt2 is None:
        i = np.zeros(n, dtype=complex)
        which = "terminal 1" if zt1 is None else "terminal 2"
        notes.append(f"{which} is open: no steady-state (pre-fault) current")
    else:
        i = np.linalg.solve(zt1 + z_line + zt2, e1 - e2)
    v1 = e1 - zt1 @ i if zt1 is not None else None
    v2 = e2 + zt2 @ i if zt2 is not None else None
    if v1 is None:
        v1 = v2 + z_line @ i
    if v2 is None:
        v2 = v1 - z_line @ i
    return i, v1, v2


def _steady_state_pi(z_line: np.ndarray, y2: np.ndarray, e1, e2, zt1, zt2, notes: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(I, V_1, V_2) of the nominal pi: unknowns [I, V_1, V_2], rows terminal 1, terminal 2, series."""
    n = z_line.shape[0]
    eye = np.eye(n, dtype=complex)
    a = np.zeros((3 * n, 3 * n), dtype=complex)
    rhs = np.zeros(3 * n, dtype=complex)
    s_i, s_v1, s_v2 = slice(0, n), slice(n, 2 * n), slice(2 * n, 3 * n)
    if zt1 is None:
        a[s_i, s_i], a[s_i, s_v1] = eye, y2
        notes.append("terminal 1 is open: its steady-state (pre-fault) current is the charging current of the near half pi only")
    else:
        a[s_i, s_i], a[s_i, s_v1], rhs[s_i] = zt1, eye + zt1 @ y2, e1
    if zt2 is None:
        a[s_v1, s_i], a[s_v1, s_v2] = eye, -y2
        notes.append("terminal 2 is open: its steady-state (pre-fault) current is the charging current of the far half pi only")
    else:
        a[s_v1, s_i], a[s_v1, s_v2], rhs[s_v1] = -zt2, eye + zt2 @ y2, e2
    a[s_v2, s_v1], a[s_v2, s_i], a[s_v2, s_v2] = eye, -z_line, -eye
    x = np.linalg.solve(a, rhs)
    return x[s_i], x[s_v1], x[s_v2]


def _fault_full(z_a, z_b, ya2, yb2, k: int, z_f: complex, e1, e2, zt1, zt2) -> tuple[np.ndarray, np.ndarray, np.ndarray, complex]:
    """Direct solve of the coupled phase-domain fault system: unknowns [I_1, I_2, V_f, I_f]."""
    n = z_a.shape[0]
    eye = np.eye(n, dtype=complex)
    m = 3 * n + 1
    a = np.zeros((m, m), dtype=complex)
    rhs = np.zeros(m, dtype=complex)
    s1, s2, sv = slice(0, n), slice(n, 2 * n), slice(2 * n, 3 * n)
    for rows, zt, z_s, y_s, e, col in ((s1, zt1, z_a, ya2, e1, s1), (s2, zt2, z_b, yb2, e2, s2)):
        if zt is None:
            a[rows, col], a[rows, sv] = eye + y_s @ z_s, y_s
        else:
            a[rows, col], a[rows, sv], rhs[rows] = zt + z_s + zt @ y_s @ z_s, eye + zt @ y_s, e
    a[sv, s1], a[sv, s2], a[sv, sv] = eye, eye, -(ya2 + yb2)
    a[2 * n + k, 3 * n] = -1.0
    a[3 * n, 2 * n + k], a[3 * n, 3 * n] = 1.0, -z_f
    x = np.linalg.solve(a, rhs)
    return x[s1], x[s2], x[sv], complex(x[3 * n])


def _fault_frozen(z_a, z_b, k: int, z_f: complex, e1, e2, zt1, zt2, i_pre) -> tuple[np.ndarray, np.ndarray, np.ndarray, complex]:
    """The frozen pre-fault comparison model: unfaulted phases at their pre-fault current, the
    faulted phase's two contributions and I_f from the three loop equations; fault-node voltages
    from a fed side."""
    m1 = None if zt1 is None else zt1 + z_a
    m2 = None if zt2 is None else zt2 + z_b
    i1 = i_pre.copy()
    i2 = -i_pre
    i1[k] = 0.0
    i2[k] = 0.0
    a = np.zeros((3, 3), dtype=complex)
    rhs = np.zeros(3, dtype=complex)
    if m1 is None:
        a[0, 0] = 1.0
    else:
        a[0, 0], a[0, 2] = m1[k, k], z_f
        rhs[0] = e1[k] - (m1 @ i1)[k]
    if m2 is None:
        a[1, 1] = 1.0
    else:
        a[1, 1], a[1, 2] = m2[k, k], z_f
        rhs[1] = e2[k] - (m2 @ i2)[k]
    a[2, :] = [1.0, 1.0, -1.0]
    x = np.linalg.solve(a, rhs)
    i1[k], i2[k] = x[0], x[1]
    if zt1 is not None:
        v_node = e1 - zt1 @ i1 - z_a @ i1
    else:
        v_node = e2 - zt2 @ i2 - z_b @ i2
    v_node[k] = z_f * x[2]
    return i1, i2, v_node, complex(x[2])


def solve_source(model: SourceModel, line_constants: pul.LineConstants, frequency_hz: float) -> SourceSolution:
    """Solve the energized circuit on the cross-section of ``line_constants`` (phases in its case
    order, shields Kron-reduced); ``frequency_hz`` must be the one the line constants were built at."""
    lc = line_constants
    if abs(float(frequency_hz) - lc.frequency_hz) > 1e-9 * max(1.0, lc.frequency_hz):
        raise ValueError(f"frequency {frequency_hz:g} Hz differs from the line constants ({lc.frequency_hz:g} Hz)")
    names = tuple(lc.conductors[i].name for i in lc.phase_idx)
    shields = tuple(lc.conductors[i].name for i in lc.shield_idx)
    n = len(names)
    if n == 0:
        raise ValueError("the source model needs at least one phase conductor")
    z_pul = np.asarray(lc.z_phase_ohm_per_m, dtype=complex)
    y_pul = np.asarray(lc.y_phase_s_per_m, dtype=complex) if model.charging else np.zeros((n, n), dtype=complex)
    length = float(model.line_length_m)
    z_line = z_pul * length
    y_line = y_pul * length
    t1, t2 = model.terminal_1, model.terminal_2
    e1, e2 = t1.emf_v(n), t2.emf_v(n)
    zt1 = None if t1.is_open else t1.impedance_matrix(n)
    zt2 = None if t2.is_open else t2.impedance_matrix(n)
    notes: list[str] = []
    if model.charging:
        limit = NOMINAL_PI_LENGTH_M * NOMINAL_PI_FREQUENCY_HZ / float(frequency_hz)
        if length > limit:
            notes.append(f"nominal pi validity: the line is {length / 1e3:g} km, beyond the about 80 km (at 60 Hz; {limit / 1e3:.4g} km at {frequency_hz:g} Hz) where the lumped half-and-half charging model holds to a fraction of a percent (Grainger and Stevenson, chapter 6); the distributed-parameter correction is not applied, the terminal and fault currents carry that error")
        i_pre, v1, v2 = _steady_state_pi(z_line, 0.5 * y_line, e1, e2, zt1, zt2, notes)
    else:
        i_pre, v1, v2 = _steady_state_series(z_line, e1, e2, zt1, zt2, notes)
    y2 = 0.5 * y_line
    i_c1, i_c2 = y2 @ v1, y2 @ v2
    kwargs: dict = {"i_terminal_1_a": _terminal_current(zt1, i_pre + i_c1), "i_terminal_2_a": _terminal_current(zt2, i_pre - i_c2), "i_charging_1_a": i_c1, "i_charging_2_a": i_c2}
    if model.is_fault:
        if model.faulted_phase not in names:
            raise ValueError(f"faulted_phase {model.faulted_phase!r} is not a phase conductor of the circuit ({', '.join(names)})")
        k = names.index(model.faulted_phase)
        x_f = float(model.fault_chainage_m)
        z_f = complex(model.fault_impedance_ohm)
        z_a, z_b = z_pul * x_f, z_pul * (length - x_f)
        ya2, yb2 = 0.5 * y_pul * x_f, 0.5 * y_pul * (length - x_f)
        if model.fault_solve == "full":
            i1, i2, v_node, i_f = _fault_full(z_a, z_b, ya2, yb2, k, z_f, e1, e2, zt1, zt2)
            notes.append("full phase-domain fault solve: all phase currents and the fault-node voltages re-solved with the fault (KVL on both sections, KCL at the fault node)")
        else:
            i1, i2, v_node, i_f = _fault_frozen(z_a, z_b, k, z_f, e1, e2, zt1, zt2, i_pre)
            if np.any(i_pre != 0.0):
                notes.append("frozen_prefault: unfaulted phases carry the pre-fault steady-state current (the series-only comparison model, a few percent off on I_f with a heavy pre-fault load)")
            else:
                notes.append("frozen_prefault: unfaulted phases carry no current (no pre-fault load); exact for the radial unloaded line")
        v1 = v_node + z_a @ i1
        v2 = v_node + z_b @ i2
        i_c1, i_c2, i_cf = ya2 @ v1, yb2 @ v2, (ya2 + yb2) @ v_node
        notes.append(
            "the LEF faulted-phase current is the total I_1 + I_2 unless shield model"
            " 'fault_ladder' resolves the split along the line"
        )
        kwargs = {
            "i_terminal_1_a": _terminal_current(zt1, i1 + i_c1),
            "i_terminal_2_a": _terminal_current(zt2, i2 + i_c2),
            "i_charging_1_a": i_c1,
            "i_charging_2_a": i_c2,
            "i_section_1_a": i1,
            "i_section_2_a": i2,
            "v_fault_node_v": v_node,
            "i_charging_fault_a": i_cf,
            "i_fault_branch_a": complex(i_f),
            "v_fault_v": complex(z_f * i_f),
        }
        if model.charging:
            notes.append(f"charging: the faulted phase's lumped charging at the fault node, {abs(i_cf[k]):.3g} A, is the phasor difference between I_1 + I_2 ({abs(i1[k] + i2[k]):.6g} A, handed to the engine and the ladder) and the current through Z_f ({abs(i_f):.6g} A)")
    if t1.is_open or t2.is_open:
        which = "terminal 1" if t1.is_open else "terminal 2"
        notes.append(f"{which} is open: its terminal current is exactly zero and the charging share there is undefined (reported as null); the half pi at that end is fed from the line")
    return SourceSolution(
        model=model,
        frequency_hz=float(frequency_hz),
        phase_names=names,
        shield_names=shields,
        z_line_ohm=z_line,
        z_terminal_1_ohm=zt1,
        z_terminal_2_ohm=zt2,
        emf_1_v=e1,
        emf_2_v=e2,
        phase_currents_a=i_pre,
        v_terminal_1_v=np.asarray(v1, dtype=complex),
        v_terminal_2_v=np.asarray(v2, dtype=complex),
        shield_factors=np.asarray(lc.shield_current_factors, dtype=complex),
        y_line_s=y_line,
        notes=notes,
        **kwargs,
    )


# --------------------------------------------------------------------------------------
# Cross-section from the case conductors
# --------------------------------------------------------------------------------------
def cross_section(conductors: list[em.Conductor]) -> list[pul.LineConductor]:
    """Line conductors of the energized circuit: lateral position of every phase and shield from its
    first polyline vertex relative to the first phase conductor's direction, height from the same
    vertex (the line is taken as uniform along its length, as in the ladder solve)."""
    phases = [c for c in conductors if c.kind == "phase"]
    shields = [c for c in conductors if c.kind in SHIELD_KINDS]
    if not phases:
        raise ValueError("the source model needs at least one phase conductor")
    ref = phases[0]
    p0 = ref.geometry.points_m[0, :2]
    tan = ref.geometry.points_m[1, :2] - p0
    nrm = np.array([-tan[1], tan[0]]) / max(float(np.linalg.norm(tan)), 1e-300)
    out = []
    for c in phases + shields:
        lateral = float(np.dot(c.geometry.points_m[0, :2] - p0, nrm))
        z = float(c.geometry.points_m[0, 2])
        out.append(pul.LineConductor(c.name, lateral, z, c.radius_m, c.gmr_m, sigma_s_per_m=c.material.sigma_c_s_per_m, mu_r=c.material.mu_r, kind="phase" if c.kind == "phase" else "shield"))
    return out


def solve_for_conductors(model: SourceModel, conductors: list[em.Conductor], frequency_hz: float, rho_ohm_m: float, method: EarthModel = "carson_clem") -> SourceSolution:
    """Build the line constants of the case cross-section and solve the source model on them."""
    lc = pul.line_constants(cross_section(conductors), frequency_hz, rho_ohm_m, method)
    return solve_source(model, lc, frequency_hz)


__all__ = ["Terminal", "SourceModel", "SourceSolution", "sequence_to_phase", "solve_source", "cross_section", "solve_for_conductors", "FAULT_SOLVES"]
