"""Mitigation elements of the inductive LEF engine (Phase 8 part 2).

Three element kinds, all placed by pipe chainage (metres from the pipe start):

``DistributedRibbon`` (zinc ribbon or gradient control wire, model ``distributed``)
    The ribbon is continuously bonded to the pipe over [start_m, end_m] and its own series
    impedance is neglected, so it adds a per-unit-length conductance to remote earth to the coating
    admittance: ``Y'(x) = Y_coating + g_m``. ``g_m`` comes from exactly one of a given conductance,
    the resistance to earth of the whole element (``g_m = 1 / (R L)``) or the ribbon geometry
    through Sunde's horizontal-wire formula (Sunde, Earth Conduction Effects in Transmission
    Systems, 1949; also IEEE Std 80 Table 7 / Dwight 1936)::

        R = rho / (pi L) (ln(2 L / sqrt(2 a h)) - 1),    g_m = 1 / (R L)

    with the soil resistivity at the ribbon depth taken from the case soil model (or an explicit
    ``rho_ohm_m``). The element current to earth is ``int g_m V(x) dx`` over its range.

``CoupledRibbon`` (model ``coupled``)
    The ribbon is a second bare line parallel to the pipe at horizontal offset ``offset_m`` (signed,
    positive to the left of the pipe direction, the convention of ``RowSection.lateral_offset_m``)
    and depth ``depth_m``. Its series impedance is ``Z_int(solid round, sigma_c, mu_r) + Z_earth``
    (``impedance.self_impedance`` with the case earth-return method), its shunt conductance comes
    from the same sources as above, and it is connected to the pipe by bond branches of
    ``bond_resistance_ohm`` at ``bond_chainages_m``. The ribbon receives the driving EMF of the
    phase and shield conductors from its own position, and pipe and ribbon are coupled through
    their mutual impedance in the exact two-conductor pi equivalent of ``network.solve_coupled_lines``
    (``mutual_coupling=False`` is a diagnostic switch that drops that mutual term). The mutual
    impedance is the thin-wire (Carson) value at the centre-to-centre distance
    ``hypot(offset_m, depth_m - pipe depth)``, which is only meaningful outside the pipe steel, so
    that distance must exceed the pipe radius plus the ribbon radius (``check_mitigation``). The
    ribbon conductance must be positive: with ``g = 0`` the 2 x 2 admittance matrix is singular.

``Decoupler`` (solid-state decoupler, polarization cell or any discrete ground)
    A shunt branch of ``resistance_ohm`` (the grounding electrode resistance) to remote earth at
    ``chainage_m``; at power frequency the device conducts. It uses the ``grounds`` path of the
    network solve, so a decoupler at the pipe start or end equals a ``Termination`` ground of the
    same resistance. With a ``RodSpec`` the electrode is a vertical rod beside the pipe: the
    inductive solve sees ``resistance_ohm`` = device resistance + the rod's LF MoM resistance
    (``electrode_resistance_ohm``), the coupled conductive solve (``engine.coupled``) keeps the rod
    as a leaking element in the earth potential field behind the device resistance.

``Appurtenance`` (Phase 9b item C: test station, valve, any touchable metal bonded to the pipe)
    Bonded to the pipe at ``chainage_m``. ``resistance_ohm`` is the resistance to remote earth of
    its lumped ground when it has no electrode geometry, or the lead and device resistance between
    the pipe and its electrode when ``electrode`` is given (0 = direct bond). With neither it is
    ungrounded and its touch voltage is |V_pipe(x) - phi(grade)|, the superposition's touch
    convention. In the inductive solve a grounded appurtenance is a discrete ground of
    ``total_resistance_ohm`` (lumped value, or resistance plus the electrode's LF MoM resistance).

``RodSpec`` places a vertical rod at a pipe chainage: ``offset_m`` to the left of the pipe
direction (the sign convention of ``RowSection.lateral_offset_m``), top at ``depth_m`` below
grade, ``length_m`` down, ``radius_m``; ``rod_polyline`` builds its geometry on the pipe polyline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from emitool.engine import models as em
from emitool.engine.geometry import Polyline
from emitool.engine.grounding.greens import horizontal_wire_resistance_sunde
from emitool.engine.lines import tl

_TOL = 1e-9


# --------------------------------------------------------------------------------------
# Conductance to earth of a ribbon
# --------------------------------------------------------------------------------------
def rho_at_depth(soil: em.SoilModel, depth_m: float) -> float:
    """Resistivity of the soil layer that contains ``depth_m`` (an interface belongs to the layer below)."""
    depth = float(depth_m)
    for k, bottom in enumerate(soil.interface_depths_m):
        if depth < bottom:
            return float(soil.rho[k])
    return float(soil.rho[-1])


def ribbon_conductance(
    length_m: float,
    conductance_s_per_m: float | None = None,
    resistance_to_earth_ohm: float | None = None,
    radius_m: float | None = None,
    depth_m: float | None = None,
    rho_ohm_m: float | None = None,
) -> tuple[float, str]:
    """(g_m in S/m, source) from exactly one of: a given conductance (``"conductance_s_per_m"``), the
    whole-element resistance to earth (``"resistance_to_earth_ohm"``, g = 1/(R L)) or the geometry
    through Sunde's horizontal-wire resistance (``"sunde"``, needs radius, depth and resistivity)."""
    if length_m <= 0.0:
        raise ValueError("ribbon length must be > 0")
    given = conductance_s_per_m is not None
    by_r = resistance_to_earth_ohm is not None
    by_geom = radius_m is not None or depth_m is not None
    if int(given) + int(by_r) + int(by_geom) != 1:
        raise ValueError("ribbon conductance: give exactly one of conductance_s_per_m, resistance_to_earth_ohm, or the geometry radius_m + depth_m")
    if given:
        if conductance_s_per_m <= 0.0:
            raise ValueError("conductance_s_per_m must be > 0")
        return float(conductance_s_per_m), "conductance_s_per_m"
    if by_r:
        if resistance_to_earth_ohm <= 0.0:
            raise ValueError("resistance_to_earth_ohm must be > 0")
        return 1.0 / (float(resistance_to_earth_ohm) * length_m), "resistance_to_earth_ohm"
    if radius_m is None or depth_m is None:
        raise ValueError("ribbon geometry needs both radius_m and depth_m")
    if rho_ohm_m is None:
        raise ValueError("ribbon geometry needs the soil resistivity at the ribbon depth (rho_ohm_m or the case soil model)")
    r = horizontal_wire_resistance_sunde(float(rho_ohm_m), length_m, float(radius_m), float(depth_m))
    if r <= 0.0:
        raise ValueError("Sunde's formula gives a non-positive resistance: the ribbon is too short for its radius and depth")
    return 1.0 / (r * length_m), "sunde"


def bond_chainages(start_m: float, end_m: float, spacing_m: float) -> tuple[float, ...]:
    """Bonds every ``spacing_m`` from ``start_m``, both ends included."""
    if spacing_m <= 0.0:
        raise ValueError("bond_spacing_m must be > 0")
    x = list(np.arange(start_m, end_m - _TOL, spacing_m))
    x.append(end_m)
    return tuple(float(v) for v in x)


# --------------------------------------------------------------------------------------
# Engine dataclasses
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class RodSpec:
    """Vertical rod beside the pipe: ``offset_m`` left of the pipe direction, top ``depth_m``
    below grade, ``length_m`` down, ``radius_m``."""

    length_m: float
    radius_m: float
    depth_m: float
    offset_m: float

    def __post_init__(self) -> None:
        if self.length_m <= 0.0 or self.radius_m <= 0.0 or self.depth_m < 0.0:
            raise ValueError("a rod needs length_m > 0, radius_m > 0 and depth_m >= 0")
        if self.offset_m == 0.0:
            raise ValueError("a rod needs a non-zero offset_m from the pipe centre line")


def pipe_point_and_left_normal(pipe: Polyline, chainage_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Pipe centre-line point at ``chainage_m`` and the horizontal unit normal to the left of the
    pipe direction (the sign convention of ``RowSection.lateral_offset_m``)."""
    c = pipe.chainage_m
    x = float(np.clip(chainage_m, c[0], c[-1]))
    pt = np.array([np.interp(x, c, pipe.points_m[:, k]) for k in range(3)])
    k = int(np.clip(np.searchsorted(c, x, side="right") - 1, 0, pipe.n_points - 2))
    d = pipe.points_m[k + 1, :2] - pipe.points_m[k, :2]
    d = d / max(float(np.linalg.norm(d)), 1e-300)
    return pt, np.array([-d[1], d[0], 0.0])


def rod_polyline(pipe: Polyline, chainage_m: float, rod: RodSpec) -> Polyline:
    """Geometry of a rod of ``rod`` beside the pipe at ``chainage_m``."""
    pt, left = pipe_point_and_left_normal(pipe, chainage_m)
    top = np.array([pt[0], pt[1], 0.0]) + rod.offset_m * left
    top[2] = -rod.depth_m
    bottom = top.copy()
    bottom[2] = -(rod.depth_m + rod.length_m)
    return Polyline(np.vstack([top, bottom]))


def electrode_resistance_ohm(geometry: Polyline, radius_m: float, soil: em.SoilModel, max_segment_m: float, n_gauss: int) -> float:
    """LF MoM resistance to remote earth of a lone bare electrode in the case soil (the tool's own
    ``mom.solve_grounding``; a rod lands within a few percent of Dwight's closed form)."""
    from emitool.engine.grounding import mom

    sol = mom.solve_grounding([mom.Electrode("electrode", geometry, radius_m)], soil, injection_a=1.0, max_segment_m=max_segment_m, n_gauss=n_gauss)
    return float(sol.resistance_ohm)


@dataclass(frozen=True)
class DistributedRibbon:
    """``radius_m``, ``depth_m`` and ``offset_m`` place the ribbon for the coupled conductive solve
    (``engine.coupled``), where it is a bare wire in the earth potential field; the inductive
    distributed model uses the conductance only."""

    name: str
    start_m: float
    end_m: float
    conductance_s_per_m: float
    conductance_source: str = "conductance_s_per_m"
    radius_m: float | None = None
    depth_m: float | None = None
    offset_m: float | None = None

    @property
    def kind(self) -> str:
        return "ribbon"

    @property
    def model(self) -> str:
        return "distributed"

    @property
    def length_m(self) -> float:
        return self.end_m - self.start_m

    @property
    def has_position(self) -> bool:
        return self.radius_m is not None and self.depth_m is not None and self.offset_m is not None


@dataclass(frozen=True)
class CoupledRibbon:
    name: str
    start_m: float
    end_m: float
    conductance_s_per_m: float
    radius_m: float
    depth_m: float
    offset_m: float
    sigma_c_s_per_m: float
    mu_r: float
    bond_resistance_ohm: float
    bond_chainages_m: tuple[float, ...] = ()
    bond_spacing_m: float | None = None
    conductance_source: str = "conductance_s_per_m"
    mutual_coupling: bool = True

    def __post_init__(self) -> None:
        if self.bond_spacing_m is not None:
            if self.bond_chainages_m:
                raise ValueError(f"ribbon {self.name!r}: give bond_chainages_m or bond_spacing_m, not both")
            object.__setattr__(self, "bond_chainages_m", bond_chainages(self.start_m, self.end_m, self.bond_spacing_m))
        object.__setattr__(self, "bond_chainages_m", tuple(sorted(float(x) for x in self.bond_chainages_m)))
        if not self.bond_chainages_m:
            raise ValueError(f"ribbon {self.name!r}: a coupled ribbon needs at least one bond (bond_chainages_m or bond_spacing_m)")

    @property
    def kind(self) -> str:
        return "ribbon"

    @property
    def model(self) -> str:
        return "coupled"

    @property
    def length_m(self) -> float:
        return self.end_m - self.start_m

    @property
    def bonds(self) -> tuple[tuple[float, float], ...]:
        return tuple((x, float(self.bond_resistance_ohm)) for x in self.bond_chainages_m)


@dataclass(frozen=True, eq=False)
class Decoupler:
    """``resistance_ohm`` is the total resistance to remote earth seen by the inductive solve.
    With an ``electrode`` (a rod of ``rod`` at ``chainage_m``) that total is
    ``device_resistance_ohm + electrode_resistance_ohm`` (the loader resolves it) and the coupled
    conductive solve keeps the electrode in the earth potential field."""

    name: str
    chainage_m: float
    resistance_ohm: float
    rod: RodSpec | None = None
    electrode: Polyline | None = None
    electrode_radius_m: float | None = None
    device_resistance_ohm: float | None = None
    electrode_resistance_ohm: float | None = None

    @property
    def kind(self) -> str:
        return "decoupler"

    @property
    def model(self) -> str:
        return ""


@dataclass(frozen=True, eq=False)
class Appurtenance:
    """Touchable metal bonded to the pipe at ``chainage_m`` (module notes)."""

    name: str
    chainage_m: float
    resistance_ohm: float | None = None
    electrode: Polyline | None = None
    electrode_radius_m: float | None = None
    rod: RodSpec | None = None
    electrode_resistance_ohm: float | None = None

    def __post_init__(self) -> None:
        if self.electrode is None:
            if self.resistance_ohm is not None and self.resistance_ohm <= 0.0:
                raise ValueError(f"appurtenance {self.name!r}: without an electrode, resistance_ohm is the resistance to remote earth and must be > 0 (omit it for an ungrounded appurtenance)")
        else:
            if self.electrode_radius_m is None or self.electrode_radius_m <= 0.0:
                raise ValueError(f"appurtenance {self.name!r}: an electrode needs electrode_radius_m > 0")
            if self.resistance_ohm is not None and self.resistance_ohm < 0.0:
                raise ValueError(f"appurtenance {self.name!r}: resistance_ohm must be >= 0")
            if self.electrode_resistance_ohm is None or self.electrode_resistance_ohm <= 0.0:
                raise ValueError(f"appurtenance {self.name!r}: an electrode needs its resolved electrode_resistance_ohm (electrode_resistance_ohm())")

    @property
    def grounded(self) -> bool:
        return self.electrode is not None or self.resistance_ohm is not None

    @property
    def total_resistance_ohm(self) -> float | None:
        """Resistance to remote earth for the inductive solve: the lumped value, or lead plus
        electrode; ``None`` when ungrounded."""
        if self.electrode is not None:
            return float(self.resistance_ohm or 0.0) + float(self.electrode_resistance_ohm)
        return None if self.resistance_ohm is None else float(self.resistance_ohm)


MitigationElement = DistributedRibbon | CoupledRibbon | Decoupler


def check_appurtenances(apps, pipe_length_m: float) -> None:
    names = [a.name for a in apps]
    if len(set(names)) != len(names):
        raise ValueError(f"appurtenance names must be unique; got {names}")
    for a in apps:
        if a.chainage_m < -_TOL or a.chainage_m > pipe_length_m + _TOL:
            raise ValueError(f"appurtenance {a.name!r}: chainage_m = {a.chainage_m:g} m lies outside the pipe (0 to {pipe_length_m:g} m)")


def pipe_depths_in_range(pipe_chainage_m, pipe_depth_m, start_m: float, end_m: float) -> np.ndarray:
    """Pipe depths (positive, metres) that matter for a ribbon over [start_m, end_m]: the depth
    interpolated at both ends of the range and every pipe vertex strictly inside it."""
    c = np.asarray(pipe_chainage_m, dtype=float)
    d = np.asarray(pipe_depth_m, dtype=float)
    inner = d[(c > start_m) & (c < end_m)]
    ends = np.interp([start_m, end_m], c, d)
    return np.concatenate([ends, inner])


def coupled_ribbon_clearance_m(ribbon: CoupledRibbon, pipe_depths_m) -> float:
    """Smallest centre-to-centre distance between the ribbon and the pipe axis over the pipe
    depths given (``hypot(offset_m, depth_m - pipe depth)``)."""
    d = np.atleast_1d(np.asarray(pipe_depths_m, dtype=float))
    return float(np.min(np.hypot(ribbon.offset_m, ribbon.depth_m - d)))


def check_mitigation(elements, pipe_length_m: float, pipe_radius_m: float | None = None, pipe_depth_m=None) -> None:
    """Names unique, every chainage inside the pipe [0, L], ribbon ranges ordered, bonds in range,
    coupled ribbons with a positive conductance and, when the pipe radius and depth are given,
    outside the pipe steel: ``hypot(offset_m, depth_m - pipe depth) > pipe_radius_m + radius_m``.

    ``pipe_depth_m`` is a positive depth (metres below grade), an array of depths, or a pair
    ``(chainage_m, depth_m)`` of arrays describing the pipe profile, in which case the depths
    inside each ribbon's range are checked (``pipe_depths_in_range``).
    """
    names = [e.name for e in elements]
    if len(set(names)) != len(names):
        raise ValueError(f"mitigation element names must be unique; got {names}")
    for e in elements:
        if isinstance(e, Decoupler):
            if e.resistance_ohm <= 0.0:
                raise ValueError(f"decoupler {e.name!r}: resistance_ohm must be > 0")
            if e.chainage_m < -_TOL or e.chainage_m > pipe_length_m + _TOL:
                raise ValueError(f"decoupler {e.name!r}: chainage_m = {e.chainage_m:g} m lies outside the pipe (0 to {pipe_length_m:g} m)")
            continue
        if e.end_m <= e.start_m:
            raise ValueError(f"ribbon {e.name!r}: end_m ({e.end_m:g} m) must exceed start_m ({e.start_m:g} m)")
        if e.start_m < -_TOL or e.end_m > pipe_length_m + _TOL:
            raise ValueError(f"ribbon {e.name!r}: [{e.start_m:g}, {e.end_m:g}] m lies outside the pipe (0 to {pipe_length_m:g} m)")
        if e.conductance_s_per_m < 0.0:
            raise ValueError(f"ribbon {e.name!r}: conductance must be >= 0 (0 is the unmitigated limit)")
        if isinstance(e, DistributedRibbon):
            given = [v for v in (e.radius_m, e.depth_m, e.offset_m) if v is not None]
            if given and not e.has_position:
                raise ValueError(f"ribbon {e.name!r}: a ribbon position needs radius_m, depth_m and offset_m together")
            if e.has_position:
                if e.radius_m <= 0.0 or e.depth_m <= 0.0:
                    raise ValueError(f"ribbon {e.name!r}: radius_m and depth_m must be > 0")
                if e.offset_m == 0.0:
                    raise ValueError(f"ribbon {e.name!r}: offset_m must be non-zero (the ribbon cannot occupy the pipe centre line)")
                if pipe_radius_m is not None and pipe_depth_m is not None:
                    depths = pipe_depths_in_range(pipe_depth_m[0], pipe_depth_m[1], e.start_m, e.end_m) if isinstance(pipe_depth_m, tuple) else np.atleast_1d(np.asarray(pipe_depth_m, dtype=float))
                    clearance = float(np.min(np.hypot(e.offset_m, e.depth_m - depths)))
                    needed = float(pipe_radius_m) + float(e.radius_m)
                    if clearance <= needed:
                        raise ValueError(f"ribbon {e.name!r}: offset_m = {e.offset_m:g} m, depth_m = {e.depth_m:g} m puts the ribbon centre {clearance:.4g} m from the pipe axis, inside the pipe steel: the centre distance must exceed the pipe radius plus the ribbon radius ({pipe_radius_m:g} + {e.radius_m:g} = {needed:.4g} m)")
        if isinstance(e, CoupledRibbon):
            if e.conductance_s_per_m <= 0.0:
                raise ValueError(f"ribbon {e.name!r}: a coupled ribbon needs conductance_s_per_m > 0 (with g = 0 the pipe-ribbon admittance matrix is singular; use model='distributed' with g = 0 for the unmitigated limit)")
            if e.depth_m <= 0.0 or e.radius_m <= 0.0:
                raise ValueError(f"ribbon {e.name!r}: depth_m and radius_m must be > 0")
            if e.offset_m == 0.0:
                raise ValueError(f"ribbon {e.name!r}: offset_m must be non-zero (the ribbon cannot occupy the pipe centre line)")
            if pipe_radius_m is not None and pipe_depth_m is not None:
                if isinstance(pipe_depth_m, tuple):
                    depths = pipe_depths_in_range(pipe_depth_m[0], pipe_depth_m[1], e.start_m, e.end_m)
                else:
                    depths = np.atleast_1d(np.asarray(pipe_depth_m, dtype=float))
                clearance = coupled_ribbon_clearance_m(e, depths)
                needed = float(pipe_radius_m) + float(e.radius_m)
                if clearance <= needed:
                    raise ValueError(
                        f"ribbon {e.name!r}: offset_m = {e.offset_m:g} m, depth_m = {e.depth_m:g} m puts the ribbon centre {clearance:.4g} m from the pipe axis, "
                        f"inside the pipe steel: the centre distance must exceed the pipe radius plus the ribbon radius ({pipe_radius_m:g} + {e.radius_m:g} = {needed:.4g} m)"
                    )
            if e.bond_resistance_ohm < 0.0:
                raise ValueError(f"ribbon {e.name!r}: bond_resistance_ohm must be >= 0")
            for x in e.bond_chainages_m:
                if x < e.start_m - _TOL or x > e.end_m + _TOL:
                    raise ValueError(f"ribbon {e.name!r}: bond at {x:g} m lies outside [{e.start_m:g}, {e.end_m:g}] m")
    coupled = sorted((e for e in elements if isinstance(e, CoupledRibbon)), key=lambda e: e.start_m)
    for a, b in zip(coupled, coupled[1:], strict=False):
        if b.start_m < a.end_m - _TOL:
            raise ValueError(f"coupled ribbons {a.name!r} and {b.name!r} overlap; coupled ribbons must not overlap")


def apply_distributed_ribbons(segments: list[tl.Segment], ribbons) -> list[tl.Segment]:
    """Cut the chained segments at every ribbon start and end and add g_m to Y inside each range."""
    ribbons = list(ribbons)
    chained: list[tl.Segment] = []
    pos = 0.0
    for s in segments:
        chained.append(tl.Segment(s.length_m, s.z_ohm_per_m, s.y_s_per_m, s.e_v_per_m, pos, s.label))
        pos += s.length_m
    cuts = sorted({float(x) for r in ribbons for x in (r.start_m, r.end_m)})
    out: list[tl.Segment] = []
    for s in chained:
        inner = [c for c in cuts if s.start_m + _TOL < c < s.end_m - _TOL]
        edges = [s.start_m, *inner, s.end_m]
        for a, b in zip(edges, edges[1:], strict=False):
            mid = 0.5 * (a + b)
            g = sum(r.conductance_s_per_m for r in ribbons if r.start_m - _TOL <= mid <= r.end_m + _TOL)
            out.append(tl.Segment(b - a, s.z_ohm_per_m, s.y_s_per_m + g, s.e_v_per_m, a, s.label))
    return out


# --------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class MitigationElementResult:
    name: str
    kind: str
    model: str
    current_to_earth_a: complex
    start_m: float | None = None
    end_m: float | None = None
    chainage_m: float | None = None
    resistance_ohm: float | None = None
    conductance_s_per_m: float | None = None
    conductance_source: str = ""
    ribbon_x_m: np.ndarray | None = None
    ribbon_v: np.ndarray | None = None
    bond_chainage_m: np.ndarray | None = None
    bond_currents_a: np.ndarray | None = None
    current_to_earth_gross_a: float | None = None
    notes: list[str] = field(default_factory=list)

    def summary(self, profiles: bool = True) -> dict[str, Any]:
        """``current_to_earth_a`` is the net phasor leakage of the element (for a ribbon the
        integral of g V over its range, which cancels for an antisymmetric profile);
        ``current_to_earth_gross_a`` sums the leakage magnitudes of the pieces instead."""
        out: dict[str, Any] = {
            "name": self.name,
            "kind": self.kind,
            "model": self.model,
            "start_m": self.start_m,
            "end_m": self.end_m,
            "chainage_m": self.chainage_m,
            "resistance_ohm": self.resistance_ohm,
            "conductance_s_per_m": self.conductance_s_per_m,
            "conductance_source": self.conductance_source,
            "current_to_earth_a": {"magnitude": float(abs(self.current_to_earth_a)), "angle_deg": float(np.degrees(np.angle(self.current_to_earth_a)))},
            "current_to_earth_gross_a": float(abs(self.current_to_earth_a)) if self.current_to_earth_gross_a is None else float(self.current_to_earth_gross_a),
            "notes": list(self.notes),
        }
        if self.bond_chainage_m is not None:
            out["bonds"] = {
                "chainage_m": [float(v) for v in self.bond_chainage_m],
                "current_a": [float(v) for v in np.abs(self.bond_currents_a)],
                "current_angle_deg": [float(v) for v in np.degrees(np.angle(self.bond_currents_a))],
            }
            out["bond_current_max_a"] = float(np.max(np.abs(self.bond_currents_a))) if self.bond_currents_a.size else 0.0
        if self.ribbon_v is not None:
            out["ribbon_v_max_v"] = float(np.max(np.abs(self.ribbon_v)))
            if profiles:
                out["ribbon_profile"] = {
                    "chainage_m": [float(v) for v in self.ribbon_x_m],
                    "v_mag": [float(v) for v in np.abs(self.ribbon_v)],
                    "v_angle_deg": [float(v) for v in np.degrees(np.angle(self.ribbon_v))],
                }
        return out


def distributed_ribbon_current(solution, ribbon: DistributedRibbon) -> tuple[complex, float]:
    """(net, gross) current to earth of the ribbon. Net: ``int g V dx`` from the segment shunt
    currents, each piece inside the range leaking ``I_start - I_end`` through its total shunt
    admittance ``Y`` (coating plus every ribbon conductance on that piece), of which the fraction
    ``g / Y`` flows through this ribbon. Gross: the sum of the piece magnitudes."""
    total = 0j
    gross = 0.0
    g = ribbon.conductance_s_per_m
    for k, s in enumerate(solution.segments):
        if s.start_m >= ribbon.start_m - _TOL and s.end_m <= ribbon.end_m + _TOL:
            piece = (solution.segment_start_currents[k] - solution.segment_end_currents[k]) * g / s.y_s_per_m
            total += piece
            gross += abs(piece)
    return complex(total), float(gross)


__all__ = [
    "Appurtenance",
    "CoupledRibbon",
    "Decoupler",
    "DistributedRibbon",
    "MitigationElement",
    "MitigationElementResult",
    "RodSpec",
    "apply_distributed_ribbons",
    "bond_chainages",
    "check_appurtenances",
    "check_mitigation",
    "coupled_ribbon_clearance_m",
    "distributed_ribbon_current",
    "electrode_resistance_ohm",
    "pipe_depths_in_range",
    "pipe_point_and_left_normal",
    "rho_at_depth",
    "ribbon_conductance",
    "rod_polyline",
]
