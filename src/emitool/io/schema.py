"""Case-file schema (design Section 3).

TOML authored -> pydantic validated -> JSON Schema (agent tool-calling) and canonical JSON
(hashed for provenance). Field names carry units as suffixes (``_m``, ``_ohm_m``, ``_hz``,
``_a``). Unknown keys are rejected so that an agent-written case cannot silently misspell a
field. No engineering value is defaulted: everything that is project data must be present in
the case file.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    StrictBool,
    ValidationError,
    model_validator,
)

SCHEMA_VERSION = "0.1"

AnalysisMode = Literal["soil_inversion", "lf_grounding", "inductive_lef", "freq_grounding", "fault_combined", "fault_distribution", "em_fields", "transient"]
FULLWAVE_MODES = ("em_fields", "transient")  # the modes that share the full-wave requirements (uniform soil with eps_r, an explicit sweep, one injection)
ConductorKind = Literal["phase", "shield", "neutral", "pipe", "ground_electrode", "mitigation"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)


class Meta(_Strict):
    name: str = Field(min_length=1)
    description: str = ""
    schema_version: Literal["0.1"] = SCHEMA_VERSION


# --------------------------------------------------------------------------------------
# Soil and soundings
# --------------------------------------------------------------------------------------
class Soil(_Strict):
    """Layered soil given directly (a soil inversion result or project data)."""

    model: Literal["uniform", "two_layer", "multilayer"]
    rho_ohm_m: list[PositiveFloat] = Field(min_length=1, description="Layer resistivities, top to bottom")
    thickness_m: list[PositiveFloat] = Field(default_factory=list, description="N-1 thicknesses; bottom is a half-space")
    eps_r: PositiveFloat | None = Field(default=None, description="Relative permittivity of the earth; required by the full-wave modes em_fields and transient (uniform soil), refused elsewhere")

    @model_validator(mode="after")
    def _consistent(self) -> Soil:
        n = len(self.rho_ohm_m)
        expected = {"uniform": 1, "two_layer": 2}.get(self.model)
        if expected is not None and n != expected:
            raise ValueError(f"soil.model={self.model!r} requires {expected} resistivities, got {n}")
        if self.model == "multilayer" and n < 3:
            raise ValueError("soil.model='multilayer' requires at least 3 resistivities")
        if len(self.thickness_m) != n - 1:
            raise ValueError(
                f"soil.thickness_m needs len(rho_ohm_m)-1 = {n - 1} entries, got {len(self.thickness_m)}"
            )
        return self


class SoundingInversion(_Strict):
    """Soil resistivity inversion settings (design 4.1(c))."""

    n_layers: PositiveInt | Literal["auto"] = Field(default="auto", description="Fixed layer count, or 'auto' = BIC selection up to max_layers")
    max_layers: int = Field(default=4, ge=1, le=10)
    method: Literal["trf", "lm", "occam"] = Field(default="trf", description="trf: bounded trust-region; lm: Levenberg-Marquardt; occam: smooth many-layer")
    data_error_pct: PositiveFloat = Field(default=5.0, description="Assumed relative data error used for chi-square, BIC and uncertainties when the sounding carries none")
    multistart: int = Field(default=8, ge=1, le=200, description="Number of perturbed starting models (deterministic, seeded)")
    seed: int = 0
    rho_bounds_ohm_m: tuple[PositiveFloat, PositiveFloat] = (0.1, 1.0e6)
    thickness_bounds_m: tuple[PositiveFloat, PositiveFloat] = (0.01, 1.0e4)
    filter_j0: str = Field(default="gupt_120_1997", description="Hankel J0 digital filter table name")
    filter_j1: str = Field(default="gupt_140_1997", description="Hankel J1 digital filter table name")
    occam_layers: int = Field(default=20, ge=3, le=200)

    @model_validator(mode="after")
    def _bounds(self) -> SoundingInversion:
        if self.rho_bounds_ohm_m[0] >= self.rho_bounds_ohm_m[1]:
            raise ValueError("rho_bounds_ohm_m must be (low, high) with low < high")
        if self.thickness_bounds_m[0] >= self.thickness_bounds_m[1]:
            raise ValueError("thickness_bounds_m must be (low, high) with low < high")
        if isinstance(self.n_layers, int) and self.n_layers > self.max_layers:
            raise ValueError("n_layers must not exceed max_layers")
        return self


class Sounding(_Strict):
    """Measured sounding curve (soil inversion input). Give apparent resistivities or raw V/I readings."""

    array: Literal["wenner", "schlumberger", "general"]
    spacing_m: list[PositiveFloat] | None = Field(default=None, description="Wenner a, or Schlumberger AB/2")
    mn_m: list[PositiveFloat] | PositiveFloat | None = Field(default=None, description="Schlumberger MN (full length); omit for the ideal MN->0 limit")
    rho_a_ohm_m: list[PositiveFloat] | None = None
    v_over_i_ohm: list[PositiveFloat] | None = Field(default=None, description="Raw readings V/I; converted with the geometric factor")
    r_am_m: list[PositiveFloat] | None = None
    r_bm_m: list[PositiveFloat] | None = None
    r_an_m: list[PositiveFloat] | None = None
    r_bn_m: list[PositiveFloat] | None = None
    rel_error_pct: list[PositiveFloat] | PositiveFloat | None = Field(default=None, description="Per-point or uniform relative standard error in percent")
    label: str = ""
    source: str = Field(default="", description="Where the readings come from (project file, report, date); traceability")
    inversion: SoundingInversion = Field(default_factory=SoundingInversion)

    @model_validator(mode="after")
    def _consistent(self) -> Sounding:
        if (self.rho_a_ohm_m is None) == (self.v_over_i_ohm is None):
            raise ValueError("sounding needs exactly one of rho_a_ohm_m or v_over_i_ohm")
        n = len(self.rho_a_ohm_m if self.rho_a_ohm_m is not None else self.v_over_i_ohm)
        if n < 2:
            raise ValueError("a sounding needs at least two readings")

        def _check(name: str, v: Any) -> None:
            if isinstance(v, list) and len(v) != n:
                raise ValueError(f"sounding.{name} must have {n} entries")

        for name in ("spacing_m", "mn_m", "r_am_m", "r_bm_m", "r_an_m", "r_bn_m", "rel_error_pct"):
            _check(name, getattr(self, name))

        if self.array in ("wenner", "schlumberger"):
            if self.spacing_m is None:
                raise ValueError(f"{self.array} sounding requires spacing_m")
            if any(getattr(self, k) is not None for k in ("r_am_m", "r_bm_m", "r_an_m", "r_bn_m")):
                raise ValueError("electrode distances r_*_m are only used with array='general'")
            if self.array == "wenner" and self.mn_m is not None:
                raise ValueError("mn_m applies to Schlumberger soundings only")
            if self.array == "schlumberger" and self.v_over_i_ohm is not None and self.mn_m is None:
                raise ValueError("Schlumberger V/I readings need mn_m to form the geometric factor")
        else:
            if any(getattr(self, k) is None for k in ("r_am_m", "r_bm_m", "r_an_m", "r_bn_m")):
                raise ValueError("general array requires r_am_m, r_bm_m, r_an_m and r_bn_m")
            if self.mn_m is not None:
                raise ValueError("mn_m is not used with array='general'")
        return self


# --------------------------------------------------------------------------------------
# Conductors, energization, analysis
# --------------------------------------------------------------------------------------
class Frequency(_Strict):
    fundamental_hz: PositiveFloat = 60.0
    harmonics_hz: list[PositiveFloat] = Field(default_factory=list)
    sweep_hz: list[PositiveFloat] = Field(default_factory=list, description="em_fields and transient: explicit list of frequencies of the harmonic-impedance sweep (required there, refused elsewhere)")


class Material(_Strict):
    sigma_c: PositiveFloat = Field(description="Conductor conductivity, S/m")
    mu_r: PositiveFloat = 1.0


class RibbonMaterial(_Strict):
    """Metal of a coupled mitigation ribbon. Both values are engineering inputs and must be stated
    (zinc ribbon: sigma_c about 1.67e7 S/m, mu_r = 1; a galvanized steel gradient control wire has
    a steel core with mu_r well above 1, so no default is offered)."""

    sigma_c: PositiveFloat = Field(description="Ribbon conductivity, S/m")
    mu_r: PositiveFloat = Field(description="Relative permeability of the ribbon metal (zinc 1.0)")


class Coating(_Strict):
    resistance_ohm_m2: PositiveFloat
    thickness_m: PositiveFloat
    eps_r: PositiveFloat


class InlineGeometry(_Strict):
    points_m: list[list[float]] = Field(min_length=2)

    @model_validator(mode="after")
    def _xyz(self) -> InlineGeometry:
        for p in self.points_m:
            if len(p) != 3:
                raise ValueError("each geometry point must be [x, y, z] in metres")
        return self


class GridGeometry(_Strict):
    """Rectangular mesh of straight buried conductors (expanded into one polyline per line)."""

    x_min_m: float
    x_max_m: float
    y_min_m: float
    y_max_m: float
    spacing_x_m: PositiveFloat
    spacing_y_m: PositiveFloat
    depth_m: PositiveFloat

    @model_validator(mode="after")
    def _extent(self) -> GridGeometry:
        if self.x_max_m <= self.x_min_m or self.y_max_m <= self.y_min_m:
            raise ValueError("grid extents must have max > min")
        return self


class Conductor(_Strict):
    name: str = Field(min_length=1)
    kind: ConductorKind
    radius_m: PositiveFloat
    gmr_m: PositiveFloat
    geometry: InlineGeometry | None = None
    geometry_file: str | None = Field(default=None, description="x,y,z CSV sidecar relative to the case file")
    geometry_grid: GridGeometry | None = Field(default=None, description="Rectangular grid of buried conductors (ground electrodes)")
    material: Material
    coating: Coating | None = None
    wall_thickness_m: PositiveFloat | None = Field(default=None, description="Pipe wall (needed by the tubular internal-impedance model)")

    @model_validator(mode="after")
    def _consistent(self) -> Conductor:
        sources = [s for s in (self.geometry, self.geometry_file, self.geometry_grid) if s is not None]
        if len(sources) != 1:
            raise ValueError(f"conductor {self.name!r}: give exactly one of geometry, geometry_file or geometry_grid")
        if self.geometry_grid is not None and self.kind not in ("ground_electrode", "mitigation"):
            raise ValueError(f"conductor {self.name!r}: geometry_grid is for ground electrodes")
        if self.coating is not None and self.kind != "pipe":
            raise ValueError(f"conductor {self.name!r}: coating is only valid for kind='pipe'")
        if self.wall_thickness_m is not None and self.kind != "pipe":
            raise ValueError(f"conductor {self.name!r}: wall_thickness_m is only valid for kind='pipe'")
        if self.wall_thickness_m is not None and self.wall_thickness_m >= self.radius_m:
            raise ValueError(f"conductor {self.name!r}: wall_thickness_m must be smaller than radius_m")
        if self.gmr_m > self.radius_m:
            raise ValueError(f"conductor {self.name!r}: gmr_m must not exceed radius_m")
        return self


class Termination(_Strict):
    conductor: str
    at: Literal["start", "end"] | NonNegativeFloat = Field(description="'start', 'end', or chainage in metres")
    type: Literal["ground", "open", "insulating_joint"] = "ground"
    shunt_resistance_ohm: PositiveFloat | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Termination:
        if self.type == "ground" and self.shunt_resistance_ohm is None:
            raise ValueError("termination type='ground' requires shunt_resistance_ohm")
        if self.type != "ground" and self.shunt_resistance_ohm is not None:
            raise ValueError(f"termination type={self.type!r} must not set shunt_resistance_ohm")
        return self


class PhasorCurrent(_Strict):
    conductor: str
    magnitude_a: NonNegativeFloat
    angle_deg: float = 0.0


class Fault(_Strict):
    faulted_phase: str
    total_fault_a: PositiveFloat | None = Field(default=None, description="Total fault current; omitted only when [energization.source] solves it")
    split_factor: float = Field(gt=0.0, le=1.0, description="IEEE 367 earth-return portion; a case input, never defaulted")


class Impedance(_Strict):
    """Complex impedance in ohms written as resistance and reactance."""

    r: NonNegativeFloat
    x: float

    @property
    def value(self) -> complex:
        return complex(self.r, self.x)


class SourceTerminal(_Strict):
    """One terminal of the energized circuit: a balanced positive-sequence Thevenin source
    (phase EMF V_ll / sqrt(3) at 0, -120, +120 degrees in the case order of the phase conductors)
    behind a per-phase impedance or a sequence pair, a grounded-wye load per phase, or open."""

    kind: Literal["source", "load", "open"]
    voltage_kv_ll: PositiveFloat | None = Field(default=None, description="Line-to-line source voltage, kV")
    angle_deg: float | None = Field(default=None, description="Angle of phase a of this source, degrees; required when both terminals are sources (the angle difference sets the power transfer and is never defaulted); a lone source may omit it and is then the phase reference at 0 deg, recorded in the notes")
    z_source_ohm: Impedance | None = Field(default=None, description="Per-phase source impedance")
    z1_ohm: Impedance | None = Field(default=None, description="Positive-sequence source impedance (with z0_ohm)")
    z0_ohm: Impedance | None = Field(default=None, description="Zero-sequence source impedance (with z1_ohm)")
    load_impedance_ohm: Impedance | None = Field(default=None, description="Load per phase, grounded wye")

    @model_validator(mode="after")
    def _consistent(self) -> SourceTerminal:
        if self.kind == "source":
            if self.voltage_kv_ll is None:
                raise ValueError("terminal kind='source' needs voltage_kv_ll")
            per_phase = self.z_source_ohm is not None
            seq = (self.z1_ohm is not None, self.z0_ohm is not None)
            if per_phase and any(seq):
                raise ValueError("give z_source_ohm or the pair z1_ohm and z0_ohm, not both")
            if not per_phase and not all(seq):
                raise ValueError("terminal kind='source' needs z_source_ohm or both z1_ohm and z0_ohm")
            if self.load_impedance_ohm is not None:
                raise ValueError("a source terminal does not take load_impedance_ohm")
        elif self.kind == "load":
            if self.load_impedance_ohm is None:
                raise ValueError("terminal kind='load' needs load_impedance_ohm")
            if any(v is not None for v in (self.voltage_kv_ll, self.angle_deg, self.z_source_ohm, self.z1_ohm, self.z0_ohm)):
                raise ValueError("a load terminal takes load_impedance_ohm only")
        elif any(v is not None for v in (self.voltage_kv_ll, self.angle_deg, self.z_source_ohm, self.z1_ohm, self.z0_ohm, self.load_impedance_ohm)):
            raise ValueError("terminal kind='open' takes no voltage or impedance")
        return self


class Source(_Strict):
    """Voltage-and-impedance energization: the phase currents follow from the circuit between the
    two terminals instead of being entered (docs/source_model.md)."""

    model: Literal["voltage_impedance"]
    line_length_m: PositiveFloat | None = Field(default=None, description="Terminal-to-terminal length; omit to use the first phase polyline length (recorded in the summary)")
    terminal_1: SourceTerminal
    terminal_2: SourceTerminal
    faulted_phase: str | None = Field(default=None, description="Fault mode: defaults to energization.fault.faulted_phase")
    fault_chainage_m: NonNegativeFloat | None = Field(default=None, description="Fault position from terminal 1; or fault_at; or the [fault_ladder] fault tower")
    fault_at: Literal["terminal_1", "terminal_2"] | None = None
    fault_impedance_ohm: Impedance | None = Field(default=None, description="Fault mode: fault impedance (r = 0, x = 0 for a bolted fault)")
    fault_solve: Literal["full", "frozen_prefault"] = Field(default="full", description="Fault mode: 'full' solves the coupled phase-domain system directly (every phase current and the fault-node voltages re-solved with the fault; the documented default), 'frozen_prefault' keeps the unfaulted phases at their pre-fault current (the series-only comparison model, needs charging = false)")
    charging: StrictBool = Field(default=True, description="Include the line's shunt admittance (j omega C per metre from the line constants) as a nominal pi per section, half at each end; the documented default. false solves the series loop only. The LEF engine receives the series currents either way; charging changes the terminal and fault currents")

    @model_validator(mode="after")
    def _consistent(self) -> Source:
        if self.terminal_1.kind != "source" and self.terminal_2.kind != "source":
            raise ValueError("energization.source: at least one terminal must be a source")
        if self.fault_solve == "frozen_prefault" and self.charging:
            raise ValueError("energization.source: fault_solve = 'frozen_prefault' is the series-only comparison model, set charging = false with it (fault_solve = 'full' takes the charging current)")
        if self.terminal_1.kind == "source" and self.terminal_2.kind == "source" and (self.terminal_1.angle_deg is None or self.terminal_2.angle_deg is None):
            raise ValueError("energization.source: with sources at both terminals give angle_deg at both (their difference sets the pre-fault power transfer and is not defaulted)")
        if self.fault_chainage_m is not None and self.fault_at is not None:
            raise ValueError("energization.source: give fault_chainage_m or fault_at, not both")
        if self.fault_chainage_m is not None and self.line_length_m is not None and self.fault_chainage_m > self.line_length_m:
            raise ValueError("energization.source: fault_chainage_m exceeds line_length_m")
        return self

    @property
    def has_fault_location(self) -> bool:
        return self.fault_chainage_m is not None or self.fault_at is not None


class Injection(_Strict):
    """Current injected into a grounding conductor (grounding modes)."""

    conductor: str
    at: Literal["start", "end"] | NonNegativeFloat = "start"
    magnitude_a: PositiveFloat
    angle_deg: float = 0.0


class Energization(_Strict):
    mode: Literal["steady_state", "fault"]
    currents: list[PhasorCurrent] = Field(default_factory=list)
    fault: Fault | None = None
    injections: list[Injection] = Field(default_factory=list, description="Grounding modes: current injected into the electrode network")
    shield_model: Literal["computed", "given", "split_factor", "fault_ladder"] | None = Field(
        default=None,
        description=(
            "How shield/neutral currents are set: computed (continuously grounded shields), given"
            " (from currents), split_factor (fault only: shields carry no current, the IEEE 367"
            " split factor scales the faulted phase), or fault_ladder (fault only: per-span phase"
            " and shield currents from the ladder solve of the [fault_ladder] block). Required"
            " when shield or neutral conductors exist."
        ),
    )
    source: Source | None = Field(default=None, description="Voltage-and-impedance source model; replaces the given currents (and the fault current)")

    @model_validator(mode="after")
    def _consistent(self) -> Energization:
        if self.mode == "fault" and self.fault is None and not self.injections:
            raise ValueError("energization.mode='fault' requires an [energization.fault] block (or injections for grounding modes)")
        if self.mode == "steady_state" and not self.currents and not self.injections and self.source is None:
            raise ValueError("energization.mode='steady_state' requires at least one current (or injection, or a source model)")
        if self.shield_model in ("split_factor", "fault_ladder") and self.mode != "fault":
            raise ValueError(f"shield_model={self.shield_model!r} only applies to fault energization")
        if self.source is not None and self.currents:
            raise ValueError("energization.source and energization.currents are mutually exclusive: the source model solves the phase currents")
        if self.source is not None and self.shield_model == "given":
            raise ValueError("shield_model='given' needs given currents; with a source model use computed or fault_ladder")
        if self.fault is not None:
            if self.source is None and self.fault.total_fault_a is None:
                raise ValueError("energization.fault.total_fault_a is required unless [energization.source] solves the fault current")
            if self.source is not None and self.fault.total_fault_a is not None:
                raise ValueError("energization.fault.total_fault_a and [energization.source] are mutually exclusive: the source model solves the fault current")
        if self.source is not None:
            s = self.source
            if self.mode == "fault":
                if s.fault_impedance_ohm is None:
                    raise ValueError("energization.source.fault_impedance_ohm is required in fault mode (r = 0, x = 0 for a bolted fault)")
                if self.fault is not None and s.faulted_phase is not None and s.faulted_phase != self.fault.faulted_phase:
                    raise ValueError("energization.source.faulted_phase disagrees with energization.fault.faulted_phase")
            elif s.faulted_phase is not None or s.has_fault_location or s.fault_impedance_ohm is not None:
                raise ValueError("energization.source fault fields apply to mode='fault' only")
            elif "fault_solve" in s.model_fields_set:
                raise ValueError("energization.source.fault_solve applies to mode='fault' only (charging applies to both modes)")
        return self


class FaultLadder(_Strict):
    """Faulted line for the fault current distribution (ladder) solve. Towers are numbered along
    the faulted-phase polyline from the terminal at ``origin_chainage_m`` (node 0)."""

    faulted_phase: str | None = Field(default=None, description="Defaults to energization.fault.faulted_phase")
    shields: list[str] = Field(min_length=1, description="Shield / neutral conductors bonded at every tower")
    span_m: PositiveFloat | None = Field(default=None, description="Uniform span length")
    n_spans: PositiveInt | None = None
    span_lengths_m: list[PositiveFloat] | None = Field(default=None, description="Explicit span lengths (alternative to span_m + n_spans)")
    tower_resistance_ohm: PositiveFloat | None = Field(default=None, description="Uniform footing resistance")
    tower_resistances_ohm: list[PositiveFloat] | None = Field(default=None, description="Per intermediate tower (n_spans - 1 values)")
    terminal_resistances_ohm: tuple[PositiveFloat, PositiveFloat]
    fault_tower: int = Field(ge=0, description="Node index of the faulted structure (0 = terminal 1)")
    i_from_terminal_1_a: NonNegativeFloat | None = Field(default=None, description="Fault current from terminal 1; omitted only when [energization.source] solves the split")
    i_from_terminal_2_a: NonNegativeFloat | None = None
    angle_1_deg: float = 0.0
    angle_2_deg: float = 0.0
    origin_chainage_m: NonNegativeFloat = Field(default=0.0, description="Chainage along the faulted phase where node 0 sits")

    @model_validator(mode="after")
    def _consistent(self) -> FaultLadder:
        if (self.span_lengths_m is None) == (self.span_m is None or self.n_spans is None):
            raise ValueError("fault_ladder: give span_lengths_m, or span_m with n_spans")
        n = len(self.span_lengths_m) if self.span_lengths_m is not None else int(self.n_spans)
        if (self.tower_resistances_ohm is None) == (self.tower_resistance_ohm is None):
            raise ValueError("fault_ladder: give tower_resistance_ohm or tower_resistances_ohm")
        if self.tower_resistances_ohm is not None and len(self.tower_resistances_ohm) != n - 1:
            raise ValueError(
                f"fault_ladder: tower_resistances_ohm needs n_spans - 1 = {n - 1} values"
            )
        if self.fault_tower > n:
            raise ValueError(f"fault_ladder: fault_tower must be between 0 and {n}")
        if (self.i_from_terminal_1_a is None) != (self.i_from_terminal_2_a is None):
            raise ValueError("fault_ladder: give both i_from_terminal_1_a and i_from_terminal_2_a, or neither")
        if self.has_currents and self.i_from_terminal_1_a + self.i_from_terminal_2_a <= 0.0:
            raise ValueError("fault_ladder: the fault current contributions cannot both be zero")
        return self

    @property
    def has_currents(self) -> bool:
        return self.i_from_terminal_1_a is not None

    @property
    def n(self) -> int:
        return len(self.span_lengths_m) if self.span_lengths_m is not None else int(self.n_spans)

    @property
    def fault_chainage_m(self) -> float:
        """Chainage of the faulted node from node 0 (terminal 1)."""
        spans = self.span_lengths_m if self.span_lengths_m is not None else [float(self.span_m)] * self.n
        return float(sum(spans[: self.fault_tower]))

    @property
    def total_length_m(self) -> float:
        """Ladder length from node 0 (terminal 1) to node n (terminal 2)."""
        spans = self.span_lengths_m if self.span_lengths_m is not None else [float(self.span_m)] * self.n
        return float(sum(spans))


class RowSectioning(_Strict):
    max_separation_change_m: PositiveFloat = 2.0
    min_segment_m: PositiveFloat = 5.0


class Analysis(_Strict):
    mode: AnalysisMode
    row_sectioning: RowSectioning = Field(default_factory=RowSectioning)
    earth_return: Literal["carson_clem", "deri", "exact"] = Field(default="carson_clem", description="Earth-return kernel for the line/LEF engine")
    internal_impedance: Literal["thin_skin", "tubular"] = Field(default="thin_skin", description="Pipe steel internal impedance model")
    line_rho_ohm_m: PositiveFloat | None = Field(default=None, description="Homogeneous resistivity for the line kernels; required when the soil is layered")
    max_gamma_length: PositiveFloat = Field(default=4.0, description="Numerical: segments are subdivided so Re(gamma) l stays below this")
    max_segment_m: PositiveFloat = Field(default=1.0, description="Grounding modes: maximum MoM segment length")
    gauss_points: int = Field(default=4, ge=2, le=12, description="Grounding modes: Gauss points per segment for the partial inductances")
    junction_tolerance_m: float = Field(default=0.0, ge=0.0, description="Grounding modes: node detection distance; conductor ends within it are snapped together or onto the interior of another conductor (T junction), which is split there; 0 connects coincident ends only")
    connect_crossings: bool = Field(default=True, description="Grounding modes: with a junction tolerance, also connect conductors that cross each other (X crossing) within that distance")
    coupling: Literal["superposition", "coupled"] = Field(default="coupled", description="fault_combined: 'coupled' (the complete model, documented default) solves the pipe, its mitigation elements, the appurtenance grounds and the fault electrode in one conductive system; 'superposition' adds the footing's earth potential to the inductive pipe potential without the pipe leaking into the field (the comparison model)")
    pipe_segment_m: PositiveFloat = Field(default=5.0, description="fault_combined, coupled: numerical control, maximum length of a pipe piece in the potential-coefficient matrix (the pipe leaks uniformly per piece); 5 m against 2.5 m moves the coating stress and touch maxima by 3.2e-4 on the example (docs/combined.md)")
    segments_per_wavelength: int = Field(default=10, ge=4, le=100, description="em_fields and transient numerical control: every segment must be shorter than the complex wavelength 2 pi / |k| of the earth at the highest sweep frequency divided by this number (10 is the rule of thumb of the full-wave grounding literature)")


class Observation(_Strict):
    name: str = Field(min_length=1)
    along: str = Field(description="Conductor name or 'surface_grid'")
    spacing_m: PositiveFloat
    reach_m: PositiveFloat = 1.0
    stride_m: PositiveFloat = 1.0
    x_min_m: float | None = None
    x_max_m: float | None = None
    y_min_m: float | None = None
    y_max_m: float | None = None

    @model_validator(mode="after")
    def _grid(self) -> Observation:
        bounds = (self.x_min_m, self.x_max_m, self.y_min_m, self.y_max_m)
        if self.along == "surface_grid":
            if any(b is None for b in bounds):
                raise ValueError(f"observation {self.name!r}: surface_grid needs x_min_m, x_max_m, y_min_m, y_max_m")
            if self.x_max_m <= self.x_min_m or self.y_max_m <= self.y_min_m:
                raise ValueError(f"observation {self.name!r}: grid extents must have max > min")
        elif any(b is not None for b in bounds):
            raise ValueError(f"observation {self.name!r}: x/y bounds apply to along='surface_grid' only")
        return self


class AcCorrosion(_Strict):
    """AMPP SP21424 / ISO 18086 current-density assessment inputs (case data, never defaulted)."""

    holiday_area_m2: PositiveFloat = Field(description="Coating holiday area for the current density (the standards discuss 1 cm2 = 1e-4 m2)")
    current_density_limit_a_per_m2: PositiveFloat | None = Field(default=None, description="Acceptance threshold for i_ac (e.g. the 30 A/m2 or 100 A/m2 figures of the standards, as confirmed for the project)")
    voltage_limit_v: PositiveFloat | None = Field(default=None, description="Steady-state pipe-to-earth voltage threshold used alongside the current density")
    rho_ohm_m: PositiveFloat | None = Field(default=None, description="Soil resistivity at pipe depth; omit to use the case soil model's top layer")


class Criteria(_Strict):
    """Acceptance limits. Values are loaded from the case (user-confirmed standard values)."""

    steady_state_touch_v: PositiveFloat | None = None
    ac_corrosion: AcCorrosion | None = None
    fault_coating_stress_v: PositiveFloat | None = None
    fault_structural_v: PositiveFloat | None = None
    fault_clearing_s: PositiveFloat | None = None
    body_mass_kg: Literal[50, 70] = 70
    surface_layer_rho_ohm_m: PositiveFloat | None = Field(default=None, description="IEEE 80 surface material resistivity (crushed rock); omit for native soil")
    surface_layer_thickness_m: PositiveFloat | None = None

    @model_validator(mode="after")
    def _surface(self) -> Criteria:
        if (self.surface_layer_rho_ohm_m is None) != (self.surface_layer_thickness_m is None):
            raise ValueError("give both surface_layer_rho_ohm_m and surface_layer_thickness_m, or neither")
        return self


_TRANSIENT_SOURCE_FIELDS = {"double_exponential": ("i0_a", "alpha_per_s", "beta_per_s"), "heidler": ("i0_a", "tau1_s", "tau2_s", "n"), "sampled": ("file",)}


class TransientSource(_Strict):
    """Injected current of the transient mode: a double exponential I0 (e^{-alpha t} - e^{-beta t}),
    a Heidler function (I0 / eta) x^n / (1 + x^n) e^{-t / tau2} with x = t / tau1, or samples from a
    CSV sidecar with the header ``time_s,current_a`` (docs/transients.md). Every parameter is an
    engineering input of the case; no standard waveform is defaulted."""

    kind: Literal["double_exponential", "heidler", "sampled"]
    i0_a: PositiveFloat | None = Field(default=None, description="Amplitude I0 of the parametric waveforms (the Heidler crest sits close to I0, the double exponential's below it)")
    alpha_per_s: PositiveFloat | None = Field(default=None, description="double_exponential: tail decay rate alpha, 1/s")
    beta_per_s: PositiveFloat | None = Field(default=None, description="double_exponential: front decay rate beta > alpha, 1/s")
    tau1_s: PositiveFloat | None = Field(default=None, description="heidler: front time constant tau1, s")
    tau2_s: PositiveFloat | None = Field(default=None, description="heidler: decay time constant tau2, s")
    n: PositiveInt | None = Field(default=None, description="heidler: steepness exponent, integer >= 2")
    delay_s: NonNegativeFloat = Field(default=0.0, description="Onset delay of a parametric waveform (zero current before it)")
    file: str | None = Field(default=None, description="sampled: CSV sidecar relative to the case file, header time_s,current_a, strictly increasing times; zero before the first sample, held at the last value after the last one")

    @model_validator(mode="after")
    def _by_kind(self) -> TransientSource:
        need = _TRANSIENT_SOURCE_FIELDS[self.kind]
        missing = [k for k in need if getattr(self, k) is None]
        if missing:
            raise ValueError(f"transient.source kind={self.kind!r} needs {', '.join(need)}; missing {', '.join(missing)}")
        others = list(dict.fromkeys(k for kind, keys in _TRANSIENT_SOURCE_FIELDS.items() if kind != self.kind for k in keys if k not in need))
        bad = [k for k in others if getattr(self, k) is not None]
        if bad:
            raise ValueError(f"transient.source kind={self.kind!r} does not take {', '.join(bad)} (those belong to another kind)")
        if self.kind == "double_exponential" and self.beta_per_s <= self.alpha_per_s:
            raise ValueError(f"transient.source: double_exponential needs beta_per_s > alpha_per_s > 0 (beta the front rate, alpha the tail rate); got alpha = {self.alpha_per_s:g}, beta = {self.beta_per_s:g} 1/s")
        if self.kind == "heidler" and self.n < 2:
            raise ValueError(f"transient.source: heidler needs n >= 2 (integer steepness exponent), got n = {self.n}")
        if self.kind == "sampled" and self.delay_s != 0.0:
            raise ValueError("transient.source: delay_s applies to the parametric waveforms; shift the samples of a sampled current instead")
        return self


class TransientProbe(_Strict):
    """A point at grade (z = 0) whose potential is followed in time; touch = v_feed(t) - phi(t) and,
    with ``step_to_m``, step = phi(t) - phi_partner(t)."""

    name: str = Field(min_length=1)
    point_m: list[float] = Field(description="[x, y, 0] in metres, at grade")
    step_to_m: list[float] | None = Field(default=None, description="Partner point [x, y, 0] for the step voltage")

    @model_validator(mode="after")
    def _at_grade(self) -> TransientProbe:
        for label, p in (("point_m", self.point_m), ("step_to_m", self.step_to_m)):
            if p is None:
                continue
            if len(p) != 3:
                raise ValueError(f"transient probe {self.name!r}: {label} must be [x, y, z] in metres")
            if abs(p[2]) > 1e-9:
                raise ValueError(f"transient probe {self.name!r}: {label} must be at grade (z = 0), got z = {p[2]:g} m; probes are surface points for touch and step")
        return self


class Transient(_Strict):
    """Time grid, numerical controls, source current and probes of ``analysis.mode = "transient"``
    (docs/transients.md). ``time_step_s`` and ``window_s`` are engineering inputs: the Nyquist
    frequency 1 / (2 dt) must carry the current spectrum and the current must have decayed within
    the window (both checked by the engine with messages naming the fix)."""

    time_step_s: PositiveFloat = Field(description="Sampling step dt of the time grid, s (f_nyq = 1 / (2 dt); the spectrum at f_nyq must be below spectrum_cutoff of its maximum)")
    window_s: PositiveFloat = Field(description="Window T, s; the grid takes the smallest power of two of samples with N_fft dt >= T, and the current must be below tail_cutoff of its crest at the end of the grid")
    tail_cutoff: float = Field(default=1.0e-3, gt=0.0, lt=1.0, description="Numerical control: largest |i(t_last)| / crest accepted at the end of the grid (1e-3 by default)")
    spectrum_cutoff: float = Field(default=1.0e-3, gt=0.0, lt=1.0, description="Numerical control: |I_k| / max |I_k| below which a frequency bin is negligible; sets the Nyquist check and f_need, the highest frequency the sweep must reach (1e-3 by default)")
    store_node_potentials: StrictBool = Field(default=False, description="Output control: write the full potential history of every node (time x node) into the dataset; the crest per node is always stored")
    source: TransientSource
    probes: list[TransientProbe] = Field(default_factory=list, description="Points at grade followed in time (touch and step)")

    @model_validator(mode="after")
    def _consistent(self) -> Transient:
        if self.window_s <= self.time_step_s:
            raise ValueError(f"transient.window_s = {self.window_s:g} s must exceed time_step_s = {self.time_step_s:g} s")
        names = [p.name for p in self.probes]
        if len(set(names)) != len(names):
            raise ValueError(f"transient probe names must be unique; got {names}")
        return self


class RodGeometry(_Strict):
    """Vertical rod beside the pipe at an element's chainage: ``offset_m`` to the left of the pipe
    direction (negative = right), top ``depth_m`` below grade, ``length_m`` down, ``radius_m``."""

    length_m: PositiveFloat
    radius_m: PositiveFloat
    depth_m: NonNegativeFloat = Field(description="Depth of the rod top below grade (0 = driven from the surface)")
    offset_m: float = Field(description="Horizontal offset from the pipe centre line, positive to the left of the pipe direction; non-zero")

    @model_validator(mode="after")
    def _offset(self) -> RodGeometry:
        if self.offset_m == 0.0:
            raise ValueError("rod offset_m must be non-zero (the rod cannot stand on the pipe centre line)")
        return self


class Appurtenance(_Strict):
    """Touchable metal bonded to the pipe (test station, valve) for the fault touch comparison of
    ``fault_combined`` (docs/combined.md). ``resistance_ohm`` alone is a lumped ground to remote
    earth (> 0); with ``rod`` it is the lead and device resistance between the pipe and the rod,
    stated explicitly (0 = direct bond, never assumed), and the rod is an electrode in the earth
    potential field; neither means an ungrounded appurtenance whose touch voltage is
    |V_pipe(x) - phi(grade)|."""

    name: str = Field(min_length=1)
    chainage_m: NonNegativeFloat
    resistance_ohm: NonNegativeFloat | None = Field(default=None, description="Lumped ground to remote earth (> 0) without a rod; with a rod the lead and device resistance between the pipe and the rod, required (0 = direct bond)")
    rod: RodGeometry | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Appurtenance:
        if self.rod is None and self.resistance_ohm is not None and self.resistance_ohm <= 0.0:
            raise ValueError(f"appurtenance {self.name!r}: without a rod, resistance_ohm is the resistance to remote earth and must be > 0 (omit it for an ungrounded appurtenance, or give a rod)")
        if self.rod is not None and self.resistance_ohm is None:
            raise ValueError(f"appurtenance {self.name!r}: with a rod, resistance_ohm is the lead and device resistance between the pipe and the rod and must be stated (0 = direct bond); it is not assumed")
        return self


class Mitigation(_Strict):
    """One mitigation element of the inductive LEF engine (Phase 8 part 2). Chainages are pipe
    chainages in metres from the pipe start; they are checked against the pipe length when the
    case is converted for the engine.

    ``kind = "ribbon"``: zinc ribbon or gradient control wire over [start_m, end_m]. Its
    conductance to remote earth comes from exactly one of ``conductance_s_per_m``,
    ``resistance_to_earth_ohm`` (whole element) or the geometry ``radius_m`` + ``depth_m``
    (Sunde's horizontal-wire resistance with the soil resistivity at the ribbon depth from the case
    soil model, or ``rho_ohm_m``). ``model = "distributed"`` adds that conductance to the coating
    admittance (continuous bonding, ribbon series impedance neglected). ``model = "coupled"`` runs
    the ribbon as a second bare line at ``offset_m`` (signed, positive to the left of the pipe
    direction) and ``depth_m`` with ``material`` (sigma_c and mu_r, both required), bonded to the
    pipe through ``bond_resistance_ohm`` at ``bond_chainages_m`` or every ``bond_spacing_m`` from
    start_m (both ends included); the geometry is then always required, the conductance source may
    still be given. The ribbon centre must lie outside the pipe steel: ``hypot(offset_m, depth_m -
    pipe depth)`` must exceed the pipe radius plus ``radius_m`` (checked here for a pipe with inline
    geometry and in ``loader.to_mitigation`` for every pipe).

    ``kind = "decoupler"``: a shunt branch of ``resistance_ohm`` to remote earth at ``chainage_m``
    (solid-state decoupler, polarization cell or any discrete ground; conducting at power frequency).
    With ``rod`` the electrode is a vertical rod beside the pipe and ``resistance_ohm`` becomes the
    device and lead resistance (may be 0 or omitted); the rod's LF MoM resistance is added for the
    inductive solve and the rod leaks into the earth potential field in the coupled conductive
    solve (docs/combined.md).

    A distributed ribbon may state its position ``radius_m``, ``depth_m`` and ``offset_m`` beside
    a given conductance: the coupled conductive solve needs it (the ribbon is then a bare wire in
    the earth potential field), the inductive model uses the conductance only.
    """

    name: str = Field(min_length=1)
    kind: Literal["ribbon", "decoupler"]
    # decoupler
    chainage_m: NonNegativeFloat | None = None
    resistance_ohm: NonNegativeFloat | None = Field(default=None, description="Decoupler: resistance of its grounding electrode to remote earth (> 0); with a rod, the device and lead resistance between the pipe and the rod (>= 0)")
    rod: RodGeometry | None = Field(default=None, description="Decoupler: rod electrode beside the pipe (length, radius, top depth, offset)")
    # ribbon
    model: Literal["distributed", "coupled"] | None = None
    start_m: NonNegativeFloat | None = None
    end_m: NonNegativeFloat | None = None
    conductance_s_per_m: PositiveFloat | None = Field(default=None, description="Ribbon conductance to remote earth per metre")
    resistance_to_earth_ohm: PositiveFloat | None = Field(default=None, description="Resistance to remote earth of the whole ribbon element; g = 1 / (R L)")
    radius_m: PositiveFloat | None = Field(default=None, description="Equivalent ribbon radius (Sunde formula; series impedance of the coupled model)")
    depth_m: PositiveFloat | None = Field(default=None, description="Ribbon burial depth")
    rho_ohm_m: PositiveFloat | None = Field(default=None, description="Soil resistivity at the ribbon depth for Sunde's formula; omit to take it from the case soil model")
    # coupled ribbon
    offset_m: float | None = Field(default=None, description="Horizontal offset from the pipe centre line, positive to the left of the pipe direction")
    material: RibbonMaterial | None = Field(default=None, description="Ribbon metal, sigma_c and mu_r both stated (zinc: sigma_c about 1.67e7 S/m, mu_r = 1)")
    bond_resistance_ohm: NonNegativeFloat | None = Field(default=None, description="Resistance of each pipe-to-ribbon bond; 0 is a direct bond")
    bond_chainages_m: list[NonNegativeFloat] | None = None
    bond_spacing_m: PositiveFloat | None = None
    mutual_coupling: bool = Field(default=True, description="Diagnostic switch: false drops the pipe-ribbon mutual impedance (EMF-only coupling through the bonds)")

    @model_validator(mode="after")
    def _consistent(self) -> Mitigation:
        ribbon_fields = ("model", "start_m", "end_m", "conductance_s_per_m", "resistance_to_earth_ohm", "radius_m", "depth_m", "rho_ohm_m", "offset_m", "material", "bond_resistance_ohm", "bond_chainages_m", "bond_spacing_m")
        tag = f"mitigation {self.name!r}"
        if self.kind == "decoupler":
            if self.chainage_m is None or (self.resistance_ohm is None and self.rod is None):
                raise ValueError(f"{tag}: a decoupler needs chainage_m and resistance_ohm (or a rod electrode)")
            if self.rod is None and self.resistance_ohm <= 0.0:
                raise ValueError(f"{tag}: resistance_ohm must be > 0 (0 is only a device resistance in series with a rod)")
            bad = [k for k in ribbon_fields if getattr(self, k) is not None]
            if bad:
                raise ValueError(f"{tag}: {', '.join(bad)} apply to kind='ribbon' only")
            return self
        if self.chainage_m is not None or self.resistance_ohm is not None or self.rod is not None:
            raise ValueError(f"{tag}: chainage_m, resistance_ohm and rod apply to kind='decoupler' only (a ribbon uses start_m, end_m)")
        if self.model is None or self.start_m is None or self.end_m is None:
            raise ValueError(f"{tag}: a ribbon needs model (distributed | coupled), start_m and end_m")
        if self.end_m <= self.start_m:
            raise ValueError(f"{tag}: end_m ({self.end_m:g}) must exceed start_m ({self.start_m:g})")
        given = self.conductance_s_per_m is not None
        by_r = self.resistance_to_earth_ohm is not None
        by_geom = self.radius_m is not None or self.depth_m is not None
        if self.model == "distributed":
            if (given and by_r) or not (given or by_r or by_geom):
                raise ValueError(f"{tag}: give exactly one conductance source: conductance_s_per_m, resistance_to_earth_ohm, or radius_m + depth_m (Sunde); the geometry may accompany a given conductance as the ribbon position")
            if not (given or by_r) and (self.radius_m is None or self.depth_m is None):
                raise ValueError(f"{tag}: the Sunde geometry needs both radius_m and depth_m")
            coupled_only = [k for k in ("material", "bond_resistance_ohm", "bond_chainages_m", "bond_spacing_m") if getattr(self, k) is not None]
            if coupled_only:
                raise ValueError(f"{tag}: {', '.join(coupled_only)} apply to model='coupled' only")
            if given or by_r:
                # a position beside a given conductance is stated as a whole or not at all: a
                # half-stated one would be dropped silently by the loader
                stated = [k for k in ("offset_m", "radius_m", "depth_m") if getattr(self, k) is not None]
                if stated and len(stated) < 3:
                    missing = [k for k in ("offset_m", "radius_m", "depth_m") if getattr(self, k) is None]
                    raise ValueError(f"{tag}: the ribbon position beside a given conductance needs offset_m, radius_m and depth_m together (given {', '.join(stated)}, missing {', '.join(missing)}); the coupled conductive solve places the ribbon with it, drop all three for a conductance-only ribbon")
            if self.offset_m == 0.0:
                raise ValueError(f"{tag}: offset_m must be non-zero (the ribbon cannot occupy the pipe centre line)")
            if self.rho_ohm_m is not None and (given or by_r):
                raise ValueError(f"{tag}: rho_ohm_m is only used with the Sunde geometry source")
            return self
        # coupled
        if self.radius_m is None or self.depth_m is None:
            raise ValueError(f"{tag}: a coupled ribbon needs radius_m and depth_m (its position and series impedance)")
        if given and by_r:
            raise ValueError(f"{tag}: give exactly one conductance source: conductance_s_per_m, resistance_to_earth_ohm, or the geometry (Sunde)")
        if self.rho_ohm_m is not None and (given or by_r):
            raise ValueError(f"{tag}: rho_ohm_m is only used with the Sunde geometry source")
        if self.offset_m is None or self.offset_m == 0.0:
            raise ValueError(f"{tag}: a coupled ribbon needs a non-zero offset_m from the pipe centre line")
        if self.material is None:
            raise ValueError(f"{tag}: a coupled ribbon needs material = {{ sigma_c, mu_r }}")
        if self.bond_resistance_ohm is None:
            raise ValueError(f"{tag}: a coupled ribbon needs bond_resistance_ohm")
        if (self.bond_chainages_m is None) == (self.bond_spacing_m is None):
            raise ValueError(f"{tag}: give bond_chainages_m or bond_spacing_m (not both, not neither)")
        if self.bond_chainages_m is not None:
            if not self.bond_chainages_m:
                raise ValueError(f"{tag}: bond_chainages_m must not be empty")
            for x in self.bond_chainages_m:
                if x < self.start_m or x > self.end_m:
                    raise ValueError(f"{tag}: bond at {x:g} m lies outside [{self.start_m:g}, {self.end_m:g}] m")
        return self


def _polyline_chainage_and_depth(points_m: list[list[float]]) -> tuple[list[float], list[float]]:
    """Cumulative chainage and positive depth (-z) of an inline polyline."""
    chainage = [0.0]
    for a, b in zip(points_m, points_m[1:], strict=False):
        chainage.append(chainage[-1] + math.dist(a[:3], b[:3]))
    return chainage, [-float(pt[2]) for pt in points_m]


def _interp(x: float, xs: list[float], ys: list[float]) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for x0, x1, y0, y1 in zip(xs, xs[1:], ys, ys[1:], strict=False):
        if x0 <= x <= x1:
            return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return ys[-1]


class CaseFile(_Strict):
    meta: Meta
    analysis: Analysis
    soil: Soil | None = None
    sounding: Sounding | None = None
    frequency: Frequency = Field(default_factory=Frequency)
    conductors: list[Conductor] = Field(default_factory=list)
    terminations: list[Termination] = Field(default_factory=list)
    energization: Energization | None = None
    fault_ladder: FaultLadder | None = None
    observation: list[Observation] = Field(default_factory=list)
    criteria: Criteria | None = None
    mitigation: list[Mitigation] = Field(default_factory=list, description="Mitigation elements of the inductive LEF engine (ribbons, decouplers)")
    appurtenances: list[Appurtenance] = Field(default_factory=list, description="fault_combined: touchable metal bonded to the pipe, with its ground, for the touch comparison")
    transient: Transient | None = Field(default=None, description="transient mode: time grid, source current and probes (docs/transients.md)")

    def _check_coupled_ribbon_clearance(self) -> None:
        """A coupled ribbon (and a distributed ribbon with a stated position) must lie outside the
        pipe steel: the centre-to-centre distance ``hypot(offset_m, depth_m - pipe depth)`` must
        exceed the pipe radius plus the ribbon radius, over the pipe depths inside the ribbon
        range. Only a pipe with inline geometry can be checked here; a sidecar geometry is checked
        by the loader with the same rule."""
        coupled = [m for m in self.mitigation if m.kind == "ribbon" and (m.model == "coupled" or m.offset_m is not None)]
        if not coupled:
            return
        pipes = [c for c in self.conductors if c.kind == "pipe" and c.geometry is not None]
        if len(pipes) != 1:
            return
        pipe = pipes[0]
        chainage, depth = _polyline_chainage_and_depth(pipe.geometry.points_m)
        for m in coupled:
            depths = [_interp(m.start_m, chainage, depth), _interp(m.end_m, chainage, depth)]
            depths += [d for c, d in zip(chainage, depth, strict=False) if m.start_m < c < m.end_m]
            clearance = min(math.hypot(m.offset_m, m.depth_m - d) for d in depths)
            needed = pipe.radius_m + m.radius_m
            if clearance <= needed:
                raise ValueError(
                    f"mitigation {m.name!r}: offset_m = {m.offset_m:g} m, depth_m = {m.depth_m:g} m puts the ribbon centre {clearance:.4g} m from the pipe axis, "
                    f"inside the pipe steel: the centre distance must exceed the pipe radius plus the ribbon radius ({pipe.radius_m:g} + {m.radius_m:g} = {needed:.4g} m)"
                )

    def _check_em_fields(self, known: set[str]) -> None:
        """Full-wave modes (em_fields, transient): uniform soil with eps_r, an explicit sweep, one
        injection into a grounding conductor, no terminations (docs/fullwave.md, docs/transients.md);
        the messages name the mode in force."""
        mode = self.analysis.mode
        if self.soil.model != "uniform":
            raise ValueError(f"analysis.mode={mode!r} needs soil.model = 'uniform': the full-wave kernel is a homogeneous earth (no layered full-wave kernel)")
        if self.soil.eps_r is None:
            raise ValueError(f"analysis.mode={mode!r} requires soil.eps_r (relative permittivity of the earth)")
        if not self.frequency.sweep_hz:
            raise ValueError(f"analysis.mode={mode!r} requires frequency.sweep_hz, an explicit list of frequencies")
        bad = [c.name for c in self.conductors if c.kind not in ("ground_electrode", "mitigation")]
        if bad:
            raise ValueError(f"{mode} takes ground_electrode/mitigation conductors only; found {bad}")
        if len(self.energization.injections) != 1:
            raise ValueError(f"{mode} takes exactly one injection (the harmonic impedance is read at its node); give one [[energization.injections]]")
        inj = self.energization.injections[0]
        if inj.conductor not in known:
            raise ValueError(f"injection references unknown conductor {inj.conductor!r}")
        if self.terminations:
            raise ValueError(f"terminations are not used in {mode}")

    def _check_transient(self) -> None:
        """Transient mode on top of the full-wave requirements: the [transient] block, no
        [[observation]] (nothing in the transient solve reads one; probes instead), no
        power-frequency criteria, the injection per ampere."""
        if self.transient is None:
            raise ValueError("analysis.mode='transient' requires a [transient] block (time_step_s, window_s and [transient.source]; docs/transients.md)")
        if self.observation:
            kinds = ", ".join(f"{o.name!r} along {o.along!r}" for o in self.observation)
            raise ValueError(f"analysis.mode='transient' takes no [[observation]] (a surface grid or a profile along a conductor has no effect there; got {kinds}): use [[transient.probes]] for time-domain touch and step at points")
        if self.criteria is not None:
            raise ValueError("[criteria] does not apply to analysis.mode = 'transient': the IEEE 80 limits are power-frequency criteria and the transient outputs are crest values")
        inj = self.energization.injections[0]
        if inj.magnitude_a != 1.0 or inj.angle_deg != 0.0:
            raise ValueError(f"transient mode: the injection must be magnitude_a = 1.0 with angle_deg = 0 (the harmonic solve is per ampere, the waveform of [transient.source] carries the current); got {inj.magnitude_a:g} A at {inj.angle_deg:g} deg")

    @model_validator(mode="after")
    def _cross(self) -> CaseFile:
        names = [c.name for c in self.conductors]
        if len(set(names)) != len(names):
            raise ValueError("conductor names must be unique")
        known = set(names)
        m_names = [m.name for m in self.mitigation]
        if len(set(m_names)) != len(m_names):
            raise ValueError(f"mitigation element names must be unique; got {m_names}")
        if self.mitigation and self.analysis.mode not in ("inductive_lef", "fault_combined"):
            raise ValueError("[[mitigation]] applies to analysis.mode = 'inductive_lef' or 'fault_combined'")
        a_names = [a.name for a in self.appurtenances]
        if len(set(a_names)) != len(a_names):
            raise ValueError(f"appurtenance names must be unique; got {a_names}")
        if self.appurtenances and self.analysis.mode != "fault_combined":
            raise ValueError("[[appurtenances]] applies to analysis.mode = 'fault_combined'")
        if "coupling" in self.analysis.model_fields_set and self.analysis.mode != "fault_combined":
            raise ValueError("analysis.coupling applies to analysis.mode = 'fault_combined'")
        if self.transient is not None and self.analysis.mode != "transient":
            raise ValueError("[transient] applies to analysis.mode = 'transient' only")
        self._check_coupled_ribbon_clearance()
        for t in self.terminations:
            if t.conductor not in known:
                raise ValueError(f"termination references unknown conductor {t.conductor!r}")
        for o in self.observation:
            if o.along != "surface_grid" and o.along not in known:
                raise ValueError(f"observation {o.name!r} references unknown conductor {o.along!r}")
        if self.energization is not None:
            for cur in self.energization.currents:
                if cur.conductor not in known:
                    raise ValueError(f"energization current references unknown conductor {cur.conductor!r}")
            if self.energization.fault is not None and self.energization.fault.faulted_phase not in known:
                raise ValueError("energization.fault.faulted_phase must name a conductor")
            src = self.energization.source
            if src is not None:
                kinds = {c.name: c.kind for c in self.conductors}
                if not any(k == "phase" for k in kinds.values()):
                    raise ValueError("energization.source needs at least one phase conductor")
                if src.faulted_phase is not None and kinds.get(src.faulted_phase) != "phase":
                    raise ValueError(f"energization.source.faulted_phase {src.faulted_phase!r} must be a phase conductor")
                if self.energization.mode == "fault":
                    if src.faulted_phase is None and self.energization.fault is None:
                        raise ValueError("energization.source: name the faulted_phase (or give [energization.fault])")
                    if not src.has_fault_location and self.fault_ladder is None:
                        raise ValueError("energization.source: give fault_chainage_m or fault_at (a [fault_ladder] block would supply the fault tower chainage)")
                if self.fault_ladder is not None:
                    if self.fault_ladder.has_currents:
                        raise ValueError("fault_ladder: i_from_terminal_1_a and i_from_terminal_2_a come from the source model; remove them or the [energization.source] block")
                    # one geometry: the ladder runs from terminal 1 (node 0) to terminal 2 (node n), so
                    # an explicit line length or fault position must agree with it
                    fc = self.fault_ladder
                    if src.line_length_m is not None and abs(src.line_length_m - fc.total_length_m) > 1e-6 * max(1.0, fc.total_length_m):
                        raise ValueError(
                            f"energization.source.line_length_m = {src.line_length_m:g} m"
                            f" disagrees with the ladder length {fc.total_length_m:g} m of the"
                            " [fault_ladder] block (terminal 1 to terminal 2 is one length; give"
                            " one of them or make them equal)"
                        )
                    if src.fault_chainage_m is not None and abs(src.fault_chainage_m - fc.fault_chainage_m) > 1e-6 * max(1.0, fc.fault_chainage_m):
                        raise ValueError(f"energization.source.fault_chainage_m = {src.fault_chainage_m:g} m disagrees with the [fault_ladder] fault tower {fc.fault_tower} at {fc.fault_chainage_m:g} m (omit it to take the tower chainage, or move the fault tower)")
                    if src.fault_at is not None:
                        expected = 0 if src.fault_at == "terminal_1" else fc.n
                        if fc.fault_tower != expected:
                            raise ValueError(f"energization.source.fault_at = {src.fault_at!r} needs [fault_ladder] fault_tower = {expected}, not {fc.fault_tower}")
        if self.fault_ladder is not None and not self.fault_ladder.has_currents and (self.energization is None or self.energization.source is None):
            raise ValueError("fault_ladder: give i_from_terminal_1_a and i_from_terminal_2_a (or an [energization.source] block that solves them)")
        mode = self.analysis.mode
        if mode == "soil_inversion":
            if self.sounding is None:
                raise ValueError("analysis.mode='soil_inversion' requires a [sounding] block")
        else:
            if self.soil is None:
                raise ValueError(f"analysis.mode={mode!r} requires a [soil] block")
            if not self.conductors:
                raise ValueError(f"analysis.mode={mode!r} requires at least one conductor")
            if mode in ("inductive_lef", "freq_grounding", "fault_combined", "fault_distribution", "em_fields", "transient") and self.energization is None:
                raise ValueError(f"analysis.mode={mode!r} requires an [energization] block")
        if self.energization is not None:
            has_shields = any(c.kind in ("shield", "neutral") for c in self.conductors)
            if has_shields and self.energization.shield_model is None:
                raise ValueError("shield or neutral conductors are present: set energization.shield_model (computed | given | split_factor | fault_ladder)")
            if self.energization.shield_model == "fault_ladder" and self.fault_ladder is None:
                raise ValueError("shield_model='fault_ladder' needs a [fault_ladder] block")
        if self.fault_ladder is not None:
            if self.energization is None or self.energization.mode != "fault" or self.energization.fault is None:
                raise ValueError(
                    "[fault_ladder] needs energization.mode='fault' with a fault block"
                )
            ph = self.fault_ladder.faulted_phase or self.energization.fault.faulted_phase
            kinds = {c.name: c.kind for c in self.conductors}
            if kinds.get(ph) != "phase":
                raise ValueError(f"fault_ladder: faulted phase {ph!r} must be a phase conductor")
            for nm in self.fault_ladder.shields:
                if kinds.get(nm) not in ("shield", "neutral"):
                    raise ValueError(f"fault_ladder: {nm!r} must be a shield or neutral conductor")
        if mode == "fault_distribution":
            if self.fault_ladder is None:
                raise ValueError("analysis.mode='fault_distribution' needs a [fault_ladder] block")
            if not any(c.kind == "phase" for c in self.conductors):
                raise ValueError("fault_distribution needs the faulted phase conductor geometry")
        if mode == "fault_combined":
            pipes = [c for c in self.conductors if c.kind == "pipe"]
            if len(pipes) != 1 or pipes[0].coating is None:
                raise ValueError("fault_combined needs exactly one coated pipe")
            if not any(c.kind in ("ground_electrode", "mitigation") for c in self.conductors):
                raise ValueError("fault_combined needs at least one ground_electrode (the faulted structure)")
            if not any(c.kind in ("phase", "shield", "neutral") for c in self.conductors):
                raise ValueError("fault_combined needs at least one energized overhead conductor")
            if self.energization.mode != "fault" or self.energization.fault is None:
                raise ValueError("fault_combined needs energization.mode='fault' with a fault block")
            if self.soil.model != "uniform" and self.analysis.line_rho_ohm_m is None:
                raise ValueError("layered soil: set analysis.line_rho_ohm_m for the inductive kernels")
            for t in self.terminations:
                if t.conductor != pipes[0].name:
                    raise ValueError("fault_combined: terminations apply to the pipe only")
        if mode == "inductive_lef":
            pipes = [c for c in self.conductors if c.kind == "pipe"]
            if len(pipes) != 1:
                raise ValueError("analysis.mode='inductive_lef' needs exactly one conductor of kind 'pipe'")
            if pipes[0].coating is None:
                raise ValueError(f"pipe {pipes[0].name!r} needs a coating block")
            if len(self.conductors) < 2:
                raise ValueError("inductive_lef needs at least one energized conductor besides the pipe")
            if self.soil.model != "uniform" and self.analysis.line_rho_ohm_m is None:
                raise ValueError("layered soil: set analysis.line_rho_ohm_m (the line kernels assume a homogeneous earth)")
            if self.analysis.internal_impedance == "tubular" and pipes[0].wall_thickness_m is None:
                raise ValueError("internal_impedance='tubular' needs the pipe wall_thickness_m")
            for t in self.terminations:
                if t.conductor != pipes[0].name:
                    raise ValueError("inductive_lef: terminations apply to the pipe only")
            for cur in self.energization.currents:
                if cur.conductor == pipes[0].name:
                    raise ValueError("the pipe is the victim conductor; it cannot carry an energization current")
        if mode in FULLWAVE_MODES:
            self._check_em_fields(known)
        if mode == "transient":
            self._check_transient()
        if self.soil is not None and self.soil.eps_r is not None and mode not in FULLWAVE_MODES:
            raise ValueError("soil.eps_r applies to analysis.mode = 'em_fields' or 'transient' only (the quasi-static modes do not use a permittivity)")
        if self.frequency.sweep_hz and mode not in FULLWAVE_MODES:
            raise ValueError("frequency.sweep_hz applies to analysis.mode = 'em_fields' or 'transient' only")
        if "segments_per_wavelength" in self.analysis.model_fields_set and mode not in FULLWAVE_MODES:
            raise ValueError("analysis.segments_per_wavelength applies to analysis.mode = 'em_fields' or 'transient' only")
        if mode in ("lf_grounding", "freq_grounding"):
            bad = [c.name for c in self.conductors if c.kind not in ("ground_electrode", "mitigation")]
            if bad:
                raise ValueError(f"grounding modes take ground_electrode/mitigation conductors only; found {bad}")
            if self.energization is None or not self.energization.injections:
                raise ValueError(f"analysis.mode={mode!r} requires [[energization.injections]]")
            for inj in self.energization.injections:
                if inj.conductor not in known:
                    raise ValueError(f"injection references unknown conductor {inj.conductor!r}")
            if mode == "freq_grounding" and len(self.energization.injections) != 1:
                raise ValueError("freq_grounding takes exactly one injection point")
            if self.terminations:
                raise ValueError("terminations are not used in grounding modes")
        return self


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def validate_case_dict(data: dict[str, Any]) -> CaseFile:
    return CaseFile.model_validate(data)


def validation_errors(data: dict[str, Any]) -> list[dict[str, str]]:
    """Structured errors for a case dict (empty list when valid)."""
    try:
        CaseFile.model_validate(data)
    except ValidationError as exc:
        return [
            {"loc": ".".join(str(p) for p in e["loc"]), "msg": e["msg"], "type": e["type"]}
            for e in exc.errors()
        ]
    return []


def case_json_schema() -> dict[str, Any]:
    schema = CaseFile.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["title"] = "EMI Tool case file"
    schema["x-schema-version"] = SCHEMA_VERSION
    return schema


def canonical_json(case: CaseFile) -> str:
    """Deterministic machine form (sorted keys, no whitespace) used for hashing."""
    return json.dumps(case.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))


def case_sha256(case: CaseFile) -> str:
    return hashlib.sha256(canonical_json(case).encode("utf-8")).hexdigest()
