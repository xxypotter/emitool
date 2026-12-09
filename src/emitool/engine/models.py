"""Engine domain objects (design Section 3.2). Frozen dataclasses, SI units throughout.

These are the typed boundary between the I/O layer and the numerical engine. They carry no
behaviour beyond validation and a few derived quantities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from emitool.engine.geometry import Polyline

ArrayType = Literal["wenner", "schlumberger", "general"]
ConductorKind = Literal["phase", "shield", "neutral", "pipe", "ground_electrode", "mitigation"]
SoilKind = Literal["uniform", "two_layer", "multilayer"]


def _positive_1d(name: str, values, allow_empty: bool = False) -> np.ndarray:
    arr = np.atleast_1d(np.asarray(values, dtype=float))
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if arr.size == 0 and not allow_empty:
        raise ValueError(f"{name} must not be empty")
    if arr.size and (not np.all(np.isfinite(arr)) or np.any(arr <= 0.0)):
        raise ValueError(f"{name} must be finite and strictly positive")
    return arr


# --------------------------------------------------------------------------------------
# Soil
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SoilModel:
    """Horizontally layered earth.

    ``rho_ohm_m``: N layer resistivities, top to bottom. ``thickness_m``: N-1 thicknesses;
    the bottom layer is a half-space.
    """

    rho_ohm_m: tuple[float, ...]
    thickness_m: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        rho = _positive_1d("rho_ohm_m", self.rho_ohm_m)
        th = _positive_1d("thickness_m", self.thickness_m, allow_empty=True)
        if th.size != rho.size - 1:
            raise ValueError(
                f"thickness_m must have len(rho_ohm_m)-1 = {rho.size - 1} entries, got {th.size}"
            )
        object.__setattr__(self, "rho_ohm_m", tuple(float(x) for x in rho))
        object.__setattr__(self, "thickness_m", tuple(float(x) for x in th))

    @classmethod
    def uniform(cls, rho_ohm_m: float) -> SoilModel:
        return cls((float(rho_ohm_m),), ())

    @classmethod
    def two_layer(cls, rho1_ohm_m: float, rho2_ohm_m: float, h_m: float) -> SoilModel:
        return cls((float(rho1_ohm_m), float(rho2_ohm_m)), (float(h_m),))

    @property
    def n_layers(self) -> int:
        return len(self.rho_ohm_m)

    @property
    def kind(self) -> SoilKind:
        return {1: "uniform", 2: "two_layer"}.get(self.n_layers, "multilayer")

    @property
    def rho(self) -> np.ndarray:
        return np.asarray(self.rho_ohm_m, dtype=float)

    @property
    def thickness(self) -> np.ndarray:
        return np.asarray(self.thickness_m, dtype=float)

    @property
    def interface_depths_m(self) -> np.ndarray:
        """Depth of the bottom of each finite layer (cumulative thickness)."""
        return np.cumsum(self.thickness)

    @property
    def reflection_coefficients(self) -> np.ndarray:
        """k_i = (rho_{i+1} - rho_i) / (rho_{i+1} + rho_i) for each interface."""
        r = self.rho
        return (r[1:] - r[:-1]) / (r[1:] + r[:-1])

    def dar_zarrouk(self) -> dict[str, np.ndarray]:
        """Dar Zarrouk parameters of the finite layers.

        ``S`` longitudinal conductance h/rho (S), the resolved quantity of a conductive layer;
        ``Tr`` transverse resistance h*rho (Ohm*m^2), the resolved quantity of a resistive layer;
        plus their cumulative sums down to the basement.
        """
        h = self.thickness
        r = self.rho[:-1]
        s = h / r
        t = h * r
        return {
            "S_siemens": s,
            "Tr_ohm_m2": t,
            "S_cumulative_siemens": np.cumsum(s),
            "Tr_cumulative_ohm_m2": np.cumsum(t),
            "depth_to_basement_m": np.array([h.sum()]),
        }


# --------------------------------------------------------------------------------------
# Sounding (input of the soil inversion)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class Sounding:
    """An apparent-resistivity sounding curve.

    For ``wenner`` give ``spacing_m`` (the a-spacing). For ``schlumberger`` give ``spacing_m``
    (s = AB/2) and optionally ``mn_m`` (full potential-electrode separation MN; ``None`` means
    the ideal MN -> 0 limit). For ``general`` give the four electrode distances. Apparent
    resistivities are in Ohm*m. ``rel_error`` is the fractional standard error per point.
    """

    array: ArrayType
    rho_a_ohm_m: np.ndarray
    spacing_m: np.ndarray | None = None
    mn_m: np.ndarray | None = None
    r_am_m: np.ndarray | None = None
    r_bm_m: np.ndarray | None = None
    r_an_m: np.ndarray | None = None
    r_bn_m: np.ndarray | None = None
    rel_error: np.ndarray | None = None
    label: str = ""

    def __post_init__(self) -> None:
        rho_a = _positive_1d("rho_a_ohm_m", self.rho_a_ohm_m)
        n = rho_a.size
        object.__setattr__(self, "rho_a_ohm_m", rho_a)

        def _opt(name: str, v):
            if v is None:
                return None
            arr = np.asarray(v, dtype=float)
            if arr.ndim == 0:
                arr = np.full(n, float(arr))
            arr = _positive_1d(name, arr)
            if arr.size != n:
                raise ValueError(f"{name} must have {n} entries to match rho_a_ohm_m")
            return arr

        if self.array in ("wenner", "schlumberger"):
            if self.spacing_m is None:
                raise ValueError(f"{self.array} sounding requires spacing_m")
            object.__setattr__(self, "spacing_m", _opt("spacing_m", self.spacing_m))
            mn = _opt("mn_m", self.mn_m)
            if mn is not None:
                if self.array == "wenner":
                    raise ValueError("mn_m applies to Schlumberger soundings only")
                if np.any(mn >= 2.0 * self.spacing_m):
                    raise ValueError("Schlumberger MN must be smaller than AB (mn_m < 2*spacing_m)")
            object.__setattr__(self, "mn_m", mn)
            for name in ("r_am_m", "r_bm_m", "r_an_m", "r_bn_m"):
                if getattr(self, name) is not None:
                    raise ValueError(f"{name} is only used with array='general'")
        elif self.array == "general":
            for name in ("r_am_m", "r_bm_m", "r_an_m", "r_bn_m"):
                if getattr(self, name) is None:
                    raise ValueError(f"general array requires {name}")
                object.__setattr__(self, name, _opt(name, getattr(self, name)))
            if self.spacing_m is not None:
                object.__setattr__(self, "spacing_m", _opt("spacing_m", self.spacing_m))
        else:
            raise ValueError(f"unknown array type {self.array!r}")

        if self.rel_error is not None:
            object.__setattr__(self, "rel_error", _opt("rel_error", self.rel_error))

    @property
    def n(self) -> int:
        return int(self.rho_a_ohm_m.size)

    @property
    def electrode_distances_m(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(r_AM, r_BM, r_AN, r_BN) for every reading.

        An ideal Schlumberger sounding (``mn_m`` is ``None``) is reported with b = 0, which the
        forward model treats as the analytic MN -> 0 limit.
        """
        if self.array == "wenner":
            a = self.spacing_m
            return a, 2.0 * a, 2.0 * a, a
        if self.array == "schlumberger":
            s = self.spacing_m
            b = (self.mn_m / 2.0) if self.mn_m is not None else np.zeros_like(s)
            return s - b, s + b, s + b, s - b
        return self.r_am_m, self.r_bm_m, self.r_an_m, self.r_bn_m

    @property
    def geometric_factor_m(self) -> np.ndarray:
        """K such that rho_a = K * V/I (design 4.1(a)). Undefined (inf) for ideal Schlumberger."""
        return geometric_factor(*self.electrode_distances_m)

    @property
    def abscissa_m(self) -> np.ndarray:
        """Characteristic spacing for plotting and seeding: a (Wenner), AB/2 (Schlumberger),
        or the mean current-to-potential distance for general arrays."""
        if self.spacing_m is not None:
            return self.spacing_m
        return 0.5 * (self.r_am_m + self.r_bn_m)

    @classmethod
    def wenner(cls, a_m, rho_a_ohm_m, rel_error=None, label: str = "") -> Sounding:
        return cls(
            "wenner",
            np.asarray(rho_a_ohm_m, float),
            spacing_m=np.asarray(a_m, float),
            rel_error=rel_error,
            label=label,
        )

    @classmethod
    def schlumberger(
        cls, s_m, rho_a_ohm_m, mn_m=None, rel_error=None, label: str = ""
    ) -> Sounding:
        return cls(
            "schlumberger",
            np.asarray(rho_a_ohm_m, float),
            spacing_m=np.asarray(s_m, float),
            mn_m=None if mn_m is None else np.asarray(mn_m, float),
            rel_error=rel_error,
            label=label,
        )

    @classmethod
    def general(
        cls, r_am_m, r_bm_m, r_an_m, r_bn_m, rho_a_ohm_m, rel_error=None, label: str = ""
    ) -> Sounding:
        return cls(
            "general",
            np.asarray(rho_a_ohm_m, float),
            r_am_m=r_am_m,
            r_bm_m=r_bm_m,
            r_an_m=r_an_m,
            r_bn_m=r_bn_m,
            rel_error=rel_error,
            label=label,
        )


def geometric_factor(r_am, r_bm, r_an, r_bn) -> np.ndarray:
    """General four-electrode geometric factor K = 2*pi / (1/r_AM - 1/r_BM - 1/r_AN + 1/r_BN).

    Reduces to 2*pi*a for Wenner and pi*(s^2 - b^2)/(2*b) for Schlumberger (s = AB/2, b = MN/2).
    """
    r_am, r_bm, r_an, r_bn = (np.asarray(x, dtype=float) for x in (r_am, r_bm, r_an, r_bn))
    with np.errstate(divide="ignore"):
        denom = 1.0 / r_am - 1.0 / r_bm - 1.0 / r_an + 1.0 / r_bn
    return 2.0 * np.pi / denom


def apparent_resistivity_from_readings(k_m, v_over_i_ohm) -> np.ndarray:
    """rho_a = K * (V/I) (design 4.1(a))."""
    return np.asarray(k_m, float) * np.asarray(v_over_i_ohm, float)


# --------------------------------------------------------------------------------------
# Conductors, energization, observation (consumed from Phase 2 on)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Material:
    sigma_c_s_per_m: float
    mu_r: float = 1.0


@dataclass(frozen=True)
class Coating:
    resistance_ohm_m2: float
    thickness_m: float
    eps_r: float


@dataclass(frozen=True, eq=False)
class Conductor:
    name: str
    kind: ConductorKind
    geometry: Polyline
    radius_m: float
    gmr_m: float
    material: Material
    coating: Coating | None = None
    wall_thickness_m: float | None = None


@dataclass(frozen=True)
class Termination:
    conductor: str
    at: str | float  # "start", "end", or chainage in metres
    type: Literal["ground", "open", "insulating_joint"] = "ground"
    shunt_resistance_ohm: float | None = None


@dataclass(frozen=True)
class PhasorCurrent:
    conductor: str
    magnitude_a: float
    angle_deg: float = 0.0


@dataclass(frozen=True)
class FaultSpec:
    faulted_phase: str
    total_fault_a: float | None  # None only until a source model (lines.source) has solved it
    split_factor: float  # IEEE 367 earth-return portion; case input, never defaulted
    angle_deg: float = 0.0  # phase of the fault current: a given total_fault_a is the reference phasor at 0 deg; a source model (lines.source) hands over its solved angle so the pre-fault currents of the other phases keep their relation to it


@dataclass(frozen=True)
class EnergizationCase:
    mode: Literal["steady_state", "fault"]
    frequency_hz: float
    currents: tuple[PhasorCurrent, ...] = ()
    harmonics_hz: tuple[float, ...] = ()
    fault: FaultSpec | None = None


@dataclass(frozen=True)
class ObservationRequest:
    name: str
    along: str
    spacing_m: float
    reach_m: float = 1.0
    stride_m: float = 1.0
