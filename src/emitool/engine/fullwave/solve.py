"""Full-wave nodal solve and frequency sweep (Phase 9c).

The nodal assembly is that of ``mom.solve_grounding_frequency`` with the full-wave matrices of
``kernels``::

    V_a - V_b = sum_k Z_jk I_s,k           (series branches, mutual coupling included)
    (V_a + V_b)/2 = sum_k P_jk I_leak,k    (leakage through the medium)
    A^T I_s + B^T I_leak = I_inj           (KCL at the nodes)

    => [ A^T Z^-1 A + B^T P^-1 B ] V = I_inj

Excitation: a current I injected at one node with its return at remote earth (the grounding
case, Z = V_inj / I), or injected at one node and extracted at a second one (``return_point``),
which by linearity is the reading of a delta-gap voltage source between the two nodes,
Z = (V_inj - V_ret) / I; the free-space dipole check uses it.

Segment-length rule (documented numerical control): every segment must be shorter than
``wavelength_m(f_max) / segments_per_wavelength`` with the complex wavelength 2 pi / |k| of the
medium at the highest frequency solved; ``SEGMENTS_PER_WAVELENGTH`` = 10 is the published rule of
thumb of the full-wave grounding literature (Grcev). A coarser segmentation is refused with a
message naming the limit; the check is made on the segments as cut, not on the requested maximum.

Thin-wire rule (documented numerical control): every segment must be at least
``THIN_WIRE_MIN_LENGTH_OVER_RADIUS`` = 8 radii long, the segment-length guideline for the thin-wire
kernel of the NEC-2 user's guide (Burke and Poggio, 1981, part III, wire modelling guidelines: the
kernel assumes a uniform circumferential current and the observation point on the wire surface,
and its error stays below about 1 % for segments longer than eight radii). Shorter segments are
refused with a message naming the segment, its length and radius.

Static reference (documented bound): ``impedance_static_reference_ohm`` takes the uniform
first-order gauge term off the Lorenz-gauge impedance. The term is the first order of
e^{-j k R} / R = 1 / R - j k + k^2 R / 2 + ..., uniform only while |k| R is small over every pair of
segments and images, so the static reference is reported only while |k| D <=
``STATIC_REFERENCE_KD_MAX`` = 0.3, with D the diagonal of the bounding box of the nodes and their
mirror images (the second-order term is then at most 15 % of the first-order one at the farthest
pair; on the 10 m rod the uniform term fits P - P_static within 7.3 % at the bound and within 13 %
at |k| D = 0.56, unit test). Above the bound the value is NaN in the engine, null in the summary
and absent from the plot; the raw impedance is unaffected.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from emitool.engine.fullwave import kernels
from emitool.engine.grounding import mom

SEGMENTS_PER_WAVELENGTH = 10  # numerical control: segments no longer than this fraction of 2 pi / |k| at f_max
THIN_WIRE_MIN_LENGTH_OVER_RADIUS = 8.0  # thin-wire kernel guideline of the NEC-2 user's guide (Burke and Poggio 1981)
STATIC_REFERENCE_KD_MAX = 0.3  # the first-order gauge term is reported while |k| D <= this (module docstring)


def max_segment_m(medium: kernels.Medium, frequency_hz: float, segments_per_wavelength: int = SEGMENTS_PER_WAVELENGTH) -> float:
    """Longest segment the rule allows at ``frequency_hz``."""
    if segments_per_wavelength < 1:
        raise ValueError("segments_per_wavelength must be >= 1")
    return medium.wavelength_m(frequency_hz) / float(segments_per_wavelength)


def check_segmentation(seg: mom.Segmentation, medium: kernels.Medium, f_max_hz: float, segments_per_wavelength: int = SEGMENTS_PER_WAVELENGTH) -> float:
    """Refuse a segmentation whose longest segment exceeds the rule at ``f_max_hz``; return the limit."""
    allowed = max_segment_m(medium, f_max_hz, segments_per_wavelength)
    longest = float(np.max(seg.length))
    if longest > allowed * (1.0 + 1e-12):
        raise ValueError(
            f"full-wave segment-length rule: segments up to {longest:.3g} m exceed the limit {allowed:.3g} m "
            f"(one {segments_per_wavelength}th of the complex wavelength 2 pi / |k| = {medium.wavelength_m(f_max_hz):.3g} m "
            f"in the medium at {f_max_hz:g} Hz); set analysis.max_segment_m <= {allowed:.3g} or lower segments_per_wavelength"
        )
    return allowed


def _check_burial(seg: mom.Segmentation, medium: kernels.Medium) -> None:
    if medium.interface and np.any(np.concatenate([seg.a[:, 2], seg.b[:, 2]]) > kernels.GRADE_TOL_M):
        raise ValueError("full-wave earth model: conductors must be buried or at grade (z <= 0); use Medium.free_space() for conductors in air")


def check_thin_wire(seg: mom.Segmentation, min_length_over_radius: float = THIN_WIRE_MIN_LENGTH_OVER_RADIUS) -> None:
    """Refuse a segmentation with a segment shorter than ``min_length_over_radius`` radii (the
    thin-wire kernel assumption, module docstring)."""
    ratio = seg.length / seg.radius
    i = int(np.argmin(ratio))
    if ratio[i] < min_length_over_radius:
        raise ValueError(
            f"full-wave thin-wire rule: segment {i} is {seg.length[i]:.3g} m long for a radius of {seg.radius[i]:.3g} m "
            f"(length / radius = {ratio[i]:.3g}); the thin-wire kernel (uniform circumferential current, observation "
            f"on the wire surface) needs segments of at least {min_length_over_radius:g} radii (NEC-2 user's guide "
            f"guideline, Burke and Poggio 1981); raise analysis.max_segment_m or merge short conductor pieces"
        )


def largest_dimension_m(seg: mom.Segmentation, interface: bool) -> float:
    """D of the static-reference bound: the diagonal of the bounding box of the nodes and, with an
    interface, their mirror images (an upper bound of the largest pair distance)."""
    pts = seg.nodes
    if interface:
        pts = np.concatenate([pts, kernels.mirror(pts)])
    return float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))


@dataclass(frozen=True, eq=False)
class FullwaveSolution:
    segmentation: mom.Segmentation
    medium: kernels.Medium
    frequency_hz: float
    injection_node: int
    return_node: int | None
    injection_a: float
    node_potentials: np.ndarray
    leakage_a: np.ndarray
    series_currents_a: np.ndarray
    n_gauss: int = 4

    @property
    def impedance_ohm(self) -> complex:
        """V_inj / I, or (V_inj - V_ret) / I with a return node (Lorenz-gauge potentials)."""
        v = self.node_potentials[self.injection_node]
        if self.return_node is not None:
            v = v - self.node_potentials[self.return_node]
        return complex(v / self.injection_a)

    @property
    def gauge_offset_ohm(self) -> complex:
        """The uniform first-order Lorenz-gauge term of the node potentials per ampere injected
        (``kernels.Medium.gauge_offset_ohm``); subtract it to compare with the quasi-static GPR."""
        return self.medium.gauge_offset_ohm(self.frequency_hz)

    @property
    def largest_dimension_m(self) -> float:
        return largest_dimension_m(self.segmentation, self.medium.interface)

    @property
    def static_reference_kd(self) -> float:
        """|k| D, the argument of the static-reference bound (module docstring)."""
        return float(abs(self.medium.wavenumber(self.frequency_hz)) * self.largest_dimension_m)

    @property
    def static_reference_valid(self) -> bool:
        """True while the first-order gauge term is a uniform shift (|k| D within the bound) or the
        injection has two nodes (no uniform term at all)."""
        return self.return_node is not None or self.static_reference_kd <= STATIC_REFERENCE_KD_MAX

    @property
    def impedance_static_reference_ohm(self) -> complex:
        """The impedance with the uniform first-order gauge term taken off: the resistance the
        quasi-static ``freq_grounding`` solve tends to at low frequency (the reactance of horizontal
        elements differs by the vector-potential image, ``kernels`` docstring). A two-node injection
        carries no uniform term (it cancels in the difference), so it equals ``impedance_ohm`` there.
        NaN above the bound |k| D <= ``STATIC_REFERENCE_KD_MAX``, where the expansion behind the
        term no longer holds."""
        if self.return_node is not None:
            return self.impedance_ohm
        if not self.static_reference_valid:
            return complex(float("nan"), float("nan"))
        return self.impedance_ohm - self.gauge_offset_ohm

    @property
    def gpr_v(self) -> float:
        return float(abs(self.node_potentials[self.injection_node]))

    @property
    def far_node(self) -> int:
        d = np.linalg.norm(self.segmentation.nodes - self.segmentation.nodes[self.injection_node][None, :], axis=1)
        return int(np.argmax(d))

    def surface_potential(self, points, chunk: int = 512) -> np.ndarray:
        """Complex scalar potential at ``points`` through the full-wave kernel."""
        return kernels.potential_rows(points, self.segmentation, self.medium, self.frequency_hz, self.n_gauss, chunk) @ self.leakage_a

    def touch_voltage(self, points) -> np.ndarray:
        return np.abs(self.node_potentials[self.injection_node] - self.surface_potential(points))

    def step_voltage(self, points_a, points_b) -> np.ndarray:
        return np.abs(self.surface_potential(points_a) - self.surface_potential(points_b))

    def summary(self) -> dict:
        z = self.impedance_ohm
        c = self.gauge_offset_ohm
        k = self.medium.wavenumber(self.frequency_hz)
        g = self.medium.mit_coefficient(self.frequency_hz)
        v = np.abs(self.node_potentials)
        zs = self.impedance_static_reference_ohm
        valid = self.static_reference_valid
        zs_row = {"real": zs.real, "imag": zs.imag, "magnitude": abs(zs), "angle_deg": float(np.degrees(np.angle(zs)))} if valid else {"real": None, "imag": None, "magnitude": None, "angle_deg": None}
        zs_row.update({"valid": bool(valid), "kd": self.static_reference_kd})
        return {
            "frequency_hz": float(self.frequency_hz),
            "impedance_ohm": {"real": z.real, "imag": z.imag, "magnitude": abs(z), "angle_deg": float(np.degrees(np.angle(z)))},
            "impedance_static_reference_ohm": zs_row,
            "gauge_offset_ohm": {"real": c.real, "imag": c.imag},
            "gpr_v": self.gpr_v,
            "injection_a": self.injection_a,
            "node_potential_min_v": float(v.min()),
            "node_potential_max_v": float(v.max()),
            "far_node_potential_ratio": float(v[self.far_node] / v[self.injection_node]),
            "wavenumber_per_m": {"real": k.real, "imag": k.imag},
            "skin_depth_m": self.medium.skin_depth_m(self.frequency_hz),
            "wavelength_m": self.medium.wavelength_m(self.frequency_hz),
            "mit_coefficient": {"real": g.real, "imag": g.imag},
        }


def _prepare(electrodes, medium, max_segment_m_, f_max_hz, segments_per_wavelength, junction_tol_m, connect_crossings) -> tuple[mom.Segmentation, float]:
    """Segmentation (the engine's cutter and node detection), burial check, segment-length rule;
    returns the segmentation and the rule's limit at ``f_max_hz``."""
    seg = mom.segment_electrodes(electrodes, max_segment_m_, junction_tol_m=junction_tol_m, connect_crossings=connect_crossings)
    _check_burial(seg, medium)
    check_thin_wire(seg)
    return seg, check_segmentation(seg, medium, f_max_hz, segments_per_wavelength)


def _nodes(seg: mom.Segmentation, injection_node, injection_point, return_node, return_point) -> tuple[int, int | None]:
    if injection_node is None:
        injection_node = 0 if injection_point is None else seg.nearest_node(injection_point)
    if return_node is None and return_point is not None:
        return_node = seg.nearest_node(return_point)
    if return_node is not None and int(return_node) == int(injection_node):
        raise ValueError("the return node coincides with the injection node; a two-node injection needs two distinct nodes")
    return int(injection_node), None if return_node is None else int(return_node)


def _solve_at(seg, electrodes, medium, frequency_hz, injection_a, inj, ret, n_gauss, static) -> FullwaveSolution:
    p, z = kernels.matrices(seg, electrodes, medium, frequency_hz, n_gauss, static)
    a_inc = seg.incidence()
    b_avg = seg.averaging()
    x_series = np.linalg.solve(z, a_inc.astype(complex))  # Z^-1 A
    x_leak = np.linalg.solve(p, b_avg.astype(complex))  # P^-1 B
    y_node = a_inc.T @ x_series + b_avg.T @ x_leak
    rhs = np.zeros(seg.n_nodes, dtype=complex)
    rhs[inj] += injection_a
    if ret is not None:
        rhs[ret] -= injection_a
    v = np.linalg.solve(y_node, rhs)
    return FullwaveSolution(seg, medium, float(frequency_hz), inj, ret, float(injection_a), v, x_leak @ v, x_series @ v, int(n_gauss))


def solve_fullwave(
    electrodes: list[mom.Electrode],
    medium: kernels.Medium,
    frequency_hz: float,
    injection_a: float = 1.0,
    injection_point=None,
    injection_node: int | None = None,
    return_point=None,
    return_node: int | None = None,
    max_segment_m: float = 1.0,
    n_gauss: int = 4,
    segments_per_wavelength: int = SEGMENTS_PER_WAVELENGTH,
    junction_tol_m: float = 0.0,
    connect_crossings: bool = True,
) -> FullwaveSolution:
    """Full-wave solve at one frequency: node potentials, segment currents, leakage, the input
    impedance at the injection node (module docstring)."""
    if frequency_hz <= 0.0:
        raise ValueError("frequency_hz must be > 0")
    seg, _ = _prepare(electrodes, medium, max_segment_m, frequency_hz, segments_per_wavelength, junction_tol_m, connect_crossings)
    inj, ret = _nodes(seg, injection_node, injection_point, return_node, return_point)
    return _solve_at(seg, electrodes, medium, frequency_hz, injection_a, inj, ret, n_gauss, kernels.StaticParts.build(seg, n_gauss))


@dataclass(frozen=True, eq=False)
class FullwaveSweep:
    """Solutions at the sorted sweep frequencies, sharing one segmentation."""

    frequencies_hz: np.ndarray
    solutions: tuple[FullwaveSolution, ...]
    segments_per_wavelength: int
    allowed_max_segment_m: float
    elapsed_s: float = 0.0

    @property
    def impedance_ohm(self) -> np.ndarray:
        return np.array([s.impedance_ohm for s in self.solutions], dtype=complex)

    @property
    def impedance_static_reference_ohm(self) -> np.ndarray:
        return np.array([s.impedance_static_reference_ohm for s in self.solutions], dtype=complex)

    @property
    def gpr_v(self) -> np.ndarray:
        return np.array([s.gpr_v for s in self.solutions], dtype=float)

    @property
    def segmentation(self) -> mom.Segmentation:
        return self.solutions[0].segmentation

    @property
    def medium(self) -> kernels.Medium:
        return self.solutions[0].medium

    def summary(self) -> dict:
        rows = [s.summary() for s in self.solutions]
        z = self.impedance_ohm
        k_max = int(np.argmax(np.abs(z)))
        seg = self.segmentation
        first = self.solutions[0]
        f_max = float(self.frequencies_hz[-1])
        valid_f = [float(s.frequency_hz) for s in self.solutions if s.static_reference_valid]
        return {
            "n_frequencies": int(self.frequencies_hz.size),
            "frequencies_hz": [float(f) for f in self.frequencies_hz],
            "sweep": rows,
            "low_frequency": rows[0],
            "max_magnitude": {"frequency_hz": float(self.frequencies_hz[k_max]), "magnitude": float(abs(z[k_max])), "angle_deg": float(np.degrees(np.angle(z[k_max])))},
            "segment_rule": {
                "segments_per_wavelength": int(self.segments_per_wavelength),
                "max_segment_m": float(np.max(seg.length)),
                "allowed_max_segment_m": float(self.allowed_max_segment_m),
                "f_max_hz": f_max,
                "wavelength_m_at_f_max": self.medium.wavelength_m(f_max),
                "skin_depth_m_at_f_max": self.medium.skin_depth_m(f_max),
            },
            "static_reference": {
                "kd_max": STATIC_REFERENCE_KD_MAX,
                "largest_dimension_m": first.largest_dimension_m,
                "valid_up_to_hz": max(valid_f) if valid_f else None,
                "thin_wire_min_length_over_radius": THIN_WIRE_MIN_LENGTH_OVER_RADIUS,
                "min_length_over_radius": float(np.min(seg.length / seg.radius)),
            },
            "medium": self.medium.summary(),
            "n_segments": seg.n,
            "n_nodes": seg.n_nodes,
            "total_length_m": float(seg.length.sum()),
            "injection": {"node": first.injection_node, "return_node": first.return_node, "injection_a": first.injection_a, "point_m": [float(v) for v in seg.nodes[first.injection_node]]},
            "timing": {"sweep_s": float(self.elapsed_s)},
            "notes": [
                "impedance_ohm is the Lorenz-gauge scalar potential of the injection node per ampere, the harmonic impedance as Grcev and Dawalibi 1990 define it (V / I with V the scalar potential of the feed computed from the leakage currents in the Lorenz gauge); gauge_offset_ohm is its uniform first-order term -j k (1 + Gamma) / (4 pi (sigma + j omega eps)), and impedance_static_reference_ohm takes it off, which is the resistance the quasi-static freq_grounding solve tends to at low frequency",
                f"impedance_static_reference_ohm is reported only while |k| D <= {STATIC_REFERENCE_KD_MAX:g} (D the bounding-box diagonal of the nodes and their images, {first.largest_dimension_m:.3g} m here), where the first-order expansion behind the gauge term holds; null above that frequency ({max(valid_f) if valid_f else 'none'} Hz here)",
                "the modified image theory images the vector potential of a horizontal current element with +Gamma, the limit for electrode dimensions large against the skin depth; while the electrode is small against the skin depth this over-estimates the inductance of horizontal conductors against the quasi-static freq_grounding solve by about (ln(l / h) - 1) / (ln(2 l / a) - 1) (1.34, measured 1.36 at 1 kHz, for a 20 m, 5 mm wire 0.5 m deep); the resistance, the potentials and the currents and the reactance of vertical rods agree (docs/fullwave.md)",
                "homogeneous earth with the modified image theory interface; thin wires (segments of at least 8 radii, NEC-2 guideline); no layered full-wave kernel",
            ],
        }


def sweep_fullwave(
    electrodes: list[mom.Electrode],
    medium: kernels.Medium,
    frequencies_hz,
    injection_a: float = 1.0,
    injection_point=None,
    injection_node: int | None = None,
    return_point=None,
    return_node: int | None = None,
    max_segment_m: float = 1.0,
    n_gauss: int = 4,
    segments_per_wavelength: int = SEGMENTS_PER_WAVELENGTH,
    junction_tol_m: float = 0.0,
    connect_crossings: bool = True,
) -> FullwaveSweep:
    """Harmonic impedance Z(f) over an explicit list of frequencies: one segmentation checked at
    the highest frequency, the static kernels built once, one solve per frequency."""
    freqs = np.unique(np.asarray(list(frequencies_hz), dtype=float))
    if freqs.size == 0 or np.any(freqs <= 0.0):
        raise ValueError("the sweep needs at least one positive frequency")
    t0 = time.perf_counter()
    seg, allowed = _prepare(electrodes, medium, max_segment_m, float(freqs[-1]), segments_per_wavelength, junction_tol_m, connect_crossings)
    inj, ret = _nodes(seg, injection_node, injection_point, return_node, return_point)
    static = kernels.StaticParts.build(seg, n_gauss)
    sols = tuple(_solve_at(seg, electrodes, medium, float(f), injection_a, inj, ret, n_gauss, static) for f in freqs)
    return FullwaveSweep(freqs, sols, int(segments_per_wavelength), allowed, time.perf_counter() - t0)
