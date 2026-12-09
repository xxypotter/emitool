"""Opt-in oracle comparison for frequency-domain grounding (design 6.2). Run with ``pytest --run-oracle``.

The user prepares ``tests/data/private/grounding_oracle_*.toml`` (git-ignored) by typing in the
reference results of their own grounding runs made with another program and kept privately. No
output file of another program is parsed here, and no reference values ship with the repository.
Format::

    [meta]            source, notes, length_unit = "m" (default) | "ft" (coordinates, radii and
                      thicknesses copied from an imperial report, with z positive downward,
                      which is flipped here)
    [soil]            model = "uniform" | "two_layer" | "multilayer";  rho_ohm_m = [..];
                      thickness_m = [..] or thickness_ft = [..]
    [energization]    frequency_hz, injection_a (modulus), optional injection_conductor and
                      injection_at ("start" | "end"; the first conductor's start when absent)
    [conductor_types] optional conductor type codes: code = { resistivity_pu_copper, mu_r } or { sigma_c, mu_r }
    [[conductors]] or conductors = [..]
                      name, start / end (or start_m / end_m), radius (or radius_m), and either
                      type (a code above) or resistivity_pu_copper / sigma_c and mu_r
    [reference]       the reference results: gpr_v, segments (how many segments the reference
                      solve used; one for a single unsplit conductor, the subdivision count
                      otherwise), observation_points_m or _ft, observation_potential_v (moduli),
                      kernel_tolerance_pct, gpr_tolerance_pct, observation_tolerance_pct,
                      node_detection_threshold_ft or _m (the node detection distance of the
                      reference solve, passed to the segmenter's junction detection)

Comparisons: (1) single-conductor, single-segment fixtures: with the reference segmentation and
leakage our Green's function must reproduce the reference earth potentials at its observation
points; (2) every fixture: our frequency-domain solve must land within the stated band of the
reference GPR (with the reference segment count when the case is a single conductor, and with a
fine segmentation), and our potentials at the reference observation points within the stated
band, except for points on the conductors themselves.
"""

from __future__ import annotations

import tomllib

import numpy as np
import pytest

from emitool.engine.geometry import Polyline
from emitool.engine.grounding import greens, mom
from emitool.engine.models import SoilModel
from emitool.engine.units import ft_to_m

SIGMA_COPPER = 5.8e7


def _fixtures(data_dir):
    files = sorted((data_dir / "private").glob("grounding_oracle_*.toml"))
    if not files:
        pytest.skip("no grounding oracle fixture (tests/data/private/grounding_oracle_*.toml)")
    out = []
    for p in files:
        with open(p, "rb") as fh:
            out.append((p.name, tomllib.load(fh)))
    return out


def _scale(raw) -> float:
    unit = raw.get("meta", {}).get("length_unit", "m")
    if unit == "m":
        return 1.0
    if unit == "ft":
        return ft_to_m(1.0)
    raise ValueError(f"unknown length_unit {unit!r}")


def _soil_model(raw) -> SoilModel:
    soil = raw["soil"]
    if "thickness_ft" in soil:
        th = tuple(ft_to_m(float(t)) for t in soil["thickness_ft"])
    else:
        th = tuple(float(t) for t in soil.get("thickness_m", []))
    return SoilModel(tuple(float(r) for r in soil["rho_ohm_m"]), th)


def _point(raw, p) -> np.ndarray:
    """Fixture coordinates to engine metres with z <= 0 below grade (imperial fixtures give z positive downward)."""
    q = np.asarray(p, dtype=float)
    if raw.get("meta", {}).get("length_unit", "m") == "ft":
        return np.array([ft_to_m(q[0]), ft_to_m(q[1]), -ft_to_m(q[2])])
    return q


def _conductor_ends(raw, c) -> tuple[np.ndarray, np.ndarray]:
    if "start_m" in c:
        return np.asarray(c["start_m"], dtype=float), np.asarray(c["end_m"], dtype=float)
    return _point(raw, c["start"]), _point(raw, c["end"])


def _radius(raw, c) -> float:
    return float(c["radius_m"]) if "radius_m" in c else float(c["radius"]) * _scale(raw)


def _material(raw, c) -> tuple[float, float]:
    spec = dict(raw.get("conductor_types", {}).get(str(c["type"]), {})) if "type" in c else {}
    spec.update({k: c[k] for k in ("sigma_c", "resistivity_pu_copper", "mu_r") if k in c})
    sigma = float(spec["sigma_c"]) if "sigma_c" in spec else SIGMA_COPPER / float(spec.get("resistivity_pu_copper", 1.0))
    return sigma, float(spec.get("mu_r", 1.0))


def _electrodes(raw) -> list[mom.Electrode]:
    out = []
    for c in raw["conductors"]:
        a, b = _conductor_ends(raw, c)
        sigma, mu_r = _material(raw, c)
        out.append(mom.Electrode(c["name"], Polyline(np.array([a, b])), _radius(raw, c), sigma, mu_r))
    return out


def _observation_points(raw) -> np.ndarray:
    ref = raw["reference"]
    if "observation_points_ft" in ref:
        return np.array([_point(raw, p) for p in ref["observation_points_ft"]])
    return np.asarray(ref["observation_points_m"], dtype=float)


def _injection_point(raw, electrodes) -> np.ndarray:
    e = raw["energization"]
    name = e.get("injection_conductor", electrodes[0].name)
    el = next(x for x in electrodes if x.name == name)
    return el.geometry.points_m[-1] if e.get("injection_at", "start") == "end" else el.geometry.points_m[0]


def _off_conductor_mask(points: np.ndarray, seg: mom.Segmentation, factor: float = 10.0) -> np.ndarray:
    ab = seg.b - seg.a
    rel = points[:, None, :] - seg.a[None, :, :]
    t = np.clip(np.sum(rel * ab[None], axis=2) / np.sum(ab * ab, axis=1)[None], 0.0, 1.0)
    dist = np.linalg.norm(rel - t[:, :, None] * ab[None], axis=2).min(axis=1)
    return dist > factor * seg.radius.max()


def test_green_function_at_observation_points(data_dir):
    for name, raw in _fixtures(data_dir):
        ref = raw["reference"]
        if int(ref.get("segments", 0)) != 1 or len(raw["conductors"]) != 1:
            continue  # the kernel check needs the reference leakage per segment, which is only known for one segment
        soil = greens.from_soil_model(_soil_model(raw))
        c = raw["conductors"][0]
        a0, b0 = _conductor_ends(raw, c)
        a = np.array([b0])  # deep end first; orientation does not matter
        b = np.array([a0])
        pts = _observation_points(raw)
        phi = soil.line_potential(pts, a, b, _radius(raw, c)) @ np.array([float(raw["energization"]["injection_a"])])
        want = np.asarray(ref["observation_potential_v"], dtype=float)
        tol = float(ref.get("kernel_tolerance_pct", 0.2)) / 100.0
        assert np.allclose(phi, want, rtol=tol), f"{name}: ours {phi}, reference {want}"


def test_gpr_within_band(data_dir):
    for name, raw in _fixtures(data_dir):
        ref = raw["reference"]
        model = _soil_model(raw)
        electrodes = _electrodes(raw)
        f = float(raw["energization"]["frequency_hz"])
        i_inj = float(raw["energization"]["injection_a"])
        tol = float(ref.get("gpr_tolerance_pct", 5.0)) / 100.0
        inj = _injection_point(raw, electrodes)
        junction = {"junction_tol_m": ft_to_m(float(ref["node_detection_threshold_ft"])) if "node_detection_threshold_ft" in ref else float(ref.get("node_detection_threshold_m", 0.0))}
        if len(electrodes) == 1:
            total_length = sum(e.geometry.length_m for e in electrodes)
            same = mom.solve_grounding_frequency(electrodes, model, f, injection_a=i_inj, injection_point=inj, max_segment_m=total_length / max(int(ref.get("segments", 1)), 1) * 1.001, **junction)
            assert same.gpr_v == pytest.approx(float(ref["gpr_v"]), rel=tol), f"{name}: same segmentation {same.gpr_v:.2f} V vs reference {ref['gpr_v']}"
        fine = mom.solve_grounding_frequency(electrodes, model, f, injection_a=i_inj, injection_point=inj, max_segment_m=0.25, **junction)
        assert fine.gpr_v == pytest.approx(float(ref["gpr_v"]), rel=tol), f"{name}: fine segmentation {fine.gpr_v:.2f} V vs reference {ref['gpr_v']} ({fine.segmentation.n} segments)"
        # observation potentials from our fine solve stay within the band as well, except for points
        # on the conductors themselves (there the value follows the local leakage density, which a
        # uniform segment of a coarser reference solve cannot resolve)
        if "observation_points_m" in ref or "observation_points_ft" in ref:
            pts = _observation_points(raw)
            off = _off_conductor_mask(pts, fine.segmentation)
            if np.any(off):
                phi = np.abs(fine.surface_potential(pts[off]))
                want = np.asarray(ref["observation_potential_v"], dtype=float)[off]
                tol_obs = float(ref.get("observation_tolerance_pct", ref.get("gpr_tolerance_pct", 5.0))) / 100.0
                worst = float(np.max(np.abs(phi / want - 1.0)))
                assert np.allclose(phi, want, rtol=tol_obs), f"{name}: worst observation deviation {100 * worst:.2f} % (band {100 * tol_obs:g} %)"
