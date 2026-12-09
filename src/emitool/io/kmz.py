"""KMZ / KML route import and ROW case generation (Phase 7).

Reads Placemarks (points, line strings, polygons, multi-geometries) from KMZ archives or KML
files with the standard library (zipfile + ElementTree, namespace-agnostic), projects longitude
and latitude to local metres (UTM through pyproj when installed, otherwise an equirectangular
plane about the data centroid, accurate to a few parts in 1e3 over tens of kilometres), offsets a
powerline centreline laterally to place the conductors of a cross-section, converts structures
(point placemarks, or the centreline vertices when the file follows the "vertex = structure"
convention) to span lengths along the line, and assembles a case file from a project template
whose non-geometry sections (soil, energization, criteria, terminations, ``[fault_ladder]``) are the
engineer's data. Bulk geometry goes to CSV sidecars (design 3.1).

Conventions: a positive ``lateral_m`` places a conductor to the left of the centreline's direction
of travel (vertex order, source to load); heights are ``height_m`` above grade; the pipe depth
comes from the template pipe geometry unless given. A point placemark named ``Origin`` (a
shared-origin convention) becomes the local (0, 0) so that cases generated from several files of
one corridor share a frame; without it UTM coordinates are kept as they are.

Grounding side (item G, the substation and pole-ground front end): ``build_grounding_case``
turns polygon placemarks into closed buried rings, line placemarks into buried bars, point
placemarks into vertical rods and, on request, generates an axis-aligned mesh inside a polygon
(bars across the bounding box clipped to the polygon by exact segment-polygon intersection with
the even-odd rule, concave polygons allowed, plus the perimeter ring). Electrode data (depth,
radius, rod length, material) come from the template's ``ground_electrode`` conductors or from
explicit arguments; soil, injection, analysis settings, criteria and the surface grid come from
the template (the grid can also be generated from a polygon's bounds plus a margin). The
generated pieces are joined by the engine's node detection (``analysis.junction_tolerance_m``).
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from emitool.engine.geometry import Polyline
from emitool.io.tomlw import dump_toml

__all__ = [
    "Placemark",
    "LocalProjection",
    "read_kmz",
    "read_kml_bytes",
    "find_placemark",
    "find_placemarks",
    "local_projection",
    "offset_polyline",
    "chainage_of_points",
    "polyline_from_lonlat",
    "placemark_summary",
    "inventory",
    "build_row_case",
    "clip_axis_line",
    "point_in_polygon",
    "polygon_area",
    "mesh_in_polygon",
    "build_grounding_case",
    "dump_toml",
]

EARTH_RADIUS_M = 6_371_008.8


# --------------------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class Placemark:
    name: str
    kind: str  # point | line | polygon
    parts: tuple[np.ndarray, ...]  # each (N, 3): lon, lat, alt
    folder: tuple[str, ...] = ()
    description: str = ""
    holes: tuple[np.ndarray, ...] = ()  # polygons: inner boundaries (innerBoundaryIs rings), each (N, 3)

    @property
    def lonlat(self) -> np.ndarray:
        return np.vstack(self.parts)

    @property
    def n_points(self) -> int:
        return int(sum(p.shape[0] for p in self.parts))

    @property
    def path(self) -> str:
        return "/".join((*self.folder, self.name))


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _parse_coordinates(text: str) -> np.ndarray:
    rows = []
    for tok in (text or "").split():
        vals = tok.split(",")
        if len(vals) < 2:
            continue
        lon, lat = float(vals[0]), float(vals[1])
        alt = float(vals[2]) if len(vals) > 2 and vals[2] != "" else 0.0
        rows.append((lon, lat, alt))
    if not rows:
        raise ValueError("empty <coordinates>")
    return np.array(rows, dtype=float)


def _find_text(elem, local_tag: str) -> str:
    for sub in elem.iter():
        if _local(sub.tag) == local_tag:
            return sub.text or ""
    return ""


def _rings(elem) -> list[np.ndarray]:
    return [_parse_coordinates(_find_text(sub, "coordinates")) for sub in elem.iter() if _local(sub.tag) == "LinearRing"]


def _geometries(elem) -> list[tuple[str, np.ndarray, tuple[np.ndarray, ...]]]:
    """``(kind, coordinates, holes)`` triples; only a Polygon's inner boundaries fill ``holes``."""
    out: list[tuple[str, np.ndarray, tuple[np.ndarray, ...]]] = []
    for child in elem:
        tag = _local(child.tag)
        if tag == "Point":
            out.append(("point", _parse_coordinates(_find_text(child, "coordinates")), ()))
        elif tag == "LineString":
            out.append(("line", _parse_coordinates(_find_text(child, "coordinates")), ()))
        elif tag == "LinearRing":
            out.append(("polygon", _parse_coordinates(_find_text(child, "coordinates")), ()))
        elif tag == "Polygon":
            outer = [r for sub in child if _local(sub.tag) == "outerBoundaryIs" for r in _rings(sub)]
            inner = [r for sub in child if _local(sub.tag) == "innerBoundaryIs" for r in _rings(sub)]
            if not outer:  # a file without outerBoundaryIs: the first ring in document order
                outer = _rings(child)[:1]
            if outer:
                out.append(("polygon", outer[0], tuple(inner)))
        elif tag == "MultiGeometry":
            out.extend(_geometries(child))
    return out


def _child_text(elem, local_tag: str) -> str:
    return next((c.text or "" for c in elem if _local(c.tag) == local_tag), "").strip()


def _walk(elem, folder: tuple[str, ...], out: list[Placemark]) -> None:
    for child in elem:
        tag = _local(child.tag)
        if tag in ("Document", "Folder"):
            name = _child_text(child, "name")
            _walk(child, folder + ((name,) if name else ()), out)
        elif tag == "Placemark":
            geoms = _geometries(child)
            if not geoms:
                continue
            kinds = {k for k, _, _ in geoms}
            kind = "line" if "line" in kinds else ("polygon" if "polygon" in kinds else "point")
            parts = tuple(g for k, g, _ in geoms if k == kind)
            holes = tuple(h for k, _, hs in geoms if k == kind for h in hs)
            name = _child_text(child, "name") or f"unnamed-{len(out) + 1}"
            out.append(Placemark(name, kind, parts, folder, _child_text(child, "description"), holes))


def read_kml_bytes(data: bytes) -> list[Placemark]:
    root = ET.fromstring(data)
    out: list[Placemark] = []
    _walk(root, (), out)
    return out


def read_kmz(path: str | Path) -> list[Placemark]:
    """Placemarks of a .kmz (first .kml inside, doc.kml preferred) or a .kml file."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".kml":
        return read_kml_bytes(p.read_bytes())
    if suffix != ".kmz":
        raise ValueError(f"{p.name}: expected a .kmz or .kml file (this reader opens nothing else)")
    with zipfile.ZipFile(p) as z:
        kmls = [n for n in z.namelist() if n.lower().endswith(".kml")]
        if not kmls:
            raise ValueError(f"{p.name}: no .kml inside the archive")
        name = next((n for n in kmls if n.lower().endswith("doc.kml")), kmls[0])
        return read_kml_bytes(z.read(name))


def find_placemark(placemarks: list[Placemark], name: str) -> Placemark:
    """Exact name, then unique case-insensitive substring match on name or folder path."""
    exact = [pm for pm in placemarks if pm.name == name]
    if len(exact) == 1:
        return exact[0]
    low = name.lower()
    hits = [pm for pm in placemarks if low in pm.name.lower() or low in pm.path.lower()]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise KeyError(f"no placemark matches {name!r}")
    raise KeyError(f"{name!r} matches several placemarks: {[pm.path for pm in hits]}")


def find_placemarks(placemarks: list[Placemark], pattern: str, kind: str | None = None) -> list[Placemark]:
    rx = re.compile(pattern, re.IGNORECASE)
    return [pm for pm in placemarks if rx.search(pm.name) and (kind is None or pm.kind == kind)]


def placemark_summary(pm: Placemark, proj: LocalProjection | None = None) -> dict[str, Any]:
    """JSON-ready inventory row: kind, counts, lon/lat extent and (for lines) the projected length."""
    ll = pm.lonlat
    d: dict[str, Any] = {
        "name": pm.name,
        "kind": pm.kind,
        "folder": list(pm.folder),
        "path": pm.path,
        "n_points": pm.n_points,
        "parts": len(pm.parts),
        "holes": len(pm.holes),
        "lon_min": float(ll[:, 0].min()),
        "lon_max": float(ll[:, 0].max()),
        "lat_min": float(ll[:, 1].min()),
        "lat_max": float(ll[:, 1].max()),
        "description": pm.description,
        "length_m": 0.0,
    }
    if pm.kind in ("line", "polygon") and proj is not None:
        d["length_m"] = float(sum(np.sum(np.linalg.norm(np.diff(proj.to_local(part), axis=0), axis=1)) for part in pm.parts))
    return d


def inventory(placemarks: list[Placemark], projection: str = "auto") -> tuple[LocalProjection | None, list[dict[str, Any]]]:
    """One projection for the whole file (centroid of every vertex) and a summary row per placemark."""
    if not placemarks:
        return None, []
    proj = local_projection(np.vstack([pm.lonlat for pm in placemarks]), projection)
    return proj, [placemark_summary(pm, proj) for pm in placemarks]


# --------------------------------------------------------------------------------------
# Projection
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LocalProjection:
    """Longitude/latitude to local metres. ``origin_xy`` is subtracted from the projected values."""

    kind: str  # utm | equirectangular
    library: str  # pyproj | builtin
    lon0: float
    lat0: float
    crs: str
    origin_xy: tuple[float, float] = (0.0, 0.0)
    origin_lonlat: tuple[float, float] | None = None
    _transformer: Any = field(default=None, repr=False, compare=False)

    def _project(self, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._transformer is not None:
            x, y = self._transformer.transform(lon, lat)
            return np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        x = EARTH_RADIUS_M * np.radians(lon - self.lon0) * np.cos(np.radians(self.lat0))
        y = EARTH_RADIUS_M * np.radians(lat - self.lat0)
        return x, y

    def to_local(self, lonlat) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(lonlat, dtype=float))
        x, y = self._project(arr[:, 0], arr[:, 1])
        return np.column_stack([x - self.origin_xy[0], y - self.origin_xy[1]])

    def to_lonlat(self, xy) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(xy, dtype=float))
        x = arr[:, 0] + self.origin_xy[0]
        y = arr[:, 1] + self.origin_xy[1]
        if self._transformer is not None:
            lon, lat = self._transformer.transform(x, y, direction="INVERSE")
            return np.column_stack([lon, lat])
        lon = self.lon0 + np.degrees(x / (EARTH_RADIUS_M * np.cos(np.radians(self.lat0))))
        lat = self.lat0 + np.degrees(y / EARTH_RADIUS_M)
        return np.column_stack([lon, lat])

    def with_origin(self, lonlat) -> LocalProjection:
        """The same projection with its (0, 0) moved to ``lonlat``."""
        lon, lat = float(lonlat[0]), float(lonlat[1])
        x, y = self._project(np.array([lon]), np.array([lat]))
        return LocalProjection(self.kind, self.library, self.lon0, self.lat0, self.crs, (float(x[0]), float(y[0])), (lon, lat), self._transformer)

    @property
    def frame(self) -> str:
        if self.origin_lonlat is None:
            return self.crs
        return f"{self.crs} minus origin (lon {self.origin_lonlat[0]:.7f}, lat {self.origin_lonlat[1]:.7f}; E {self.origin_xy[0]:.3f} m, N {self.origin_xy[1]:.3f} m)"


def local_projection(lonlat, method: str = "auto") -> LocalProjection:
    """UTM (WGS84, zone from the centroid) through pyproj when available, else the built-in plane."""
    arr = np.atleast_2d(np.asarray(lonlat, dtype=float))
    lon0, lat0 = float(np.mean(arr[:, 0])), float(np.mean(arr[:, 1]))
    if method not in ("auto", "utm", "equirectangular"):
        raise ValueError(f"projection method {method!r}: use auto, utm or equirectangular")
    if method in ("auto", "utm"):
        try:
            from pyproj import CRS, Transformer

            zone = int(np.floor((lon0 + 180.0) / 6.0)) + 1
            epsg = (32600 if lat0 >= 0.0 else 32700) + zone
            crs = CRS.from_epsg(epsg)
            tr = Transformer.from_crs(CRS.from_epsg(4326), crs, always_xy=True)
            return LocalProjection("utm", "pyproj", lon0, lat0, f"EPSG:{epsg}", (0.0, 0.0), None, tr)
        except ImportError:
            if method == "utm":
                raise
    return LocalProjection("equirectangular", "builtin", lon0, lat0, f"equirectangular lon0={lon0:.6f} lat0={lat0:.6f} R={EARTH_RADIUS_M:.1f}")


# --------------------------------------------------------------------------------------
# Planar helpers
# --------------------------------------------------------------------------------------
def dedupe_points(xy: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    keep = [0]
    for k in range(1, xy.shape[0]):
        if np.linalg.norm(xy[k] - xy[keep[-1]]) > tol:
            keep.append(k)
    return xy[keep]


def offset_polyline(xy, lateral_m: float, miter_limit: float = 4.0) -> np.ndarray:
    """Parallel offset of a 2-D polyline; positive lateral = left of the direction of travel."""
    pts = dedupe_points(np.atleast_2d(np.asarray(xy, dtype=float))[:, :2])
    if pts.shape[0] < 2:
        raise ValueError("a polyline needs at least two distinct points")
    seg = np.diff(pts, axis=0)
    seg /= np.linalg.norm(seg, axis=1)[:, None]
    normals = np.column_stack([-seg[:, 1], seg[:, 0]])  # left normals
    out = np.empty_like(pts)
    out[0] = pts[0] + lateral_m * normals[0]
    out[-1] = pts[-1] + lateral_m * normals[-1]
    for k in range(1, pts.shape[0] - 1):
        n = normals[k - 1] + normals[k]
        nn = np.linalg.norm(n)
        if nn < 1e-12:  # reversal
            out[k] = pts[k] + lateral_m * normals[k - 1]
            continue
        n /= nn
        cos_half = float(np.dot(n, normals[k]))
        scale = 1.0 / max(cos_half, 1.0 / miter_limit)
        out[k] = pts[k] + lateral_m * scale * n
    return out


def chainage_of_points(line_xy, points_xy) -> np.ndarray:
    """Chainage along ``line_xy`` of the nearest point to each of ``points_xy``."""
    line = np.atleast_2d(np.asarray(line_xy, dtype=float))[:, :2]
    pts = np.atleast_2d(np.asarray(points_xy, dtype=float))[:, :2]
    a = line[:-1]
    ab = line[1:] - a
    l2 = np.sum(ab * ab, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(np.sqrt(l2))])
    out = np.empty(pts.shape[0])
    for i, p in enumerate(pts):
        t = np.clip(np.sum((p - a) * ab, axis=1) / np.where(l2 > 0, l2, 1.0), 0.0, 1.0)
        q = a + t[:, None] * ab
        d = np.linalg.norm(p - q, axis=1)
        k = int(np.argmin(d))
        out[i] = cum[k] + t[k] * np.sqrt(l2[k])
    return out


def polyline_from_lonlat(lonlat, proj: LocalProjection, z_m: float, lateral_m: float = 0.0) -> Polyline:
    xy = dedupe_points(proj.to_local(lonlat))
    if lateral_m != 0.0:
        xy = offset_polyline(xy, lateral_m)
    return Polyline(np.column_stack([xy, np.full(xy.shape[0], float(z_m))]))


# --------------------------------------------------------------------------------------
# Case generation
# --------------------------------------------------------------------------------------
def _write_sidecar(path: Path, poly: Polyline, decimals: int = 4) -> Path:
    lines = ["x_m,y_m,z_m"] + [f"{p[0]:.{decimals}f},{p[1]:.{decimals}f},{p[2]:.{decimals}f}" for p in poly.points_m]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _resolve_origin(placemarks: list[Placemark], origin: str | None) -> Placemark | None:
    """``auto``: the point placemark named Origin when there is one; ``none``: keep raw coordinates."""
    if origin in (None, "auto"):
        hits = [pm for pm in placemarks if pm.kind == "point" and pm.name.strip().lower() == "origin"]
        if not hits:
            return None
        first = hits[0].lonlat[0, :2]
        if all(np.allclose(pm.lonlat[0, :2], first, atol=1e-7) for pm in hits):
            return hits[0]
        raise ValueError("several point placemarks named Origin sit at different places; pick one with origin=<name>")
    if origin == "none":
        return None
    pm = find_placemark(placemarks, origin)
    if pm.kind != "point":
        raise ValueError(f"origin {origin!r} is a {pm.kind} placemark, not a point")
    return pm


def _faulted_phase(template: dict[str, Any]) -> str | None:
    fc = template.get("fault_ladder") or {}
    if fc.get("faulted_phase"):
        return str(fc["faulted_phase"])
    fault = (template.get("energization") or {}).get("fault") or {}
    return str(fault["faulted_phase"]) if fault.get("faulted_phase") else None


def build_row_case(
    template: dict[str, Any],
    placemarks: list[Placemark],
    pipe_name: str,
    circuits: list[tuple[str, dict[str, Any]]],
    out_path: str | Path,
    towers: str | None = None,
    pipe_depth_m: float | None = None,
    projection: str = "auto",
    case_name: str | None = None,
    origin: str | None = "auto",
    fault_tower: int | None = None,
) -> dict[str, Any]:
    """Assemble a case dictionary (and CSV sidecars next to ``out_path``) from a template.

    ``circuits`` pairs a centreline placemark name with its cross-section dictionary (a TOML file
    with ``[[conductors]]`` entries carrying ``lateral_m`` and ``height_m`` besides the usual
    conductor fields). ``towers`` is ``"vertices"`` (every centreline vertex is a structure) or a
    regular expression matched against point placemark names; the structures of the circuit that
    carries the faulted phase set the ``[fault_ladder]`` span lengths and ladder origin.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stem = out_path.stem
    pipe_pm = find_placemark(placemarks, pipe_name)
    if pipe_pm.kind != "line":
        raise ValueError(f"pipe placemark {pipe_pm.path!r} is a {pipe_pm.kind}, not a line string")
    if len(pipe_pm.parts) != 1:
        raise ValueError(f"pipe placemark {pipe_pm.path!r} has {len(pipe_pm.parts)} parts; split multi-part lines into one placemark each")
    if not circuits:
        raise ValueError("give at least one powerline centreline with its cross-section")
    circuit_pms = []
    for line_name, xs in circuits:
        pm = find_placemark(placemarks, line_name)
        if pm.kind != "line":
            raise ValueError(f"line placemark {pm.path!r} is a {pm.kind}, not a line string")
        if len(pm.parts) != 1:
            raise ValueError(f"line placemark {pm.path!r} has {len(pm.parts)} parts; split multi-part lines into one placemark each")
        if not xs.get("conductors"):
            raise ValueError(f"the cross-section for {pm.name!r} has no [[conductors]] entries")
        circuit_pms.append((pm, xs))
    origin_pm = _resolve_origin(placemarks, origin)
    proj = local_projection(np.vstack([pipe_pm.lonlat] + [pm.lonlat for pm, _ in circuit_pms]), projection)
    if origin_pm is not None:
        proj = proj.with_origin(origin_pm.lonlat[0])

    tpl_conductors = template.get("conductors", [])
    tpl_pipe = next((c for c in tpl_conductors if c.get("kind") == "pipe"), None)
    if tpl_pipe is None:
        raise ValueError("the template needs a pipe conductor (radius, gmr, material, coating)")
    if pipe_depth_m is None:
        geom = tpl_pipe.get("geometry")
        if geom and geom.get("points_m"):
            pipe_depth_m = -float(geom["points_m"][0][2])
        else:
            raise ValueError("give pipe_depth_m: the template pipe has no inline geometry to take it from")

    conductors: list[dict[str, Any]] = []
    sidecars: list[str] = []
    pipe_poly = polyline_from_lonlat(pipe_pm.lonlat, proj, -abs(pipe_depth_m))
    pipe_csv = _write_sidecar(out_path.parent / f"{stem}_pipe.csv", pipe_poly)
    sidecars.append(pipe_csv.name)
    pipe_entry = {k: v for k, v in tpl_pipe.items() if k not in ("geometry", "geometry_file", "geometry_grid")}
    pipe_entry["geometry_file"] = pipe_csv.name
    conductors.append(pipe_entry)

    polys: dict[str, Polyline] = {}
    circuit_of: dict[str, int] = {}
    circuit_info = []
    for k, (pm, xs) in enumerate(circuit_pms):
        centre_xy = dedupe_points(proj.to_local(pm.lonlat))
        names = []
        for xc in xs["conductors"]:
            name = str(xc["name"])
            if name in polys or name == pipe_entry.get("name"):
                raise ValueError(f"conductor name {name!r} is used twice (cross-sections and the pipe need distinct names)")
            poly = polyline_from_lonlat(pm.lonlat, proj, float(xc["height_m"]), float(xc.get("lateral_m", 0.0)))
            csv = _write_sidecar(out_path.parent / f"{stem}_{name}.csv", poly)
            entry = {kk: v for kk, v in xc.items() if kk not in ("lateral_m", "height_m")}
            entry["geometry_file"] = csv.name
            conductors.append(entry)
            sidecars.append(csv.name)
            polys[name] = poly
            circuit_of[name] = k
            names.append(name)
        circuit_info.append({"placemark": pm.path, "n_vertices": int(centre_xy.shape[0]), "length_m": float(np.sum(np.linalg.norm(np.diff(centre_xy, axis=0), axis=1))), "conductors": names})

    case = {k: v for k, v in template.items()}
    case["conductors"] = conductors
    meta = dict(case.get("meta", {}))
    meta["name"] = case_name or stem
    meta["description"] = f"generated from {pipe_pm.path} and {', '.join(pm.path for pm, _ in circuit_pms)}; frame {proj.frame}"
    case["meta"] = meta

    info: dict[str, Any] = {
        "crs": proj.crs,
        "projection": proj.kind,
        "frame": proj.frame,
        "origin": None if origin_pm is None else {"placemark": origin_pm.path, "lon": float(origin_pm.lonlat[0, 0]), "lat": float(origin_pm.lonlat[0, 1])},
        "pipe": {"placemark": pipe_pm.path, "length_m": pipe_poly.length_m, "depth_m": float(abs(pipe_depth_m))},
        "pipe_length_m": pipe_poly.length_m,
        "line_length_m": circuit_info[0]["length_m"],
        "circuits": circuit_info,
        "conductors": [c["name"] for c in conductors],
        "sidecars": sidecars,
    }

    faulted = _faulted_phase(template)
    if towers:
        ref_name = faulted if faulted in polys else next(iter(polys))
        ref_pm = circuit_pms[circuit_of[ref_name]][0]
        ref_xy = polys[ref_name].points_m[:, :2]
        if towers == "vertices":
            tower_xy = dedupe_points(proj.to_local(ref_pm.lonlat))
            tower_source = f"vertices of {ref_pm.path}"
        else:
            pts = find_placemarks(placemarks, towers, kind="point")
            if len(pts) < 2:
                raise ValueError(f"tower pattern {towers!r} matched {len(pts)} point placemarks; need at least two")
            tower_xy = proj.to_local(np.vstack([t.lonlat[:1] for t in pts]))
            tower_source = f"{len(pts)} point placemarks matching {towers!r}"
        chain = np.sort(chainage_of_points(ref_xy, tower_xy))
        spans = np.diff(chain)
        if np.any(spans <= 0.0):
            raise ValueError("two structures project onto the same chainage along the line")
        info["towers"] = {"source": tower_source, "along": ref_name, "count": int(chain.size), "chainage_m": [float(c) for c in chain], "span_lengths_m": [float(s) for s in spans]}
        if case.get("fault_ladder") is not None:
            fc = dict(case["fault_ladder"])
            fc["span_lengths_m"] = [float(s) for s in spans]
            fc.pop("span_m", None)
            fc.pop("n_spans", None)
            fc["origin_chainage_m"] = float(chain[0])
            if fault_tower is not None:
                fc["fault_tower"] = int(fault_tower)
            if fc.get("tower_resistances_ohm") is not None and len(fc["tower_resistances_ohm"]) != spans.size - 1:
                raise ValueError(f"template tower_resistances_ohm has {len(fc['tower_resistances_ohm'])} values; the structures give {spans.size - 1} intermediate towers")
            if not 1 <= int(fc.get("fault_tower", 1)) <= spans.size - 1:
                raise ValueError(f"fault_tower {fc.get('fault_tower')} is outside the {spans.size - 1} intermediate towers given by the structures; pass fault_tower")
            case["fault_ladder"] = fc
    elif fault_tower is not None:
        if case.get("fault_ladder") is None:
            raise ValueError("fault_tower needs a [fault_ladder] block in the template")
        fc = dict(case["fault_ladder"])
        fc["fault_tower"] = int(fault_tower)
        case["fault_ladder"] = fc
    return {"case": case, "info": info}


# --------------------------------------------------------------------------------------
# Grounding front end (item G): polygons to rings, lines to bars, points to rods, meshes
# --------------------------------------------------------------------------------------
_EDGE_TOL_M = 1e-6  # a mesh line this close to the bounding-box edge is the perimeter, not a bar


def _closed_ring(xy, tol: float = 1e-6) -> np.ndarray:
    """Vertices of a closed polygon ring (first vertex repeated at the end) in the plane.

    Raises when the last vertex does not repeat the first (a polygon that is not closed) or when
    fewer than three distinct vertices remain after removing consecutive duplicates.
    """
    pts = np.atleast_2d(np.asarray(xy, dtype=float))[:, :2]
    if pts.shape[0] < 4 or np.linalg.norm(pts[0] - pts[-1]) > tol:
        gap = float(np.linalg.norm(pts[0] - pts[-1])) if pts.shape[0] else float("nan")
        raise ValueError(f"polygon is not closed: the last vertex must repeat the first (gap {gap:.3f} m)")
    inner = dedupe_points(pts[:-1], tol)
    if inner.shape[0] < 3:
        raise ValueError("polygon needs at least three distinct vertices")
    return np.vstack([inner, inner[:1]])


def clip_axis_line(ring_xy, axis: int, c: float, tol: float = 1e-9, snap: float = _EDGE_TOL_M) -> list[tuple[float, float]]:
    """Intervals of the line ``coordinate[axis] = c`` that lie inside a closed polygon.

    Exact segment-line intersection with the half-open rule (an edge counts when its ``axis``
    coordinates satisfy ``a <= c < b`` or ``b <= c < a``), so a line through a vertex is counted
    once and an edge collinear with the line is skipped; the sorted crossings pair up by the
    even-odd rule into the inside intervals (concave polygons give several). Vertex coordinates
    within ``snap`` of the line are taken as exactly on it, so an edge collinear with the line
    within ``snap`` is skipped and the crossings of the adjacent edges land on its end points
    (projection round-off on a vertex drawn on a grid line must not turn a collinear edge into a
    crossing; ``mesh_in_polygon`` passes the node detection tolerance, so a reflex corner drawn
    a few millimetres off a grid line stops the bar there instead of running it along the edge).
    Intervals shorter than ``tol`` are dropped. Returns ``(low, high)`` pairs along the other axis.
    """
    ring = _closed_ring(ring_xy)
    other = 1 - axis
    cross: list[float] = []
    for p, q in zip(ring[:-1], ring[1:], strict=False):
        a, b = float(p[axis]), float(q[axis])
        a = c if abs(a - c) <= snap else a
        b = c if abs(b - c) <= snap else b
        if (a <= c < b) or (b <= c < a):
            t = (c - a) / (b - a)
            cross.append(float(p[other] + t * (q[other] - p[other])))
    cross.sort()
    return [(cross[k], cross[k + 1]) for k in range(0, len(cross) - 1, 2) if cross[k + 1] - cross[k] > tol]


def point_in_polygon(point, ring_xy, tol: float = 0.0) -> bool:
    """Even-odd test; a point within ``tol`` of the boundary counts as inside."""
    ring = _closed_ring(ring_xy)
    p = np.asarray(point, dtype=float)[:2]
    inside = False
    for a, b in zip(ring[:-1], ring[1:], strict=False):
        ab = b - a
        l2 = float(np.dot(ab, ab))
        t = float(np.clip(np.dot(p - a, ab) / l2, 0.0, 1.0)) if l2 > 0.0 else 0.0
        if np.linalg.norm(p - (a + t * ab)) <= tol:
            return True
        if (a[1] <= p[1] < b[1]) or (b[1] <= p[1] < a[1]):
            x = a[0] + (p[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0])
            if x > p[0]:
                inside = not inside
    return inside


def polygon_area(ring_xy) -> float:
    """Shoelace area of a closed ring, square metres."""
    ring = _closed_ring(ring_xy)
    x, y = ring[:-1, 0], ring[:-1, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _ring_length(ring: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(ring, axis=0), axis=1)))


def mesh_in_polygon(ring_xy, spacing_x_m: float, spacing_y_m: float, tol: float = 1e-9, edge_tol_m: float = _EDGE_TOL_M) -> dict[str, Any]:
    """Axis-aligned bars across a polygon's bounding box, clipped to the polygon, plus its perimeter.

    Lines sit at ``x_min + k spacing_x`` and ``y_min + k spacing_y`` for k = 1, 2, ... strictly
    inside the bounding box (the box edges belong to the perimeter ring): a line closer than
    ``edge_tol_m`` to the far edge is dropped, so a 42.004 m yard drawn at centimetre precision
    with a 7 m spacing does not get a sixth line 4 mm inside its perimeter (the builder passes
    the node detection tolerance). Each line is clipped by ``clip_axis_line`` with the same
    tolerance as its ``snap``, so bars stop at the boundary of a concave polygon and a polygon
    edge collinear with a line within the tolerance is treated as on it (the bar ends at that
    edge rather than overlapping it). Returns the bars as ``((x0, y0), (x1, y1))`` pairs, a parallel
    ``labels`` list ``(axis, line index, piece index, pieces on that line)``, the closed ``ring``
    and the statistics (lines, bars, lengths, area).
    """
    if spacing_x_m <= 0.0 or spacing_y_m <= 0.0:
        raise ValueError("mesh spacing must be > 0 in both directions")
    ring = _closed_ring(ring_xy)
    lo, hi = ring.min(axis=0), ring.max(axis=0)
    edge_tol = max(float(edge_tol_m), _EDGE_TOL_M)
    bars: list[tuple[tuple[float, float], tuple[float, float]]] = []
    labels: list[tuple[str, int, int, int]] = []
    n_lines = {"x": 0, "y": 0}
    for axis, name, spacing in ((0, "x", spacing_x_m), (1, "y", spacing_y_m)):
        k = 1
        while lo[axis] + k * spacing < hi[axis] - edge_tol:
            c = float(lo[axis] + k * spacing)
            pieces = clip_axis_line(ring, axis, c, tol, snap=edge_tol)
            if pieces:
                n_lines[name] += 1
            for j, (u0, u1) in enumerate(pieces):
                p0 = (c, u0) if axis == 0 else (u0, c)
                p1 = (c, u1) if axis == 0 else (u1, c)
                bars.append((p0, p1))
                labels.append((name, k, j, len(pieces)))
            k += 1
    bars_length = float(sum(np.hypot(p1[0] - p0[0], p1[1] - p0[1]) for p0, p1 in bars))
    perimeter = _ring_length(ring)
    return {
        "ring": ring,
        "bars": bars,
        "labels": labels,
        "spacing_x_m": float(spacing_x_m),
        "spacing_y_m": float(spacing_y_m),
        "edge_tol_m": edge_tol,
        "bbox": {"x_min_m": float(lo[0]), "x_max_m": float(hi[0]), "y_min_m": float(lo[1]), "y_max_m": float(hi[1])},
        "area_m2": polygon_area(ring),
        "n_lines_x": n_lines["x"],
        "n_lines_y": n_lines["y"],
        "n_bars": len(bars),
        "bars_length_m": bars_length,
        "perimeter_length_m": perimeter,
        "total_length_m": bars_length + perimeter,
    }


def _slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return s or "element"


def _select(placemarks: list[Placemark], selector: str, kind: str, regex: bool, what: str) -> list[Placemark]:
    """Placemarks of ``kind`` matching ``selector``: the exact name, else every placemark whose
    name or folder path contains it (case-insensitive); with ``regex`` a pattern searched in the name."""
    pool = [pm for pm in placemarks if pm.kind == kind]
    if regex:
        rx = re.compile(selector, re.IGNORECASE)
        hits = [pm for pm in pool if rx.search(pm.name)]
    else:
        hits = [pm for pm in pool if pm.name == selector]
        if not hits:
            low = selector.lower()
            hits = [pm for pm in pool if low in pm.name.lower() or low in pm.path.lower()]
    if not hits:
        raise ValueError(f"{what} selector {selector!r} matches no {kind} placemark (the file holds {len(pool)} {kind} placemarks)")
    return hits


def _template_electrodes(template: dict[str, Any]) -> dict[str, dict[str, Any] | None]:
    """Electrode data carried by the template's ``ground_electrode`` conductors.

    A ``geometry_grid`` conductor or an inline conductor whose vertices share one depth is the
    horizontal electrode (depth, radius, gmr, material); an inline conductor whose vertices share
    x and y is the vertical one (top depth, length, radius, gmr, material). Several of one kind
    must agree. Conductors with ``geometry_file`` sidecars or sloped geometry are not inspected.
    """
    horiz: list[dict[str, Any]] = []
    vert: list[dict[str, Any]] = []
    for c in template.get("conductors", []):
        if c.get("kind") != "ground_electrode":
            continue
        common = {"radius_m": float(c["radius_m"]), "gmr_m": c.get("gmr_m"), "material": c.get("material"), "conductor": str(c["name"])}
        grid = c.get("geometry_grid")
        geom = c.get("geometry") or {}
        if grid:
            horiz.append({"depth_m": float(grid["depth_m"]), **common})
        elif geom.get("points_m"):
            pts = np.asarray(geom["points_m"], dtype=float)
            if np.ptp(pts[:, 2]) <= 1e-9:
                horiz.append({"depth_m": -float(pts[0, 2]), **common})
            elif np.ptp(pts[:, 0]) <= 1e-9 and np.ptp(pts[:, 1]) <= 1e-9:
                vert.append({"top_depth_m": -float(pts[:, 2].max()), "length_m": float(np.ptp(pts[:, 2])), **common})

    def consistent(items: list[dict[str, Any]], keys: tuple[str, ...], label: str) -> dict[str, Any] | None:
        if not items:
            return None
        first = items[0]
        for it in items[1:]:
            for k in keys:
                if abs(float(it[k]) - float(first[k])) > 1e-12:
                    raise ValueError(f"the template's {label} electrodes disagree on {k} ({first['conductor']}: {first[k]}, {it['conductor']}: {it[k]}); give it explicitly")
            g0, g1 = first["gmr_m"], it["gmr_m"]
            if (g0 is None) != (g1 is None) or (g0 is not None and abs(float(g0) - float(g1)) > 1e-12):
                raise ValueError(f"the template's {label} electrodes disagree on gmr_m ({first['conductor']}: {g0}, {it['conductor']}: {g1}); give it explicitly")
            if it["material"] != first["material"]:
                raise ValueError(f"the template's {label} electrodes disagree on material ({first['conductor']}: {first['material']}, {it['conductor']}: {it['material']}); keep one material per electrode kind")
        return first

    return {"horizontal": consistent(horiz, ("depth_m", "radius_m"), "horizontal"), "vertical": consistent(vert, ("top_depth_m", "length_m", "radius_m"), "vertical")}


def _electrode_data(template: dict[str, Any], need_bars: bool, need_rods: bool, depth_m, radius_m, gmr_m, rod_length_m, rod_radius_m) -> dict[str, Any]:
    """Resolve depth, radii, gmr, rod length and materials from the arguments, else the template.
    Nothing is defaulted; every missing value names the option that supplies it. The gmr is only
    a schema field for grounding conductors (the solvers use the radius): it follows the template
    conductor, or equals the radius when the radius is given explicitly without a gmr."""
    tpl = _template_electrodes(template)
    h, v = tpl["horizontal"], tpl["vertical"]
    src: dict[str, str] = {}
    if depth_m is not None:
        depth, src["depth_m"] = float(depth_m), "option"
    elif h is not None:
        depth, src["depth_m"] = h["depth_m"], f"template conductor {h['conductor']!r}"
    elif v is not None:
        depth, src["depth_m"] = v["top_depth_m"], f"template conductor {v['conductor']!r} (rod top)"
    else:
        raise ValueError("electrode depth below grade is missing: the template has no ground_electrode conductor to take it from; give depth_m (--depth-m)")
    if depth <= 0.0:
        raise ValueError(f"electrode depth must be > 0 m below grade, got {depth}")
    out: dict[str, Any] = {"depth_m": depth, "radius_m": None, "gmr_m": None, "material": None, "rod_length_m": None, "rod_radius_m": None, "rod_gmr_m": None, "rod_material": None}
    if need_bars:
        if radius_m is not None:
            out["radius_m"], src["radius_m"] = float(radius_m), "option"
            out["gmr_m"] = float(gmr_m) if gmr_m is not None else float(radius_m)
        elif h is not None:
            out["radius_m"], src["radius_m"] = h["radius_m"], f"template conductor {h['conductor']!r}"
            out["gmr_m"] = float(gmr_m) if gmr_m is not None else float(h["gmr_m"] if h["gmr_m"] is not None else h["radius_m"])
        else:
            raise ValueError("bar radius is missing: the template has no horizontal ground_electrode conductor; give radius_m (--radius-m)")
        mat = (h or {}).get("material") or (v or {}).get("material")
        if mat is None:
            raise ValueError("electrode material (sigma_c, mu_r) is missing: add a ground_electrode conductor with a material block to the template")
        out["material"] = dict(mat)
        src["material"] = f"template conductor {(h or v)['conductor']!r}"
    if need_rods:
        if rod_length_m is not None:
            out["rod_length_m"], src["rod_length_m"] = float(rod_length_m), "option"
        elif v is not None:
            out["rod_length_m"], src["rod_length_m"] = v["length_m"], f"template conductor {v['conductor']!r}"
        else:
            raise ValueError("rod length is missing: the template has no vertical ground_electrode conductor; give rod_length_m (--rod-length-m)")
        if out["rod_length_m"] <= 0.0:
            raise ValueError("rod length must be > 0 m")
        if rod_radius_m is not None:
            out["rod_radius_m"], src["rod_radius_m"] = float(rod_radius_m), "option"
            out["rod_gmr_m"] = float(rod_radius_m)
        elif v is not None:
            out["rod_radius_m"], src["rod_radius_m"] = v["radius_m"], f"template conductor {v['conductor']!r}"
            out["rod_gmr_m"] = float(v["gmr_m"] if v["gmr_m"] is not None else v["radius_m"])
        else:
            raise ValueError("rod radius is missing: the template has no vertical ground_electrode conductor; give rod_radius_m (--rod-radius-m)")
        mat = (v or {}).get("material") or (h or {}).get("material")
        if mat is None:
            raise ValueError("rod material (sigma_c, mu_r) is missing: add a ground_electrode conductor with a material block to the template")
        out["rod_material"] = dict(mat)
        src["rod_material"] = f"template conductor {(v or h)['conductor']!r}"
    out["sources"] = src
    return out


def build_grounding_case(
    template: dict[str, Any],
    placemarks: list[Placemark],
    out_path: str | Path,
    *,
    rings: list[str] | tuple[str, ...] = (),
    bars: str | None = None,
    rods: str | None = None,
    mesh: str | None = None,
    spacing_x_m: float | None = None,
    spacing_y_m: float | None = None,
    regex: bool = False,
    depth_m: float | None = None,
    radius_m: float | None = None,
    gmr_m: float | None = None,
    rod_length_m: float | None = None,
    rod_radius_m: float | None = None,
    inject: str | None = None,
    margin_m: float | None = None,
    junction_tol_m: float | None = None,
    inline: bool = False,
    projection: str = "auto",
    origin: str | None = "auto",
    case_name: str | None = None,
) -> dict[str, Any]:
    """Assemble a grounding case (and CSV sidecars next to ``out_path``) from KMZ placemarks.

    ``rings`` selects polygon placemarks that become closed buried rings, ``bars`` line
    placemarks that become buried bars (their vertices at the electrode depth; altitudes are
    ignored, a line never becomes a rod), ``rods`` point placemarks that become vertical rods
    from the electrode depth down by the rod length, ``mesh`` one polygon filled with an
    axis-aligned mesh (``mesh_in_polygon``) plus its perimeter. Selectors are exact names, else
    substrings (one or several hits), or regular expressions with ``regex``. Element names are
    the slugs of the placemark names (``Main grid Bar u1`` becomes ``main_grid_bar_u1``); mesh
    pieces are ``<slug>_x01``, ``<slug>_y01`` (``_x01_2`` for a second piece on a concave line)
    and ``<slug>_perimeter``. Electrode data follow ``_electrode_data``; everything else is the
    template's. ``inject`` renames the conductor of the template's injections; ``margin_m``
    replaces the bounds of the template's ``surface_grid`` observations by the mesh polygon's
    (else the first ring's) bounding box plus the margin; ``junction_tol_m`` overrides
    ``analysis.junction_tolerance_m``; ``inline`` writes two-vertex elements (rods, mesh bars)
    as inline geometry instead of sidecars. With an ``Origin`` pin the projection is centred on
    the pin (zone or plane) so every file of the site shares the frame exactly.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stem = out_path.stem
    rings = list(rings or ())
    if not (rings or bars or rods or mesh):
        raise ValueError("nothing to build: select at least one of rings, bars, rods or a mesh polygon")
    if mesh is not None and (spacing_x_m is None or spacing_y_m is None):
        raise ValueError("a mesh needs both spacings (--spacing-x and --spacing-y, metres)")
    if mesh is None and (spacing_x_m is not None or spacing_y_m is not None):
        raise ValueError("spacing_x_m / spacing_y_m (--spacing-x, --spacing-y) apply to a generated mesh only; give the mesh polygon (--mesh NAME) or drop the spacings")
    notes: list[str] = []
    origin_pm = _resolve_origin(placemarks, origin)
    ring_pms = [pm for sel in rings for pm in _select(placemarks, sel, "polygon", regex, "ring")]
    bar_pms = _select(placemarks, bars, "line", regex, "bars") if bars else []
    rod_pms = _select(placemarks, rods, "point", regex, "rods") if rods else []
    if origin_pm is not None and any(pm is origin_pm for pm in rod_pms):
        rod_pms = [pm for pm in rod_pms if pm is not origin_pm]
        if not rod_pms:
            raise ValueError(f"rods selector {rods!r} matches only the Origin pin {origin_pm.path!r}, which is the frame origin and not an electrode (pass origin='none' / --origin none to treat it as a point)")
        notes.append(f"the Origin pin {origin_pm.path!r} matched the rods selector and was left out: it is the frame origin, not an electrode")
    mesh_pm = None
    if mesh is not None:
        hits = _select(placemarks, mesh, "polygon", regex, "mesh")
        if len(hits) != 1:
            raise ValueError(f"mesh selector {mesh!r} matches several polygons: {[pm.path for pm in hits]}; pick one")
        mesh_pm = hits[0]
        if any(pm is mesh_pm for pm in ring_pms):
            raise ValueError(f"polygon {mesh_pm.path!r} is both a ring and the mesh polygon; the mesh already includes its perimeter")
    for pm in ring_pms + ([mesh_pm] if mesh_pm is not None else []):
        if len(pm.parts) != 1:
            raise ValueError(f"polygon placemark {pm.path!r} has {len(pm.parts)} parts; split multi-polygons into one placemark each")
        if pm.holes:
            raise ValueError(f"polygon placemark {pm.path!r} has {len(pm.holes)} inner boundaries (holes); rings and meshes use the outer boundary only and would fill the hole; remove the inner ring or draw the area as several polygons without holes")
    for pm in bar_pms:
        if len(pm.parts) != 1:
            raise ValueError(f"line placemark {pm.path!r} has {len(pm.parts)} parts; split multi-part lines into one placemark each")
    for pm in rod_pms:
        if pm.n_points != 1:
            raise ValueError(f"point placemark {pm.path!r} holds {pm.n_points} points; one rod per placemark")

    data = _electrode_data(template, bool(ring_pms or bar_pms or mesh_pm), bool(rod_pms), depth_m, radius_m, gmr_m, rod_length_m, rod_radius_m)
    depth = data["depth_m"]
    analysis = dict(template.get("analysis") or {})
    if junction_tol_m is not None:
        if junction_tol_m < 0.0:
            raise ValueError("junction_tol_m must be >= 0")
        analysis["junction_tolerance_m"] = float(junction_tol_m)
    tol_eff = float(analysis.get("junction_tolerance_m", 0.0))

    selected = ring_pms + bar_pms + rod_pms + ([mesh_pm] if mesh_pm is not None else [])
    if origin_pm is not None:
        proj = local_projection(origin_pm.lonlat[:1, :2], projection).with_origin(origin_pm.lonlat[0])
    else:
        proj = local_projection(np.vstack([pm.lonlat for pm in selected]), projection)

    elements: list[dict[str, Any]] = []
    owner: dict[str, str] = {}

    def add(name: str, kind: str, pm: Placemark, pts: np.ndarray, radius: float, gmr: float, material: dict) -> None:
        if name in owner:
            raise ValueError(f"element name {name!r} is generated twice (from {owner[name]} and {pm.path}); rename one placemark")
        owner[name] = pm.path
        elements.append({"name": name, "kind": kind, "placemark": pm.path, "points": np.asarray(pts, dtype=float), "radius_m": radius, "gmr_m": gmr, "material": material})

    def ring_of(pm: Placemark) -> np.ndarray:
        try:
            return _closed_ring(proj.to_local(pm.parts[0]))
        except ValueError as exc:
            raise ValueError(f"polygon {pm.path!r}: {exc}") from None

    for pm in ring_pms:
        ring = ring_of(pm)
        add(_slug(pm.name), "ring", pm, np.column_stack([ring, np.full(ring.shape[0], -depth)]), data["radius_m"], data["gmr_m"], data["material"])
    for pm in bar_pms:
        xy = dedupe_points(proj.to_local(pm.parts[0]))
        if xy.shape[0] < 2:
            raise ValueError(f"line placemark {pm.path!r} has fewer than two distinct vertices")
        add(_slug(pm.name), "bar", pm, np.column_stack([xy, np.full(xy.shape[0], -depth)]), data["radius_m"], data["gmr_m"], data["material"])
    for pm in rod_pms:
        x, y = proj.to_local(pm.lonlat[:1])[0]
        add(_slug(pm.name), "rod", pm, np.array([[x, y, -depth], [x, y, -depth - data["rod_length_m"]]]), data["rod_radius_m"], data["rod_gmr_m"], data["rod_material"])
    mesh_info = None
    if mesh_pm is not None:
        ring = ring_of(mesh_pm)
        m = mesh_in_polygon(ring, float(spacing_x_m), float(spacing_y_m), edge_tol_m=tol_eff)
        slug = _slug(mesh_pm.name)
        for (p0, p1), (axis, k, j, n_pieces) in zip(m["bars"], m["labels"], strict=True):
            name = f"{slug}_{axis}{k:02d}" + (f"_{j + 1}" if n_pieces > 1 else "")
            add(name, "mesh_bar", mesh_pm, np.array([[p0[0], p0[1], -depth], [p1[0], p1[1], -depth]]), data["radius_m"], data["gmr_m"], data["material"])
        add(f"{slug}_perimeter", "mesh_perimeter", mesh_pm, np.column_stack([m["ring"], np.full(m["ring"].shape[0], -depth)]), data["radius_m"], data["gmr_m"], data["material"])
        mesh_info = {"polygon": mesh_pm.path, **{k: v for k, v in m.items() if k not in ("ring", "bars", "labels")}}

    conductors: list[dict[str, Any]] = []
    sidecars: list[str] = []
    inventory_rows = []
    for el in elements:
        poly = Polyline(el["points"])
        entry: dict[str, Any] = {"name": el["name"], "kind": "ground_electrode", "radius_m": el["radius_m"], "gmr_m": el["gmr_m"]}
        if inline and poly.n_points == 2:
            entry["geometry"] = {"points_m": [[float(v) for v in p] for p in poly.points_m]}
            geometry = "inline"
        else:
            csv = _write_sidecar(out_path.parent / f"{stem}_{el['name']}.csv", poly, decimals=6)
            entry["geometry_file"] = csv.name
            sidecars.append(csv.name)
            geometry = csv.name
        entry["material"] = el["material"]
        conductors.append(entry)
        inventory_rows.append({"name": el["name"], "kind": el["kind"], "placemark": el["placemark"], "length_m": poly.length_m, "n_vertices": poly.n_points, "geometry": geometry})
    names = [c["name"] for c in conductors]

    case = {k: v for k, v in template.items()}
    case["conductors"] = conductors
    energization = dict(case.get("energization") or {})
    injections = [dict(i) for i in energization.get("injections") or []]
    if not injections:
        raise ValueError("the template needs [energization] with at least one [[energization.injections]] entry")
    inj_source = "template"
    if inject is not None:
        target = inject if inject in names else _slug(inject)
        if target not in names:
            raise ValueError(f"inject {inject!r} names no generated element; elements: {names}")
        for i in injections:
            i["conductor"] = target
        inj_source = "option"
    for i in injections:
        if i.get("conductor") not in names:
            raise ValueError(f"the template injection names conductor {i.get('conductor')!r}, which is not a generated element; pass inject=NAME (--inject NAME); elements: {names}")
    energization["injections"] = injections
    case["energization"] = energization

    observation = [dict(o) for o in case.get("observation") or []]
    obs_info: dict[str, Any] = {"source": "template"}
    if margin_m is not None:
        bounds_pm = mesh_pm if mesh_pm is not None else (ring_pms[0] if ring_pms else None)
        if bounds_pm is None:
            raise ValueError("margin_m needs a polygon to take the surface grid bounds from: a mesh polygon or a ring")
        grids = [o for o in observation if o.get("along") == "surface_grid"]
        if not grids:
            raise ValueError("the template has no surface_grid observation to take the spacing and stride from")
        ring = ring_of(bounds_pm)
        lo, hi = ring.min(axis=0), ring.max(axis=0)
        bounds = {"x_min_m": float(lo[0] - margin_m), "x_max_m": float(hi[0] + margin_m), "y_min_m": float(lo[1] - margin_m), "y_max_m": float(hi[1] + margin_m)}
        for o in grids:
            o.update(bounds)
        obs_info = {"source": "polygon bounds plus margin", "polygon": bounds_pm.path, "margin_m": float(margin_m), **bounds}
    case["observation"] = observation

    case["analysis"] = analysis
    if len(elements) > 1 and tol_eff == 0.0:
        msg = (
            f"junction_tolerance_m is 0 and the case has {len(elements)} elements: mesh bars, the perimeter, bars and rods meet at"
            " interior points and are joined only by node detection; set analysis.junction_tolerance_m or --junction-tol-m"
        )
        if analysis.get("mode") == "freq_grounding":
            raise ValueError(msg + " (in freq_grounding unconnected pieces float and the injection sees only its own conductor)")
        notes.append(msg + " (harmless in lf_grounding, where every conductor is equipotential)")
    for o in observation:
        if o.get("along") != "surface_grid":
            continue
        lo = np.array([float(o["x_min_m"]), float(o["y_min_m"])]) - 1e-6
        hi = np.array([float(o["x_max_m"]), float(o["y_max_m"])]) + 1e-6
        outside = [el["name"] for el in elements if np.any(el["points"][:, :2] < lo) or np.any(el["points"][:, :2] > hi)]
        if outside:
            notes.append(
                f"elements outside the surface grid {o.get('name', '')!r} (x {lo[0] + 1e-6:.1f} to {hi[0] - 1e-6:.1f}, y {lo[1] + 1e-6:.1f} to {hi[1] - 1e-6:.1f} m):"
                f" {', '.join(outside)}; touch and step voltages there are not assessed; widen --margin-m or the template bounds"
            )

    meta = dict(case.get("meta", {}))
    meta["name"] = case_name or stem
    sources = [pm.path for pm in dict.fromkeys(selected)]
    meta["description"] = f"generated from {', '.join(sources)}; frame {proj.frame}" + (f"; origin pin {origin_pm.path}" if origin_pm is not None else "")
    case["meta"] = meta

    def inv(kinds: tuple[str, ...]) -> dict[str, Any]:
        rows = [r for r in inventory_rows if r["kind"] in kinds]
        return {"count": len(rows), "length_m": float(sum(r["length_m"] for r in rows))}

    info: dict[str, Any] = {
        "crs": proj.crs,
        "projection": proj.kind,
        "frame": proj.frame,
        "origin": None if origin_pm is None else {"placemark": origin_pm.path, "lon": float(origin_pm.lonlat[0, 0]), "lat": float(origin_pm.lonlat[0, 1])},
        "electrode": {k: data[k] for k in ("depth_m", "radius_m", "gmr_m", "material", "rod_length_m", "rod_radius_m", "rod_gmr_m", "rod_material", "sources")},
        "elements": inventory_rows,
        "inventory": {"rings": inv(("ring",)), "bars": inv(("bar",)), "rods": inv(("rod",)), "mesh": inv(("mesh_bar", "mesh_perimeter")), "n_elements": len(inventory_rows), "total_length_m": float(sum(r["length_m"] for r in inventory_rows))},
        "mesh": mesh_info,
        "injection": {"conductor": injections[0]["conductor"], "at": injections[0].get("at", "start"), "magnitude_a": injections[0].get("magnitude_a"), "count": len(injections), "source": inj_source},
        "observation": obs_info,
        "junction_tolerance_m": tol_eff,
        "conductors": names,
        "sidecars": sidecars,
        "notes": notes,
    }
    return {"case": case, "info": info}
