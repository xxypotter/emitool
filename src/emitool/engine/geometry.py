"""Conductor polylines and right-of-way helpers (design Sections 3.2 and 4.3.3).

The ``Polyline`` container, chainage, resampling, and the CSV sidecar reader (Phase 0). ROW
sectioning (separation-change driven segmentation) is in ``engine.lines.lef`` (``section_row``,
Phase 2).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True, eq=False)
class Polyline:
    """Ordered (x, y, z) vertices in metres. ``z < 0`` buried, ``z > 0`` aboveground."""

    points_m: np.ndarray

    def __post_init__(self) -> None:
        pts = np.array(self.points_m, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError("Polyline points must have shape (N, 3)")
        if pts.shape[0] < 2:
            raise ValueError("Polyline needs at least two vertices")
        if not np.all(np.isfinite(pts)):
            raise ValueError("Polyline vertices must be finite")
        pts.setflags(write=False)
        object.__setattr__(self, "points_m", pts)

    @property
    def n_points(self) -> int:
        return int(self.points_m.shape[0])

    @property
    def segment_lengths_m(self) -> np.ndarray:
        return np.linalg.norm(np.diff(self.points_m, axis=0), axis=1)

    @property
    def length_m(self) -> float:
        return float(self.segment_lengths_m.sum())

    @property
    def chainage_m(self) -> np.ndarray:
        """Cumulative distance along the polyline, starting at 0 at the first vertex."""
        return np.concatenate([[0.0], np.cumsum(self.segment_lengths_m)])

    def point_at(self, chainage_m: float) -> np.ndarray:
        """Linear interpolation of the vertex curve at a chainage (clamped to the ends)."""
        c = self.chainage_m
        s = float(np.clip(chainage_m, c[0], c[-1]))
        return np.array([np.interp(s, c, self.points_m[:, k]) for k in range(3)])

    def resample(self, spacing_m: float) -> Polyline:
        """Return a polyline with vertices every ``spacing_m`` (end points kept)."""
        if spacing_m <= 0:
            raise ValueError("spacing_m must be > 0")
        c = self.chainage_m
        n = max(int(np.ceil(c[-1] / spacing_m)), 1)
        s = np.linspace(0.0, c[-1], n + 1)
        pts = np.column_stack([np.interp(s, c, self.points_m[:, k]) for k in range(3)])
        return Polyline(pts)

    @classmethod
    def from_csv(cls, path: str | Path) -> Polyline:
        """Read an ``x,y,z`` sidecar (metres). A single header row is detected and skipped."""
        rows: list[list[float]] = []
        with open(path, newline="", encoding="utf-8") as fh:
            for raw in csv.reader(fh):
                if not raw or all(not cell.strip() for cell in raw):
                    continue
                try:
                    rows.append([float(cell) for cell in raw[:3]])
                except ValueError:
                    if rows:
                        raise
                    continue  # header row
        if not rows:
            raise ValueError(f"No numeric x,y,z rows found in {path}")
        return cls(np.array(rows, dtype=float))
