"""Earth-surface potential, touch and step extraction from a grounding solution (design 4.4).

Every evaluation goes through ``solution.surface_potential``, which for layered soils and points
at grade takes the tabulated fast path of ``surface.py`` unless ``method="direct"`` (or the
environment variable ``EMITOOL_SURFACE_METHOD=direct``) asks for the full digital-filter kernel;
``SurfaceGrid.method`` records which path produced the grid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from emitool.engine.grounding import surface


@dataclass(frozen=True, eq=False)
class SurfaceGrid:
    x: np.ndarray
    y: np.ndarray
    potential_v: np.ndarray  # (ny, nx), magnitude for frequency-domain solutions
    touch_v: np.ndarray  # (ny, nx)
    step_v: np.ndarray  # (ny, nx), max of the +x and +y strides
    stride_m: float
    reference_v: float
    method: str = "image"  # "image", "layered_direct" or "layered_tabulated" (surface.resolve_method)

    @property
    def touch_max_v(self) -> float:
        return float(np.max(self.touch_v))

    @property
    def touch_argmax_m(self) -> tuple[float, float]:
        j, i = np.unravel_index(int(np.argmax(self.touch_v)), self.touch_v.shape)
        return float(self.x[i]), float(self.y[j])

    @property
    def step_max_v(self) -> float:
        return float(np.max(self.step_v))

    @property
    def step_argmax_m(self) -> tuple[float, float]:
        j, i = np.unravel_index(int(np.argmax(self.step_v)), self.step_v.shape)
        return float(self.x[i]), float(self.y[j])

    @property
    def potential_max_v(self) -> float:
        return float(np.max(self.potential_v))


def _points(x: np.ndarray, y: np.ndarray, dx: float = 0.0, dy: float = 0.0) -> np.ndarray:
    xx, yy = np.meshgrid(x + dx, y + dy)
    return np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)])


def surface_grid(solution, x, y, stride_m: float = 1.0, method: str | None = None) -> SurfaceGrid:
    """Potential, touch (reference minus surface) and step (max over +x/+y strides) on an x-y grid.
    ``method``: ``"auto"`` (default: tabulated fast path for layered soils), ``"direct"`` or
    ``"tabulated"``; ``None`` reads ``EMITOOL_SURFACE_METHOD``."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    shape = (y.size, x.size)
    pts = _points(x, y)
    how = surface.resolve_method(solution, pts, method)
    phi = solution.surface_potential(pts, method=method).reshape(shape)
    phi_x = solution.surface_potential(_points(x, y, dx=stride_m), method=method).reshape(shape)
    phi_y = solution.surface_potential(_points(x, y, dy=stride_m), method=method).reshape(shape)
    ref = solution.gpr_v if np.isrealobj(phi) else solution.node_potentials[solution.injection_node]
    touch = np.abs(ref - phi)
    step = np.maximum(np.abs(phi - phi_x), np.abs(phi - phi_y))
    return SurfaceGrid(x, y, np.abs(phi), touch, step, float(stride_m), float(abs(ref)), how)


def profile(solution, p0, p1, n: int = 101, method: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(distance from p0, surface potential) along the straight line p0 -> p1 at grade;
    ``method`` as in ``surface_grid``."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    t = np.linspace(0.0, 1.0, n)
    pts = p0[None, :] + t[:, None] * (p1 - p0)[None, :]
    pts[:, 2] = 0.0
    return t * np.linalg.norm(p1 - p0), solution.surface_potential(pts, method=method)
