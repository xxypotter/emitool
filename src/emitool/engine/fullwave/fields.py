"""Surface grids of a full-wave solution through the same retarded kernel (Phase 9c).

The grid has the layout of ``engine.grounding.fields.SurfaceGrid`` (potential magnitude, touch as
|V_inj - phi|, step as the larger of the +x and +y stride differences) so the result store and
the report can treat it like a grounding grid; ``method`` is ``"fullwave_mit"``. Potentials are
Lorenz-gauge scalar potentials; the uniform gauge term cancels in touch and step voltages.
"""

from __future__ import annotations

import numpy as np

from emitool.engine.grounding.fields import SurfaceGrid, _points


def surface_grid(solution, x, y, stride_m: float = 1.0) -> SurfaceGrid:
    """Potential, touch and step on an x-y grid at grade for one ``FullwaveSolution``."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    shape = (y.size, x.size)
    phi = solution.surface_potential(_points(x, y)).reshape(shape)
    phi_x = solution.surface_potential(_points(x, y, dx=stride_m)).reshape(shape)
    phi_y = solution.surface_potential(_points(x, y, dy=stride_m)).reshape(shape)
    ref = solution.node_potentials[solution.injection_node]
    touch = np.abs(ref - phi)
    step = np.maximum(np.abs(phi - phi_x), np.abs(phi - phi_y))
    return SurfaceGrid(x, y, np.abs(phi), touch, step, float(stride_m), float(abs(ref)), "fullwave_mit")
