"""Junction detection in the grounding segmentation (node detection).

A drawn electrode network connects conductors wherever an end point lands on another conductor
(a rod passing through a ring, a counterpoise lead ending on a rod), often only to within the
drafting precision, while the solver connects conductors only at shared nodes. Without node
detection such parts float in the frequency-domain solve: they couple to the rest of the network
through the soil only, and the GPR comes out too high. ``segment_electrodes(junction_tol_m=...)``
snaps end points to nearby end points, splits conductors where another conductor ends on their
interior (T) and, with ``connect_crossings``, where two conductors cross (X); the case file sets
the tolerance as ``analysis.junction_tolerance_m``.

Acceptance: a network built with junction detection gives the same node count and the same
resistance (1e-10) as the same network entered with the connections drawn explicitly; a gap
smaller than the tolerance is closed, a larger one is not; the tolerance 0 connects coincident
ends only.
"""

from __future__ import annotations

import numpy as np
import pytest

from emitool.engine.geometry import Polyline
from emitool.engine.grounding import mom
from emitool.engine.models import SoilModel

SOIL = SoilModel.uniform(100.0)
R = 0.008


def _el(name, pts):
    return mom.Electrode(name, Polyline(np.array(pts, dtype=float)), R)


def _solve(els, tol=0.0, crossings=False, seg=0.5):
    return mom.solve_grounding(els, SOIL, 100.0, max_segment_m=seg, junction_tol_m=tol, connect_crossings=crossings)


def test_t_junction_rod_through_ring_equals_explicit_connection():
    # a 3.3 m rod from grade through the corner of a 2 m x 2 m ring at 0.5 m depth, rod drawn as one
    # piece (3.3 m so that no 0.5 m segment boundary falls on the ring depth by itself)
    ring = _el("ring", [[0, 0, -0.5], [2, 0, -0.5], [2, 2, -0.5], [0, 2, -0.5], [0, 0, -0.5]])
    rod_one_piece = _el("rod", [[0, 0, 0], [0, 0, -3.3]])
    rod_split = _el("rod", [[0, 0, 0], [0, 0, -0.5], [0, 0, -3.3]])
    floating = _solve([ring, rod_one_piece], tol=0.0)
    explicit = _solve([ring, rod_split], tol=0.0)
    detected = _solve([ring, rod_one_piece], tol=1e-3)
    assert detected.segmentation.n_nodes == explicit.segmentation.n_nodes
    assert detected.resistance_ohm == pytest.approx(explicit.resistance_ohm, rel=1e-10)
    # without the junction the rod and the ring only couple through the soil: higher resistance
    # (the equipotential solve forces one potential, so the difference shows in the leakage pattern)
    assert floating.segmentation.n_nodes == explicit.segmentation.n_nodes + 1
    assert not np.allclose(floating.leakage_a, detected.leakage_a, rtol=1e-3)


def test_t_junction_within_tolerance_is_closed_and_beyond_is_not():
    bar = _el("bar", [[-5, 0, -0.6], [5, 0, -0.6]])
    stem_exact = _el("stem", [[0, 0, -0.6], [0, 6, -0.6]])
    stem_short = _el("stem", [[0, 0.10, -0.6], [0, 6, -0.6]])  # ends 0.10 m short of the bar
    want = _solve([bar, stem_exact], tol=1e-3)
    closed = _solve([bar, stem_short], tol=0.15)
    open_ = _solve([bar, stem_short], tol=0.05)
    assert closed.segmentation.n_nodes == want.segmentation.n_nodes
    # the snapped stem is 0.10 m shorter: resistance within 0.2 % of the exact T
    assert closed.resistance_ohm == pytest.approx(want.resistance_ohm, rel=2e-3)
    assert open_.segmentation.n_nodes == want.segmentation.n_nodes + 1
    # the end point moved onto the bar: a node sits exactly at the bar's y = 0
    nodes = closed.segmentation.nodes
    assert np.any(np.all(np.isclose(nodes, [0.0, 0.0, -0.6], atol=1e-9), axis=1))


def test_end_point_snapping_merges_near_coincident_nodes():
    a = _el("a", [[0, 0, -0.5], [4, 0, -0.5]])
    b = _el("b", [[4.05, 0.02, -0.5], [4, 5, -0.5]])  # drawn 5 cm off the end of a
    merged = _solve([a, b], tol=0.1)
    separate = _solve([a, b], tol=0.0)
    assert merged.segmentation.n_nodes == separate.segmentation.n_nodes - 1


def test_x_crossing_connected_on_request_only():
    # lengths chosen so that no 0.5 m segment boundary falls on the crossing by itself
    a = _el("a", [[-3.3, 0, -0.5], [2.7, 0, -0.5]])
    b = _el("b", [[0, -2.9, -0.5], [0, 3.1, -0.5]])
    a_split = _el("a", [[-3.3, 0, -0.5], [0, 0, -0.5], [2.7, 0, -0.5]])
    b_split = _el("b", [[0, -2.9, -0.5], [0, 0, -0.5], [0, 3.1, -0.5]])
    explicit = _solve([a_split, b_split], tol=0.0)
    crossed = _solve([a, b], tol=1e-3, crossings=True)
    uncrossed = _solve([a, b], tol=1e-3, crossings=False)
    assert crossed.segmentation.n_nodes == explicit.segmentation.n_nodes
    assert crossed.resistance_ohm == pytest.approx(explicit.resistance_ohm, rel=1e-10)
    assert uncrossed.segmentation.n_nodes == explicit.segmentation.n_nodes - 1  # the shared crossing node


def test_junction_detection_keeps_layer_splits_and_is_idempotent():
    soil = SoilModel((300.0, 50.0), (1.0,))
    ring = _el("ring", [[0, 0, -0.5], [2, 0, -0.5], [2, 2, -0.5], [0, 2, -0.5], [0, 0, -0.5]])
    rod = _el("rod", [[2, 2, 0], [2, 2, -3.0]])
    seg = mom.segment_electrodes([ring, rod], 0.5, split_depths=[1.0], junction_tol_m=1e-3)
    z = np.concatenate([seg.a[:, 2], seg.b[:, 2]])
    assert np.any(np.isclose(z, -1.0)) and np.any(np.isclose(z, -0.5))
    sol = mom.solve_grounding([ring, rod], soil, 100.0, max_segment_m=0.5, junction_tol_m=1e-3)
    again = mom.solve_grounding([ring, rod], soil, 100.0, max_segment_m=0.5, junction_tol_m=1e-3)
    assert sol.resistance_ohm == again.resistance_ohm
    assert sol.segmentation.n_nodes == again.segmentation.n_nodes
