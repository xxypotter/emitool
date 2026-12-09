"""Global nodal assembly and solve for a sectioned pipeline (design 4.3.4).

Segments are chained along the pipe; every segment boundary is a node. Discrete grounds are shunt
admittances to remote earth, insulating joints split a node into two, terminations are grounds or
open ends. The distributed EMF of each segment enters as Norton injections (see ``tl``). Long
segments are subdivided so that Re(gamma) * l stays below ``max_gamma_length`` (numerical
conditioning of cosh/sinh and of the in-segment profile reconstruction).

``solve_coupled_lines`` (Phase 8 part 2) adds a second bare line (a mitigation ribbon) running
parallel to the pipe over a chainage range: the pipe nodes are extended with ribbon nodes at the
same chainages, the pieces inside the range are stamped with the exact two-conductor pi equivalent
of ``tl.coupled_pi_stamp`` (modal decomposition of the 2x2 Z and Y matrices, so the mutual
impedance between pipe and ribbon is carried exactly), bonds are conductances between a pipe node
and the ribbon node at the same chainage (a zero bond resistance merges the two nodes), and the
ribbon ends are open.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from emitool.engine.lines import tl

Termination = tuple[str, float | None]  # ("open", None) | ("ground", R_ohm)
_TOL = 1e-9


@dataclass
class Node:
    chainage_m: float
    shunt_admittance: complex = 0j
    side: str = ""  # "", "left" or "right" of an insulating joint
    segments_starting: list[int] = field(default_factory=list)
    segments_ending: list[int] = field(default_factory=list)


@dataclass
class NetworkSolution:
    nodes: list[Node]
    node_potentials: np.ndarray
    segments: list[tl.Segment]
    segment_start_node: np.ndarray
    segment_end_node: np.ndarray
    segment_start_currents: np.ndarray
    segment_end_currents: np.ndarray

    @property
    def node_chainage_m(self) -> np.ndarray:
        return np.array([n.chainage_m for n in self.nodes])

    @property
    def length_m(self) -> float:
        return float(self.segments[-1].end_m)

    def node_index_at(self, chainage_m: float, side: str | None = None, tol: float = _TOL) -> int:
        for k, n in enumerate(self.nodes):
            if abs(n.chainage_m - chainage_m) <= tol and (side is None or n.side == side or n.side == ""):
                return k
        raise KeyError(f"no node at chainage {chainage_m} (side={side})")

    def _segment_at(self, xk: float) -> int:
        starts = np.array([s.start_m for s in self.segments])
        ends = np.array([s.end_m for s in self.segments])
        s = int(np.searchsorted(ends, xk, side="left"))
        s = min(max(s, 0), len(self.segments) - 1)
        if xk < starts[s]:
            s = max(s - 1, 0)
        return s

    def _piece_profile(self, s: int, x_local: float) -> tuple[complex, complex]:
        seg = self.segments[s]
        v1 = self.node_potentials[self.segment_start_node[s]]
        vv, ii = tl.profile(seg, v1, self.segment_start_currents[s], x_local)
        return complex(vv[0]), complex(ii[0])

    def profile(self, x) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(chainage, V, I) at the requested chainages (clamped into [0, L])."""
        x = np.clip(np.atleast_1d(np.asarray(x, dtype=float)), 0.0, self.length_m)
        v = np.empty(x.size, dtype=complex)
        i = np.empty(x.size, dtype=complex)
        for k, xk in enumerate(x):
            s = self._segment_at(xk)
            v[k], i[k] = self._piece_profile(s, xk - self.segments[s].start_m)
        return x, v, i

    def peak(self) -> tuple[float, float]:
        """(|V|max over the nodes, chainage) - use profile() for a fine scan."""
        k = int(np.argmax(np.abs(self.node_potentials)))
        return float(abs(self.node_potentials[k])), self.nodes[k].chainage_m


def _subdivide(segments: list[tl.Segment], breakpoints: list[float], max_gamma_length: float) -> list[tl.Segment]:
    """Re-chain segments from 0, cut them at the breakpoints, then limit Re(gamma) l."""
    chained: list[tl.Segment] = []
    pos = 0.0
    for s in segments:
        chained.append(tl.Segment(s.length_m, s.z_ohm_per_m, s.y_s_per_m, s.e_v_per_m, pos, s.label))
        pos += s.length_m
    out: list[tl.Segment] = []
    bps = sorted(set(float(b) for b in breakpoints))
    for s in chained:
        cuts = [b for b in bps if s.start_m + _TOL < b < s.end_m - _TOL]
        edges = [s.start_m, *cuts, s.end_m]
        for a, b in zip(edges, edges[1:], strict=False):
            piece = tl.Segment(b - a, s.z_ohm_per_m, s.y_s_per_m, s.e_v_per_m, a, s.label)
            n = max(1, int(np.ceil(piece.gamma.real * piece.length_m / max_gamma_length)))
            out.extend(piece.split(n) if n > 1 else [piece])
    return out


def _build_nodes(subs: list, joints: list[float]) -> tuple[list[Node], np.ndarray, np.ndarray]:
    """One node per piece boundary, two at every insulating joint."""
    nodes: list[Node] = [Node(0.0)]
    seg_start = np.empty(len(subs), dtype=int)
    seg_end = np.empty(len(subs), dtype=int)
    for k, s in enumerate(subs):
        seg_start[k] = len(nodes) - 1
        nodes[-1].segments_starting.append(k)
        is_joint = any(abs(s.end_m - j) <= _TOL for j in joints)
        if is_joint:
            nodes.append(Node(s.end_m, side="left"))
            seg_end[k] = len(nodes) - 1
            nodes[-1].segments_ending.append(k)
            nodes.append(Node(s.end_m, side="right"))
        else:
            nodes.append(Node(s.end_m))
            seg_end[k] = len(nodes) - 1
            nodes[-1].segments_ending.append(k)
    nodes[-1].segments_starting = []  # last node starts nothing
    return nodes, seg_start, seg_end


def _apply_shunts(nodes: list[Node], start: Termination, end: Termination, grounds, joints: list[float]) -> None:
    def _term(node: Node, term: Termination) -> None:
        kind, r = term
        if kind == "ground":
            if r is None or r <= 0.0:
                raise ValueError("ground termination needs a positive resistance")
            node.shunt_admittance += 1.0 / r
        elif kind not in ("open", "insulating_joint"):
            raise ValueError(f"unknown termination {kind!r}")

    _term(nodes[0], start)
    _term(nodes[-1], end)
    for chainage, r in grounds:
        if r <= 0.0:
            raise ValueError("ground resistance must be > 0")
        if any(abs(chainage - j) <= _TOL for j in joints):
            raise ValueError("a ground cannot sit exactly on an insulating joint; attach it to one side")
        target = next(n for n in nodes if abs(n.chainage_m - chainage) <= _TOL)
        target.shunt_admittance += 1.0 / r


def _solve(rows, cols, vals, j_vec: np.ndarray) -> np.ndarray:
    n = j_vec.size
    y_glob = sp.csc_matrix((np.asarray(vals, dtype=complex), (rows, cols)), shape=(n, n))
    if n <= 1500:
        return np.linalg.solve(y_glob.toarray(), j_vec)
    return spla.spsolve(y_glob, j_vec)


def _stamp(rows, cols, vals, j_vec, idx: list[int], y: np.ndarray, j: np.ndarray) -> None:
    for a, ia in enumerate(idx):
        j_vec[ia] += j[a]
        for b, ib in enumerate(idx):
            rows.append(ia)
            cols.append(ib)
            vals.append(y[a, b])


def _check_joints(joints: list[float], total: float) -> None:
    for j in joints:
        if j <= _TOL or j >= total - _TOL:
            raise ValueError("insulating joints at the ends are 'open' terminations")


def solve_pipeline(
    segments: list[tl.Segment],
    start: Termination = ("open", None),
    end: Termination = ("open", None),
    grounds: list[tuple[float, float]] = (),
    joints: list[float] = (),
    max_gamma_length: float = 4.0,
) -> NetworkSolution:
    """Solve the pipeline nodal network. ``grounds``: (chainage, R_ohm); ``joints``: chainages."""
    if not segments:
        raise ValueError("no segments")
    grounds = list(grounds)
    joints = sorted(set(float(j) for j in joints))
    subs = _subdivide(segments, [g for g, _ in grounds] + joints, max_gamma_length)
    _check_joints(joints, subs[-1].end_m)
    nodes, seg_start, seg_end = _build_nodes(subs, joints)
    _apply_shunts(nodes, start, end, grounds, joints)

    n = len(nodes)
    rows, cols, vals = [], [], []
    j_vec = np.zeros(n, dtype=complex)
    for k, s in enumerate(subs):
        y, j = tl.pi_stamp(s)
        _stamp(rows, cols, vals, j_vec, [seg_start[k], seg_end[k]], y, j)
    for k, node in enumerate(nodes):
        if node.shunt_admittance != 0:
            rows.append(k)
            cols.append(k)
            vals.append(node.shunt_admittance)
    v = _solve(rows, cols, vals, j_vec)

    i_start = np.empty(len(subs), dtype=complex)
    i_end = np.empty(len(subs), dtype=complex)
    for k, s in enumerate(subs):
        i_start[k], i_end[k] = tl.terminal_currents(s, v[seg_start[k]], v[seg_end[k]])
    return NetworkSolution(nodes, v, subs, seg_start, seg_end, i_start, i_end)


# --------------------------------------------------------------------------------------
# Two coupled lines: pipe plus a bare ribbon over a chainage range
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CoupledLine:
    """A bare line parallel to the pipe over [start_m, end_m].

    ``z_ohm_per_m``: its series self impedance; ``z_mutual_ohm_per_m``: mutual impedance to the
    pipe; ``y_s_per_m``: its shunt admittance to remote earth; ``e_v_per_m``: piecewise-constant
    driving field as (start_m, end_m, E) covering the range; ``bonds``: (chainage, R_ohm) branches
    between the pipe and the line (R = 0 merges the two nodes). Both ends of the line are open.
    """

    start_m: float
    end_m: float
    z_ohm_per_m: complex
    z_mutual_ohm_per_m: complex
    y_s_per_m: complex
    e_v_per_m: tuple[tuple[float, float, complex], ...]
    bonds: tuple[tuple[float, float], ...] = ()
    label: str = ""

    def __post_init__(self) -> None:
        if self.end_m <= self.start_m:
            raise ValueError(f"coupled line {self.label!r}: end_m must exceed start_m")
        for x, r in self.bonds:
            if x < self.start_m - _TOL or x > self.end_m + _TOL:
                raise ValueError(f"coupled line {self.label!r}: bond at {x:g} m lies outside [{self.start_m:g}, {self.end_m:g}] m")
            if r < 0.0:
                raise ValueError(f"coupled line {self.label!r}: bond resistance must be >= 0")

    def e_at(self, x: float) -> complex:
        for a, b, e in self.e_v_per_m:
            if a - _TOL <= x <= b + _TOL:
                return complex(e)
        raise ValueError(f"coupled line {self.label!r}: no driving field given at chainage {x:g} m")

    def covers(self, a: float, b: float) -> bool:
        return a >= self.start_m - _TOL and b <= self.end_m + _TOL


@dataclass
class CoupledLineSolution:
    """Solution on one coupled line: its own node and segment arrays (indices local to the line)."""

    line: CoupledLine
    node_chainage_m: np.ndarray
    node_potentials: np.ndarray
    node_global: np.ndarray  # global node index (equals the pipe node for a merged bond)
    segments: list[tl.CoupledSegment]  # the pieces inside the range (pipe is conductor 0, line 1)
    pipe_segment_index: np.ndarray  # index of the same piece in the pipe arrays
    segment_start_node: np.ndarray
    segment_end_node: np.ndarray
    segment_start_currents: np.ndarray
    segment_end_currents: np.ndarray
    segments_starting: list[list[int]]
    segments_ending: list[list[int]]
    bond_chainage_m: np.ndarray
    bond_currents_a: np.ndarray  # pipe to line, A

    @property
    def current_to_earth_a(self) -> complex:
        """Total leakage of the line to remote earth, int Y V dx = sum of (I_start - I_end)."""
        return complex(np.sum(self.segment_start_currents - self.segment_end_currents))


@dataclass
class CoupledSolution(NetworkSolution):
    lines: list[CoupledLineSolution] = field(default_factory=list)
    coupled_piece: dict[int, tuple[int, int]] = field(default_factory=dict)  # pipe piece -> (line k, local piece)

    def _piece_profile(self, s: int, x_local: float) -> tuple[complex, complex]:
        if s not in self.coupled_piece:
            return NetworkSolution._piece_profile(self, s, x_local)
        k, m = self.coupled_piece[s]
        ln = self.lines[k]
        cs = ln.segments[m]
        v1 = np.array([self.node_potentials[self.segment_start_node[s]], ln.node_potentials[ln.segment_start_node[m]]])
        i1 = np.array([self.segment_start_currents[s], ln.segment_start_currents[m]])
        vv, ii = tl.coupled_profile(cs, v1, i1, x_local)
        return complex(vv[0, 0]), complex(ii[0, 0])

    def line_profile(self, k: int, x) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(chainage, V, I) along coupled line ``k`` (clamped into its range)."""
        ln = self.lines[k]
        x = np.clip(np.atleast_1d(np.asarray(x, dtype=float)), ln.line.start_m, ln.line.end_m)
        v = np.empty(x.size, dtype=complex)
        i = np.empty(x.size, dtype=complex)
        ends = np.array([c.end_m for c in ln.segments])
        for q, xq in enumerate(x):
            m = int(np.searchsorted(ends, xq, side="left"))
            m = min(max(m, 0), len(ln.segments) - 1)
            if xq < ln.segments[m].start_m:
                m = max(m - 1, 0)
            cs = ln.segments[m]
            s = int(ln.pipe_segment_index[m])
            v1 = np.array([self.node_potentials[self.segment_start_node[s]], ln.node_potentials[ln.segment_start_node[m]]])
            i1 = np.array([self.segment_start_currents[s], ln.segment_start_currents[m]])
            vv, ii = tl.coupled_profile(cs, v1, i1, xq - cs.start_m)
            v[q], i[q] = vv[0, 1], ii[0, 1]
        return x, v, i


def _coupled_piece(seg: tl.Segment, line: CoupledLine) -> tl.CoupledSegment:
    z = np.array([[seg.z_ohm_per_m, line.z_mutual_ohm_per_m], [line.z_mutual_ohm_per_m, line.z_ohm_per_m]], dtype=complex)
    y = np.diag([seg.y_s_per_m, line.y_s_per_m]).astype(complex)
    e = np.array([seg.e_v_per_m, line.e_at(0.5 * (seg.start_m + seg.end_m))], dtype=complex)
    return tl.CoupledSegment(seg.length_m, z, y, e, seg.start_m, seg.label)


def solve_coupled_lines(
    segments: list[tl.Segment],
    coupled: list[CoupledLine],
    start: Termination = ("open", None),
    end: Termination = ("open", None),
    grounds: list[tuple[float, float]] = (),
    joints: list[float] = (),
    max_gamma_length: float = 4.0,
) -> CoupledSolution:
    """Solve the pipe network with one or more non-overlapping coupled lines (see the module notes)."""
    if not segments:
        raise ValueError("no segments")
    grounds = list(grounds)
    joints = sorted(set(float(j) for j in joints))
    lines = sorted(coupled, key=lambda ln: ln.start_m)
    for a, b in zip(lines, lines[1:], strict=False):
        if b.start_m < a.end_m - _TOL:
            raise ValueError(f"coupled lines {a.label!r} and {b.label!r} overlap; coupled ribbons must not overlap")
    bps = [g for g, _ in grounds] + joints
    for ln in lines:
        bps += [ln.start_m, ln.end_m, *(x for x, _ in ln.bonds)]
    subs = _subdivide(segments, bps, max_gamma_length)
    total = subs[-1].end_m
    _check_joints(joints, total)
    for ln in lines:
        if ln.start_m < -_TOL or ln.end_m > total + _TOL:
            raise ValueError(f"coupled line {ln.label!r} [{ln.start_m:g}, {ln.end_m:g}] m lies outside the pipe (0, {total:g} m)")
        for x, _ in ln.bonds:
            if any(abs(x - j) <= _TOL for j in joints):
                raise ValueError(f"coupled line {ln.label!r}: a bond cannot sit on an insulating joint at {x:g} m")
    # pieces inside a coupled range are further split by the largest modal attenuation
    pieces: list[tl.Segment] = []
    for s in subs:
        ln = next((ln for ln in lines if ln.covers(s.start_m, s.end_m)), None)
        if ln is None:
            pieces.append(s)
            continue
        n = max(1, int(np.ceil(_coupled_piece(s, ln).gamma_max_real * s.length_m / max_gamma_length)))
        pieces.extend(s.split(n) if n > 1 else [s])
    subs = pieces
    nodes, seg_start, seg_end = _build_nodes(subs, joints)
    _apply_shunts(nodes, start, end, grounds, joints)
    n_pipe = len(nodes)

    rows, cols, vals = [], [], []
    # line nodes and pieces
    line_data = []
    coupled_piece: dict[int, tuple[int, int]] = {}
    next_node = n_pipe
    for k, ln in enumerate(lines):
        merged = {x for x, r in ln.bonds if r == 0.0}
        chain: list[float] = []
        glob: list[int] = []
        for node in nodes:
            if node.side == "right":
                continue  # one line node per chainage; the pipe joint has two
            if ln.start_m - _TOL <= node.chainage_m <= ln.end_m + _TOL:
                chain.append(node.chainage_m)
                if any(abs(node.chainage_m - x) <= _TOL for x in merged):
                    glob.append(int(next((q for q, nd in enumerate(nodes) if abs(nd.chainage_m - node.chainage_m) <= _TOL))))
                else:
                    glob.append(next_node)
                    next_node += 1
        chain_arr = np.array(chain)
        csegs: list[tl.CoupledSegment] = []
        pipe_idx: list[int] = []
        c_start: list[int] = []
        c_end: list[int] = []
        starting: list[list[int]] = [[] for _ in chain]
        ending: list[list[int]] = [[] for _ in chain]
        for s_idx, s in enumerate(subs):
            if not ln.covers(s.start_m, s.end_m):
                continue
            cs = _coupled_piece(s, ln)
            a = int(np.argmin(np.abs(chain_arr - s.start_m)))
            b = int(np.argmin(np.abs(chain_arr - s.end_m)))
            m = len(csegs)
            csegs.append(cs)
            pipe_idx.append(s_idx)
            c_start.append(a)
            c_end.append(b)
            starting[a].append(m)
            ending[b].append(m)
            coupled_piece[s_idx] = (k, m)
        line_data.append((ln, chain_arr, np.array(glob, dtype=int), csegs, np.array(pipe_idx, dtype=int), np.array(c_start, dtype=int), np.array(c_end, dtype=int), starting, ending))
    n = next_node
    j_vec = np.zeros(n, dtype=complex)
    for s_idx, s in enumerate(subs):
        if s_idx in coupled_piece:
            continue
        y, j = tl.pi_stamp(s)
        _stamp(rows, cols, vals, j_vec, [seg_start[s_idx], seg_end[s_idx]], y, j)
    for ln, chain_arr, glob, csegs, pipe_idx, c_start, c_end, _, _ in line_data:
        for m, cs in enumerate(csegs):
            y, j = tl.coupled_pi_stamp(cs)
            s_idx = int(pipe_idx[m])
            idx = [int(seg_start[s_idx]), int(glob[c_start[m]]), int(seg_end[s_idx]), int(glob[c_end[m]])]
            _stamp(rows, cols, vals, j_vec, idx, y, j)
        for x, r in ln.bonds:
            if r == 0.0:
                continue
            p = next(q for q, nd in enumerate(nodes) if abs(nd.chainage_m - x) <= _TOL)
            q = int(glob[int(np.argmin(np.abs(chain_arr - x)))])
            g = 1.0 / r
            for ia, ib, val in ((p, p, g), (q, q, g), (p, q, -g), (q, p, -g)):
                rows.append(ia)
                cols.append(ib)
                vals.append(val)
    for k, node in enumerate(nodes):
        if node.shunt_admittance != 0:
            rows.append(k)
            cols.append(k)
            vals.append(node.shunt_admittance)
    v = _solve(rows, cols, vals, j_vec)

    i_start = np.empty(len(subs), dtype=complex)
    i_end = np.empty(len(subs), dtype=complex)
    for s_idx, s in enumerate(subs):
        if s_idx not in coupled_piece:
            i_start[s_idx], i_end[s_idx] = tl.terminal_currents(s, v[seg_start[s_idx]], v[seg_end[s_idx]])
    line_solutions: list[CoupledLineSolution] = []
    for ln, chain_arr, glob, csegs, pipe_idx, c_start, c_end, starting, ending in line_data:
        v_line = v[glob]
        r_start = np.empty(len(csegs), dtype=complex)
        r_end = np.empty(len(csegs), dtype=complex)
        for m, cs in enumerate(csegs):
            s_idx = int(pipe_idx[m])
            v1 = np.array([v[seg_start[s_idx]], v_line[c_start[m]]])
            v2 = np.array([v[seg_end[s_idx]], v_line[c_end[m]]])
            i1, i2 = tl.coupled_terminal_currents(cs, v1, v2)
            i_start[s_idx], i_end[s_idx] = i1[0], i2[0]
            r_start[m], r_end[m] = i1[1], i2[1]
        bond_x = np.array([x for x, _ in ln.bonds])
        bond_i = np.empty(bond_x.size, dtype=complex)
        for q, (x, r) in enumerate(ln.bonds):
            kr = int(np.argmin(np.abs(chain_arr - x)))
            if r > 0.0:
                p = next(qq for qq, nd in enumerate(nodes) if abs(nd.chainage_m - x) <= _TOL)
                bond_i[q] = (v[p] - v_line[kr]) / r
            else:  # merged node: the bond current is what the line's KCL requires
                bond_i[q] = sum(r_start[m] for m in starting[kr]) - sum(r_end[m] for m in ending[kr])
        line_solutions.append(CoupledLineSolution(ln, chain_arr, v_line, glob, csegs, pipe_idx, c_start, c_end, r_start, r_end, starting, ending, bond_x, bond_i))
    return CoupledSolution(nodes, v[:n_pipe], subs, seg_start, seg_end, i_start, i_end, line_solutions, coupled_piece)
