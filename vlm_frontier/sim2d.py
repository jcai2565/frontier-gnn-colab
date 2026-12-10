"""Small 2-D indoor simulator for testing the pipeline without Habitat or an API key.

Provides a procedural floor plan (3x2 rooms joined by doors, random furniture),
a vectorised LiDAR, graph-path helpers for driving a point robot over a
``NavigationGraphBuilder`` graph, a hidden goal object, and
:class:`Sim2DOracleScorer`, a stand-in for a VLM that scores camera views
from ground truth plus noise.

Grid convention matches the library: int8, -1 unknown / 0 free / 100 occupied,
row 0 at the bottom (world y = row * RES).
"""

from __future__ import annotations

import math
import threading
import time
from typing import Sequence

import numpy as np

from .scorers import CameraObservation, GoalSpec, ViewScore

RES = 0.05  # metres per cell
UNKNOWN, FREE, OCC = -1, 0, 100
START_XY = (2.0, 2.0)


# ──────────────────────────────────────────────────────────────────────────────
#  World
# ──────────────────────────────────────────────────────────────────────────────

def _room_edges(H: int, W: int) -> tuple[list[int], list[int]]:
    return [int(W * k / 3) for k in (1, 2)], [int(H / 2)]


def make_floor_plan(seed: int, width_m: float = 24.0, height_m: float = 16.0) -> np.ndarray:
    """3x2 grid of rooms connected by doors, with random furniture."""
    rng = np.random.default_rng(seed)
    H, W = int(height_m / RES), int(width_m / RES)
    g = np.zeros((H, W), np.int8)
    t = 3  # wall thickness in cells

    g[:t, :] = g[-t:, :] = g[:, :t] = g[:, -t:] = OCC
    xs, ys = _room_edges(H, W)
    for x in xs:
        g[:, x - t // 2: x + t // 2 + 1] = OCC
    for y in ys:
        g[y - t // 2: y + t // 2 + 1, :] = OCC

    door = int(1.2 / RES)
    col_edges = [0, *xs, W]
    row_edges = [0, *ys, H]
    for x in xs:  # one door per vertical wall per room row
        for r0, r1 in zip(row_edges[:-1], row_edges[1:]):
            c = rng.integers(r0 + 20, r1 - 20 - door)
            g[c: c + door, x - t: x + t + 1] = FREE
    for y in ys:  # one door per horizontal wall per room column
        for c0, c1 in zip(col_edges[:-1], col_edges[1:]):
            c = rng.integers(c0 + 20, c1 - 20 - door)
            g[y - t: y + t + 1, c: c + door] = FREE

    margin = int(1.2 / RES)  # furniture kept away from walls/doors
    for r0, r1 in zip(row_edges[:-1], row_edges[1:]):
        for c0, c1 in zip(col_edges[:-1], col_edges[1:]):
            for _ in range(rng.integers(1, 4)):
                h, w = rng.integers(10, 30), rng.integers(10, 40)
                r = rng.integers(r0 + margin, max(r0 + margin + 1, r1 - margin - h))
                c = rng.integers(c0 + margin, max(c0 + margin + 1, c1 - margin - w))
                g[r: r + h, c: c + w] = OCC
    s0, s1 = int(0.8 / RES), int(3.2 / RES)  # keep the spawn area clear
    g[s0:s1, s0:s1] = FREE
    return g


def room_map(shape: tuple[int, int]) -> np.ndarray:
    """(H, W) room index (row * 3 + col) for every cell."""
    H, W = shape
    xs, ys = _room_edges(H, W)
    col = np.searchsorted(xs, np.arange(W), side="right")
    row = np.searchsorted(ys, np.arange(H), side="right")
    return row[:, None] * 3 + col[None, :]


def place_goal(gt: np.ndarray, seed: int, start_xy=START_XY, size_m: float = 0.4,
               clearance_m: float = 1.2) -> np.ndarray:
    """Stamp a small goal object into ``gt`` (in place) in a room other than the
    start room; return its centre (x, y)."""
    from scipy.ndimage import distance_transform_edt

    rng = np.random.default_rng(seed + 10_000)
    rooms = room_map(gt.shape)
    start_room = rooms[int(start_xy[1] / RES), int(start_xy[0] / RES)]
    clear = distance_transform_edt(gt != OCC) * RES >= clearance_m
    rows, cols = np.nonzero(clear & (rooms != start_room))
    k = rng.integers(len(rows))
    r, c = rows[k], cols[k]
    h = int(size_m / RES) // 2
    gt[r - h: r + h + 1, c - h: c + h + 1] = OCC
    return np.array([c * RES, r * RES])


def geodesic_field(gt: np.ndarray, sources: np.ndarray) -> np.ndarray:
    """(H, W) free-space path length (m) from the nearest ``True`` cell of
    ``sources`` on the 8-connected grid of non-occupied cells; inf if unreachable."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    H, W = gt.shape
    free = gt != OCC
    idx = np.arange(H * W).reshape(H, W)
    src = idx[sources & free]
    if len(src) == 0:
        return np.full((H, W), np.inf)

    def shift(n: int, d: int) -> tuple[slice, slice]:
        """Slices pairing index i (first) with i + d (second) inside [0, n)."""
        return slice(max(0, -d), n - max(0, d)), slice(max(0, d), n + min(0, d))

    rows, cols, wts = [], [], []
    for dr, dc, w in ((0, 1, RES), (1, 0, RES), (1, 1, RES * math.sqrt(2)), (1, -1, RES * math.sqrt(2))):
        (r0, r1), (c0, c1) = shift(H, dr), shift(W, dc)
        ok = free[r0, c0] & free[r1, c1]
        rows.append(idx[r0, c0][ok])
        cols.append(idx[r1, c1][ok])
        wts.append(np.full(int(ok.sum()), w))
    r, c, w = np.concatenate(rows), np.concatenate(cols), np.concatenate(wts)
    graph = coo_matrix((w, (r, c)), shape=(H * W, H * W)).tocsr()
    return dijkstra(graph, directed=False, indices=src, min_only=True).reshape(H, W)


def geodesic_distance(gt: np.ndarray, start_xy, goal_xy, radius: float = 1.0) -> float:
    """Shortest free-space path length (m) from ``start_xy`` to within ``radius``
    of ``goal_xy`` on the 8-connected ground-truth grid (for SPL)."""
    H, W = gt.shape
    yy, xx = np.mgrid[0:H, 0:W]
    near_goal = np.hypot(xx * RES - goal_xy[0], yy * RES - goal_xy[1]) <= radius
    return float(geodesic_field(gt, near_goal)[int(start_xy[1] / RES), int(start_xy[0] / RES)])


# ──────────────────────────────────────────────────────────────────────────────
#  Sensing
# ──────────────────────────────────────────────────────────────────────────────

def _cast(gt: np.ndarray, x: float, y: float, angles: np.ndarray, max_range: float):
    """Rays from (x, y): returns clipped rows, cols and the (rays, samples) seen mask."""
    H, W = gt.shape
    ts = np.arange(0.0, max_range, RES * 0.5)
    px = x + np.cos(angles)[:, None] * ts[None, :]
    py = y + np.sin(angles)[:, None] * ts[None, :]
    cols, rows = (px / RES).astype(np.int64), (py / RES).astype(np.int64)
    inb = (cols >= 0) & (cols < W) & (rows >= 0) & (rows < H)
    cols_c, rows_c = np.clip(cols, 0, W - 1), np.clip(rows, 0, H - 1)
    hit = (gt[rows_c, cols_c] == OCC) | ~inb
    first = np.where(hit.any(1), hit.argmax(1), len(ts) - 1)
    seen = (np.arange(len(ts))[None, :] <= first[:, None]) & inb
    return rows_c, cols_c, seen


def lidar_scan(gt: np.ndarray, belief: np.ndarray, x: float, y: float,
               n_rays: int = 1440, max_range: float = 5.0) -> None:
    """360-degree scan: reveal free cells up to (and including) the first hit."""
    ang = np.linspace(-math.pi, math.pi, n_rays, endpoint=False)
    rows, cols, seen = _cast(gt, x, y, ang, max_range)
    belief[rows[seen], cols[seen]] = gt[rows[seen], cols[seen]]


def visible_cells(gt: np.ndarray, x: float, y: float, yaw: float, hfov: float,
                  max_range: float = 6.0, n_rays: int = 120) -> tuple[np.ndarray, np.ndarray]:
    """Cells a camera at (x, y, yaw) sees within its horizontal FOV."""
    ang = yaw + np.linspace(-hfov / 2, hfov / 2, n_rays)
    rows, cols, seen = _cast(gt, x, y, ang, max_range)
    return rows[seen], cols[seen]


# ──────────────────────────────────────────────────────────────────────────────
#  Driving the robot on the graph
# ──────────────────────────────────────────────────────────────────────────────

def line_is_free(grid: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> bool:
    """True if every cell on the segment is known free (0) in ``grid``."""
    n = max(2, int(np.linalg.norm(p1 - p0) / (RES * 0.5)) + 1)
    s = np.linspace(0, 1, n)[:, None]
    pts = p0[None] * (1 - s) + p1[None] * s
    c = np.clip((pts[:, 0] / RES).astype(int), 0, grid.shape[1] - 1)
    r = np.clip((pts[:, 1] / RES).astype(int), 0, grid.shape[0] - 1)
    return bool((grid[r, c] == FREE).all())


def start_node(belief: np.ndarray, pos: np.ndarray, robot: np.ndarray) -> int | None:
    """Nearest graph node the robot can see in its belief map. (``ShortestPathSolver``
    snaps to the nearest node by Euclidean distance, which can be through a wall.)"""
    d = np.linalg.norm(pos - robot, axis=1)
    for i in np.argsort(d)[:8]:
        if d[i] > 3.0:
            break
        if line_is_free(belief, robot, pos[i]):
            return int(i)
    return None


def components(result) -> np.ndarray:
    """Connected-component label per node (index-aligned with node_ids)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    N = result.num_nodes
    ids = result.node_ids.cpu().numpy()
    lut = np.full(int(ids.max()) + 1, -1, np.int64)
    lut[ids] = np.arange(N)
    e = lut[result.edge_index.cpu().numpy()] if result.num_edges else np.zeros((0, 2), np.int64)
    e = e[(e >= 0).all(1)]
    adj = csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(N, N))
    return connected_components(adj, directed=False)[1]


def plan(solver, pos: np.ndarray, robot: np.ndarray, start: int, target: int) -> np.ndarray | None:
    """Graph path robot -> start node -> ... -> target, or None if unreachable."""
    if start == target:
        return np.array([[*robot, 0.0], [*pos[start], 0.0]])
    p = solver.shortest_path(pos[start, 0], pos[start, 1], pos[target, 0], pos[target, 1])
    if len(p) == 2 and np.linalg.norm(pos[target] - pos[start]) > 1e-3:
        return None  # the solver fell back to a straight line: no graph path
    return np.vstack([[*robot, 0.0], p])


def plan_best(solver, belief: np.ndarray, pos: np.ndarray, robot: np.ndarray, target: int,
              k: int = 4) -> np.ndarray | None:
    """Shortest of the paths that start at one of the ``k`` nearest visible nodes.

    Always starting at the single nearest node makes the robot backtrack to a
    node it has just passed, and with ~1 m steps it can shuttle back and forth
    indefinitely.
    """
    d = np.linalg.norm(pos - robot, axis=1)
    best, best_len, tried = None, np.inf, 0
    for i in np.argsort(d)[:12]:
        if d[i] > 3.0 or tried >= k:
            break
        if not line_is_free(belief, robot, pos[i]):
            continue
        tried += 1
        p = plan(solver, pos, robot, int(i), target)
        if p is None:
            continue
        length = float(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum())
        if length < best_len:
            best, best_len = p, length
    return best


def walk(gt: np.ndarray, path: np.ndarray, dist: float) -> tuple[np.ndarray, float, bool]:
    """Advance up to ``dist`` metres along the polyline, stopping before any
    ground-truth obstacle. Returns (new position, metres moved, reached end)."""
    pts = path[:, :2]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(seg.sum())
    if total < 1e-6:
        return pts[-1].copy(), 0.0, True
    s = np.arange(0.0, min(dist, total) + 1e-9, RES * 0.5)
    s = np.append(s, min(dist, total))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    i = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1)
    frac = np.where(seg[i] > 0, (s - cum[i]) / np.maximum(seg[i], 1e-9), 0.0)[:, None]
    samples = pts[i] + (pts[i + 1] - pts[i]) * frac
    c = np.clip((samples[:, 0] / RES).astype(int), 0, gt.shape[1] - 1)
    r = np.clip((samples[:, 1] / RES).astype(int), 0, gt.shape[0] - 1)
    blocked = gt[r, c] == OCC
    k = max(int(blocked.argmax()) - 1 if blocked.any() else len(s) - 1, 0)
    return samples[k].copy(), float(s[k]), (not blocked.any()) and dist >= total


def edge_segments(result) -> np.ndarray:
    """(E, 2, 2) edge endpoints for plotting."""
    if result.num_edges == 0:
        return np.zeros((0, 2, 2))
    ids = result.node_ids.cpu().numpy()
    pos = result.node_positions[:, :2].cpu().numpy()
    lut = np.full(int(ids.max()) + 1, -1, np.int64)
    lut[ids] = np.arange(len(ids))
    e = result.edge_index.cpu().numpy()
    s, t = lut[e[:, 0]], lut[e[:, 1]]
    ok = (s >= 0) & (t >= 0)
    return np.stack([pos[s[ok]], pos[t[ok]]], axis=1)


# ──────────────────────────────────────────────────────────────────────────────
#  Mock VLM
# ──────────────────────────────────────────────────────────────────────────────

class Sim2DOracleScorer:
    """Stand-in for a VLM, built from simulator ground truth.

    Mimics the kind of evidence a VLM uses: a view scores high when much of what
    it sees lies in the goal's room (think "I can see into a bedroom" when looking
    for a bed), and near 1 when the goal object itself is in view. Gaussian noise
    and an optional delay imitate an imperfect, slow model. Ignores images.
    """

    def __init__(self, gt: np.ndarray, goal_xy: np.ndarray, noise: float = 0.1,
                 latency_s: float = 0.0, seed: int = 0, max_range: float = 6.0):
        self.gt = gt
        self.goal_xy = np.asarray(goal_xy, float)
        self.rooms = room_map(gt.shape)
        self.goal_room = self.rooms[int(self.goal_xy[1] / RES), int(self.goal_xy[0] / RES)]
        self.noise = noise
        self.latency_s = latency_s
        self.max_range = max_range
        self._rng = np.random.default_rng(seed)
        self._lock = threading.Lock()  # numpy Generators are not thread-safe

    def score_views(self, views: Sequence[CameraObservation], goal: GoalSpec) -> list[ViewScore | None]:
        out: list[ViewScore | None] = []
        for v in views:
            r, c = visible_cells(self.gt, v.position[0], v.position[1], v.yaw, v.hfov, self.max_range)
            if len(r) == 0:
                out.append(ViewScore(0.0, 0.2, False, "nothing visible"))
                continue
            d_goal = np.min(np.hypot(c * RES - self.goal_xy[0], r * RES - self.goal_xy[1]))
            if d_goal < 0.35:
                out.append(ViewScore(0.97, 0.95, True, f"goal visible ({goal.text})"))
                continue
            frac = float(np.mean(self.rooms[r, c] == self.goal_room))
            with self._lock:
                eps = self._rng.normal(0.0, self.noise)
            out.append(ViewScore(float(np.clip(0.1 + 0.7 * frac + eps, 0, 1)), 0.6, False,
                                 f"{frac:.0%} of view in goal room"))
        if self.latency_s:
            time.sleep(self.latency_s)
        return out
