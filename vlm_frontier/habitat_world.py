"""Habitat-sim adapter: one indoor scan (e.g. Matterport3D) as a 2-D map world.

Everything the 2-D simulator provides, but sensed through an RGB-D camera in a
real reconstructed house:

* ``gt``      — ground-truth int8 map from the scene's navmesh (navigable = free),
                used only for moving the robot, SPL and the mock VLM.
* ``render``  — RGB / depth / semantic images for a ring of headings at a pose.
* ``integrate_depth`` — depth image -> occupancy belief (obstacles = points
                between ``obstacle_band`` heights; free = floor up to the nearest
                obstacle in each image column).
* goal objects from the scene's semantic annotation, a semantic-sensor
  "object detector" stand-in, and ObjectNav success (within 1 m of the object).

Map frame: the library convention (row 0 at the bottom, x = col * RES,
y = row * RES, origin (0, 0)), so the helpers in :mod:`vlm_frontier.sim2d`
(``walk``, ``plan_best``, ``line_is_free``, ...) work unchanged. Habitat is
y-up with the camera looking down -z; ``map (x, y) = (x - x0, z1 - z)`` and
``map yaw = agent rotation about +y + pi/2``.

Requires ``habitat_sim`` (conda, Python 3.9 — see README section on Habitat).
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .scorers import CameraObservation, GoalSpec, ViewScore
from .sim2d import FREE, OCC, RES, geodesic_field, visible_cells

SUCCESS_RADIUS = 1.0


@dataclass
class GoalObject:
    category: str
    semantic_id: int
    xy: np.ndarray
    """Map-frame centre of the object's oriented bounding box."""
    obb: object
    """``habitat_sim.geo.OBB`` (world frame), for exact distance checks."""
    center_y: float
    """World height of the box centre."""


@dataclass
class Frame:
    """Sensor output for one heading."""
    yaw: float
    rgb: np.ndarray
    depth: np.ndarray
    semantic: np.ndarray | None


def find_scene_dataset_config(scene: str) -> str | None:
    """``*.scene_dataset_config.json`` in the scene's folder or the one above it, if any.

    MP3D needs it: its semantic mesh is stored with a different up-axis from the
    RGB mesh, and without the config the semantic labels land on the wrong surfaces.
    """
    import glob
    import os

    d = os.path.dirname(os.path.abspath(scene))
    for folder in (d, os.path.dirname(d)):
        hits = sorted(glob.glob(os.path.join(folder, "*.scene_dataset_config.json")))
        if hits:
            return hits[0]
    return None


class HabitatWorld:
    def __init__(self, scene: str, *, scene_dataset: str | None = "auto", width: int = 640, height: int = 480,
                 hfov_deg: float = 90.0, sensor_height: float = 0.88, max_depth: float = 5.0,
                 obstacle_band: tuple[float, float] = (0.2, 1.5), pad_m: float = 1.0, semantic: bool = True,
                 seed: int = 0, gpu_device_id: int = 0):
        import habitat_sim

        self._hs = habitat_sim
        self.scene = scene
        if scene_dataset == "auto":
            scene_dataset = find_scene_dataset_config(scene)
        self.scene_dataset = scene_dataset
        self.width, self.height = width, height
        self.hfov = math.radians(hfov_deg)
        self.sensor_height = sensor_height
        self.max_depth = max_depth
        self.obstacle_band = obstacle_band
        self.semantic = semantic

        sim_cfg = habitat_sim.SimulatorConfiguration()
        sim_cfg.scene_id = scene
        if scene_dataset:
            sim_cfg.scene_dataset_config_file = scene_dataset
        sim_cfg.enable_physics = False
        sim_cfg.gpu_device_id = gpu_device_id
        sim_cfg.random_seed = seed
        specs = []
        kinds = [("rgb", habitat_sim.SensorType.COLOR), ("depth", habitat_sim.SensorType.DEPTH)]
        if semantic:
            kinds.append(("semantic", habitat_sim.SensorType.SEMANTIC))
        for uuid, kind in kinds:
            s = habitat_sim.CameraSensorSpec()
            s.uuid, s.sensor_type = uuid, kind
            s.resolution = [height, width]
            s.position = [0.0, sensor_height, 0.0]
            s.hfov = hfov_deg
            specs.append(s)
        agent_cfg = habitat_sim.agent.AgentConfiguration(sensor_specifications=specs)
        self.sim = habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [agent_cfg]))
        self.pathfinder = self.sim.pathfinder
        if not self.pathfinder.is_loaded:
            raise RuntimeError(f"no navmesh for {scene}")

        # Floor level: the most common height of random navigable points
        self.pathfinder.seed(seed)
        hs = np.array([self.pathfinder.get_random_navigable_point()[1] for _ in range(200)])
        vals, counts = np.unique(np.round(hs, 1), return_counts=True)
        self.floor_y = float(np.median(hs[np.abs(hs - vals[counts.argmax()]) < 0.15]))

        # Ground-truth map: navmesh top-down view (row index grows with world z) flipped
        # so map row grows with -z, padded so walls just outside the navmesh fit.
        lo, _ = self.pathfinder.get_bounds()
        nav = np.flipud(self.pathfinder.get_topdown_view(RES, self.floor_y))
        p = int(round(pad_m / RES))
        self.gt = np.where(np.pad(nav, p, constant_values=False), FREE, OCC).astype(np.int8)
        self._x0 = float(lo[0]) - p * RES
        self._z1 = float(lo[2]) + nav.shape[0] * RES + p * RES
        self._goal_field: dict[str, np.ndarray] = {}

    # ── frames ───────────────────────────────────────────────────────────────

    def to_map(self, p) -> np.ndarray:
        return np.array([float(p[0]) - self._x0, self._z1 - float(p[2])])

    def to_world(self, xy, y: float | None = None) -> np.ndarray:
        return np.array([float(xy[0]) + self._x0, self.floor_y if y is None else y, self._z1 - float(xy[1])],
                        np.float32)

    def sample_start(self, seed: int, goal: str | None = None, min_dist: float = 3.0) -> tuple[np.ndarray, float]:
        """Random navigable start on the main floor (and >= ``min_dist`` geodesic from ``goal``)."""
        rng = np.random.default_rng(seed)
        self.pathfinder.seed(seed)
        field = self.goal_field(goal) if goal else None
        for _ in range(500):
            p = self.pathfinder.get_random_navigable_point()
            if abs(p[1] - self.floor_y) > 0.2:
                continue
            xy = self.to_map(p)
            r, c = int(xy[1] / RES), int(xy[0] / RES)
            if self.gt[r, c] != FREE:
                continue
            if field is not None and not (min_dist <= field[r, c] < np.inf):
                continue
            return xy, float(rng.uniform(-math.pi, math.pi))
        raise RuntimeError("could not sample a start pose")

    def move_along(self, path: np.ndarray, dist: float, step: float = 0.1) -> tuple[np.ndarray, float, bool]:
        """Drive up to ``dist`` metres along a map-frame polyline with Habitat's navmesh
        collision (``try_step`` slides along walls instead of stopping dead).

        Returns (new map position, metres actually moved, reached the end of the path).
        """
        pts = np.asarray(path)[:, :2]
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        total = float(seg.sum())
        cur = np.array(self.pathfinder.snap_point(self.to_world(pts[0])))
        if total < 1e-6:
            return self.to_map(cur), 0.0, True
        s = np.append(np.arange(step, min(dist, total), step), min(dist, total))
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        i = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1)
        frac = np.where(seg[i] > 0, (s - cum[i]) / np.maximum(seg[i], 1e-9), 0.0)[:, None]
        moved = 0.0
        for p in pts[i] + (pts[i + 1] - pts[i]) * frac:
            nxt = np.array(self.pathfinder.try_step(cur, self.to_world(p, float(cur[1]))))
            d = float(np.hypot(nxt[0] - cur[0], nxt[2] - cur[2]))
            if d < 1e-3:
                break  # blocked
            moved += d
            cur = nxt
        xy = self.to_map(cur)
        return xy, moved, dist >= total and float(np.linalg.norm(xy - pts[-1])) < 0.25

    # ── sensing ──────────────────────────────────────────────────────────────

    def render(self, xy, yaw: float, n_views: int = 4) -> list[Frame]:
        """Images for ``n_views`` headings evenly spaced from ``yaw`` (counter-clockwise)."""
        from habitat_sim.utils.common import quat_from_angle_axis

        agent = self.sim.get_agent(0)
        state = self._hs.AgentState()
        state.position = self.to_world(xy)
        frames = []
        for k in range(n_views):
            a = yaw + k * 2 * math.pi / n_views
            state.rotation = quat_from_angle_axis(a - math.pi / 2, np.array([0.0, 1.0, 0.0]))
            agent.set_state(state)
            obs = self.sim.get_sensor_observations()
            frames.append(Frame(a, obs["rgb"][..., :3].copy(), obs["depth"].copy(),
                                obs["semantic"].copy() if self.semantic else None))
        return frames

    def _project(self, xy, yaw: float, depth: np.ndarray, stride: int):
        """Depth pixels -> (map x, map y, height above floor, planar range, column bearing)."""
        H, W = depth.shape
        f = (W / 2) / math.tan(self.hfov / 2)
        v, u = np.mgrid[0:H:stride, 0:W:stride]
        d = depth[::stride, ::stride].astype(np.float64)
        right = (u + 0.5 - W / 2) / f * d
        up = (H / 2 - v - 0.5) / f * d
        c, s = math.cos(yaw), math.sin(yaw)
        px = xy[0] + d * c + right * s
        py = xy[1] + d * s - right * c
        bearing = yaw - np.arctan((u[0] + 0.5 - W / 2) / f)
        return px, py, self.sensor_height + up, np.hypot(d, right), bearing, d

    def integrate_depth(self, belief: np.ndarray, xy, frame: Frame, stride: int = 2) -> None:
        """Update the int8 belief map in place from one depth image.

        Obstacles stay obstacles (the scene is static); free space never overwrites them.
        """
        px, py, h, rng, bearing, d = self._project(xy, frame.yaw, frame.depth, stride)
        valid = d > 0.05
        lo, hi = self.obstacle_band
        obst = valid & (d <= self.max_depth) & (h > lo) & (h < hi)
        Hm, Wm = belief.shape

        # free: along each image column's bearing, up to its nearest obstacle (or max range)
        nearest = np.where(obst, rng, np.inf).min(axis=0)
        reach = np.where(valid.any(axis=0), np.minimum(nearest - RES, self.max_depth), 0.0)
        ts = np.arange(0.0, self.max_depth, RES * 0.5)
        keep = ts[None, :] < reach[:, None]
        fx = xy[0] + np.cos(bearing)[:, None] * ts[None, :]
        fy = xy[1] + np.sin(bearing)[:, None] * ts[None, :]
        cc, rr = (fx[keep] / RES).astype(np.int64), (fy[keep] / RES).astype(np.int64)
        ok = (cc >= 0) & (cc < Wm) & (rr >= 0) & (rr < Hm)
        rr, cc = rr[ok], cc[ok]
        known_occ = belief[rr, cc] == OCC
        belief[rr[~known_occ], cc[~known_occ]] = FREE

        cc, rr = (px[obst] / RES).astype(np.int64), (py[obst] / RES).astype(np.int64)
        ok = (cc >= 0) & (cc < Wm) & (rr >= 0) & (rr < Hm)
        belief[rr[ok], cc[ok]] = OCC

    # ── goals ────────────────────────────────────────────────────────────────

    def goal_objects(self, category: str) -> list[GoalObject]:
        """Annotated instances of ``category`` on this floor (needs the semantic mesh)."""
        out = []
        for o in self.sim.semantic_scene.objects:
            if o is None or o.category is None or o.category.name() != category:
                continue
            c = np.array(o.obb.center)  # aabb is unreliable in MP3D annotations; obb is not
            if not (self.floor_y - 0.5 < c[1] < self.floor_y + 2.5):
                continue
            out.append(GoalObject(category, int(o.semantic_id), self.to_map(c), o.obb, float(c[1])))
        return out

    def distance_to_goal(self, xy, goals: Sequence[GoalObject]) -> float:
        """Horizontal-ish distance from the robot to the nearest goal box (m)."""
        return min(float(g.obb.distance(self.to_world(xy, g.center_y))) for g in goals)

    def goal_field(self, category: str, radius: float = SUCCESS_RADIUS) -> np.ndarray:
        """Geodesic distance (m) on ``gt`` to the nearest cell within ``radius`` of a goal box."""
        if category in self._goal_field:
            return self._goal_field[category]
        goals = self.goal_objects(category)
        if not goals:
            raise ValueError(f"no '{category}' in {self.scene}")
        src = np.zeros(self.gt.shape, bool)
        for g in goals:
            ext = float(np.max(np.array(g.obb.sizes))) / 2 + radius
            r0, r1 = int((g.xy[1] - ext) / RES), int((g.xy[1] + ext) / RES) + 1
            c0, c1 = int((g.xy[0] - ext) / RES), int((g.xy[0] + ext) / RES) + 1
            for r in range(max(r0, 0), min(r1, self.gt.shape[0])):
                for c in range(max(c0, 0), min(c1, self.gt.shape[1])):
                    if self.gt[r, c] == FREE and not src[r, c]:
                        p = self.to_world(((c + 0.5) * RES, (r + 0.5) * RES), g.center_y)
                        src[r, c] = g.obb.distance(p) <= radius
        field = geodesic_field(self.gt, src)
        self._goal_field[category] = field
        return field

    def detect(self, frames: Sequence[Frame], xy, goals: Sequence[GoalObject], max_dist: float = 3.0,
               min_pixels: int = 400) -> np.ndarray | None:
        """Stand-in object detector from the semantic sensor: map position of the goal
        if enough goal pixels are within ``max_dist``, else None."""
        ids = np.array([g.semantic_id for g in goals])
        pts = []
        for fr in frames:
            if fr.semantic is None:
                continue
            m = np.isin(fr.semantic, ids) & (fr.depth > 0) & (fr.depth < max_dist)
            if m.sum() < min_pixels:
                continue
            px, py, *_ = self._project(xy, fr.yaw, np.where(m, fr.depth, 0.0), 1)
            sel = m
            pts.append(np.stack([px[sel], py[sel]], 1))
        if not pts:
            return None
        return np.concatenate(pts).mean(0)

    def goal_pixels(self, frame: Frame, goals: Sequence[GoalObject], max_dist: float = 6.0) -> int:
        if frame.semantic is None:
            return 0
        ids = np.array([g.semantic_id for g in goals])
        return int((np.isin(frame.semantic, ids) & (frame.depth > 0) & (frame.depth < max_dist)).sum())

    def close(self) -> None:
        self.sim.close()


class HabitatOracleScorer:
    """Stand-in for a VLM in Habitat, built from privileged ground truth.

    Score = how much geodesic progress toward the goal the view looks out over
    (``field[camera] - min field[visible cells]``, scaled by the view range), or
    ~1 when the goal object is visible (``meta['goal_pixels']`` from the semantic
    sensor). Gaussian noise imitates an imperfect model. This is an *upper bound*
    style signal — a real VLM only sees the image — so use it to check the
    plumbing, not to estimate how much Claude will help.
    """

    def __init__(self, world: HabitatWorld, category: str, noise: float = 0.1, latency_s: float = 0.0,
                 seed: int = 0, min_goal_pixels: int = 400):
        self.gt = world.gt
        self.field = world.goal_field(category)
        self.noise = noise
        self.latency_s = latency_s
        self.min_goal_pixels = min_goal_pixels
        self._rng = np.random.default_rng(seed)
        self._lock = threading.Lock()

    def score_views(self, views: Sequence[CameraObservation], goal: GoalSpec) -> list[ViewScore | None]:
        out: list[ViewScore | None] = []
        for v in views:
            if v.meta.get("goal_pixels", 0) >= self.min_goal_pixels:
                out.append(ViewScore(0.97, 0.95, True, "goal visible"))
                continue
            x, y = v.position
            here = self.field[int(y / RES), int(x / RES)]
            r, c = visible_cells(self.gt, x, y, v.yaw, v.hfov, v.max_range)
            seen = self.field[r, c]
            seen = seen[np.isfinite(seen)]
            if len(seen) == 0 or not np.isfinite(here):
                out.append(ViewScore(0.05, 0.3, False, "nothing navigable in view"))
                continue
            gain = float(here - seen.min())
            with self._lock:
                eps = self._rng.normal(0.0, self.noise)
            out.append(ViewScore(float(np.clip(0.1 + 0.8 * gain / v.max_range + eps, 0, 1)), 0.6, False,
                                 f"{gain:.1f} m of progress toward the goal in view"))
        if self.latency_s:
            time.sleep(self.latency_s)
        return out
