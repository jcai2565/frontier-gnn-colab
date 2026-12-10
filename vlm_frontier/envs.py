"""Object-search environments behind one interface, for :mod:`vlm_frontier.runner`.

An environment owns the ground truth (``gt`` map, goal, ``field`` = geodesic
distance to the success region) and does sensing and motion; the runner owns
the belief map, the graph, the VLM pipeline and the policy. Both environments
use the library's map convention (int8 -1/0/100, row 0 at the bottom, origin 0).

* :class:`Sim2DEnv`   — procedural 6-room floor plan, 360-degree LiDAR, LiDAR-hit detector.
* :class:`HabitatEnv` — one Habitat scene (e.g. MP3D), RGB-D camera, semantic-sensor detector.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.ndimage import minimum_filter

from .scorers import CameraObservation
from .sim2d import (
    OCC, RES, START_XY, Sim2DOracleScorer, geodesic_field, lidar_scan, make_floor_plan, place_goal, walk,
)

SUCCESS_RADIUS = 1.0


def goal_text(category: str) -> str:
    """Natural-language goal for a category name ("tv_monitor" -> "a TV")."""
    return {"tv_monitor": "a TV"}.get(category, f"a {category.replace('_', ' ')}")


class _FieldMixin:
    field: np.ndarray

    def _relax_field(self) -> None:
        # Graph nodes can sit a few cells off the ground-truth free space (frontier edges,
        # navmesh erosion near walls); read the field as the minimum within ~0.2 m.
        self.field_relaxed = minimum_filter(self.field, size=9, mode="nearest")

    def geodesic_at(self, xy: np.ndarray) -> np.ndarray:
        """(N,) geodesic distance to the success region at map positions (N, 2); inf if unreachable."""
        xy = np.atleast_2d(xy)
        H, W = self.field.shape
        r = np.clip((xy[:, 1] / RES).astype(int), 0, H - 1)
        c = np.clip((xy[:, 0] / RES).astype(int), 0, W - 1)
        return self.field_relaxed[r, c]


class Sim2DEnv(_FieldMixin):
    name = "sim2d"
    default_steps = 200
    default_step_len = 1.0

    def __init__(self, seed: int, category: str = "bed"):
        self.seed = seed
        self.category = category
        self.goal_text = goal_text(category)
        self.gt = make_floor_plan(seed)
        self.goal_xy = place_goal(self.gt, seed)
        H, W = self.gt.shape
        yy, xx = np.mgrid[0:H, 0:W]
        self.field = geodesic_field(self.gt, np.hypot(xx * RES - self.goal_xy[0], yy * RES - self.goal_xy[1])
                                    <= SUCCESS_RADIUS)
        self._relax_field()
        self.start, self.start_yaw = np.array(START_XY, float), 0.0

    def sense(self, belief: np.ndarray, robot: np.ndarray, yaw: float, step: int):
        lidar_scan(self.gt, belief, *robot)
        views = [CameraObservation(tuple(robot), yaw + k * math.pi / 2, math.radians(90),
                                   meta={"seed": self.seed, "step": step}) for k in range(4)]
        r, c = int(self.goal_xy[1] / RES), int(self.goal_xy[0] / RES)
        detected = bool((belief[r - 4: r + 5, c - 4: c + 5] == OCC).any())  # LiDAR has hit the object
        return views, (self.goal_xy.copy() if detected else None)

    def move(self, path: np.ndarray, dist: float):
        return walk(self.gt, path, dist)

    def distance_to_goal(self, robot: np.ndarray) -> float:
        return float(np.linalg.norm(robot - self.goal_xy))

    def mock_scorer(self, noise: float, seed: int, latency_s: float = 0.0):
        return Sim2DOracleScorer(self.gt, self.goal_xy, noise=noise, latency_s=latency_s, seed=seed)

    def close(self) -> None:
        pass


class HabitatEnv(_FieldMixin):
    """One episode in a Habitat scene. Pass a shared :class:`HabitatWorld` (loading one is slow).

    Views are rendered at fixed compass headings (map yaw 0, 90, 180, 270 degrees)
    so they match the pre-scored Claude cache (:mod:`vlm_frontier.prescored`).
    """

    name = "habitat"
    default_steps = 150
    default_step_len = 0.75

    def __init__(self, world, category: str, seed: int, min_start_dist: float = 4.0):
        self.world = world
        self.seed = seed
        self.category = category
        self.goal_text = goal_text(category)
        self.gt = world.gt
        self.goals = world.goal_objects(category)
        self.field = world.goal_field(category, SUCCESS_RADIUS)
        self._relax_field()
        self.start, self.start_yaw = world.sample_start(seed, category, min_dist=min_start_dist)
        self.frames: Sequence = ()

    def sense(self, belief: np.ndarray, robot: np.ndarray, yaw: float, step: int):
        w = self.world
        self.frames = w.render(robot, 0.0)
        for fr in self.frames:
            w.integrate_depth(belief, robot, fr)
        views = [CameraObservation(tuple(robot), fr.yaw, w.hfov, fr.rgb, w.max_depth,
                                   {"seed": self.seed, "step": step, "goal_pixels": w.goal_pixels(fr, self.goals)})
                 for fr in self.frames]
        return views, w.detect(self.frames, robot, self.goals)

    def move(self, path: np.ndarray, dist: float):
        return self.world.move_along(path, dist)

    def distance_to_goal(self, robot: np.ndarray) -> float:
        return self.world.distance_to_goal(robot, self.goals)

    def mock_scorer(self, noise: float, seed: int, latency_s: float = 0.0):
        from .habitat_world import HabitatOracleScorer
        return HabitatOracleScorer(self.world, self.category, noise=noise, latency_s=latency_s, seed=seed)

    def close(self) -> None:
        pass  # the world is shared across episodes
