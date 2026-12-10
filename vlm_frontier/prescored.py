"""Look up pre-computed VLM scores instead of calling the model.

``experiments/prescore_claude.py`` scores 4 fixed-heading views at every
viewpoint of a grid over a scene. :class:`PrescoredScorer` answers
``score_views`` from that cache: nearest viewpoint (within ``max_offset`` m) and
nearest heading. Identical inputs for every policy, simulator speed, no API cost.
"""

from __future__ import annotations

import json
import math
import os
from typing import Sequence

import numpy as np

from .scorers import CameraObservation, GoalSpec, ViewScore


class PrescoredScorer:
    def __init__(self, cache_dir: str, category: str, max_offset: float = 0.5, scores_file: str = "scores.json"):
        cache_dir = os.path.expanduser(cache_dir)
        with open(os.path.join(cache_dir, "viewpoints.json")) as f:
            meta = json.load(f)
        with open(os.path.join(cache_dir, scores_file)) as f:
            scores = json.load(f)["scores"]
        if category not in scores:
            raise KeyError(f"no cached scores for '{category}' (have {sorted(scores)})")
        vps = meta["viewpoints"]
        self.xy = np.array([v["xy"] for v in vps])
        self.yaws = np.array(vps[0]["yaws"])
        table = scores[category]
        self.scores: list[list[ViewScore | None]] = [
            [None if s is None else ViewScore(s["score"], s["confidence"], s["goal_visible"], s["reason"])
             for s in table.get(str(v["id"]), [None] * len(self.yaws))] for v in vps]
        self.max_offset = max_offset
        self.misses = 0

    def lookup(self, position, yaw: float) -> ViewScore | None:
        d = np.linalg.norm(self.xy - np.asarray(position), axis=1)
        i = int(d.argmin())
        if d[i] > self.max_offset:
            self.misses += 1
            return None
        dy = np.abs((self.yaws - yaw + math.pi) % (2 * math.pi) - math.pi)
        return self.scores[i][int(dy.argmin())]

    def score_views(self, views: Sequence[CameraObservation], goal: GoalSpec) -> list[ViewScore | None]:
        return [self.lookup(v.position, v.yaw) for v in views]
