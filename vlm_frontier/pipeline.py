"""Asynchronous VLM scoring of graph nodes from camera views.

Flow per simulator step::

    result = builder.update(grid, ...)                    # graph on GPU
    if pipe.wants_capture(result, robot_xy, yaw):         # new (node, heading)?
        pipe.submit(views)                                # non-blocking; scorer runs in a thread
    pipe.poll(result, belief=grid, resolution=res)        # apply finished scores
    scores, names = builder.compute_layers()              # "vlm_goal" now in the combined score
    feats = pipe.node_features(result)                    # (N, 6) for a GNN policy

A score is valid for the place and heading where its image was taken, so a
reading that arrives several steps late is still applied correctly: it is
projected onto every graph node inside that view's field-of-view cone (and in
line of sight, if a belief grid is given), weighted by the scorer's confidence
and by a cos^2 falloff away from the optical axis (as in VLFM).
"""

from __future__ import annotations

import logging
import math
from concurrent.futures import Future, ThreadPoolExecutor, wait
from typing import Sequence

import numpy as np
import torch

from nav_graph.core.graph_layer import ExternalLayer, MergePolicy

from .memory import NodeHeadingMemory
from .scorers import CameraObservation, GoalSpec, ViewScore, ViewScorer

logger = logging.getLogger(__name__)


class VLMFrontierPipeline:
    LAYER_NAME = "vlm_goal"

    def __init__(
        self,
        builder,
        scorer: ViewScorer,
        goal: GoalSpec,
        *,
        n_heading_bins: int = 8,
        layer_weight: float = 2.0,
        max_workers: int = 4,
        decay: float = 1.0,
        capture_radius: float = 0.75,
    ):
        """
        Args:
            builder: a ``NavigationGraphBuilder``; an ``ExternalLayer`` named
                ``vlm_goal`` is registered on it with ``layer_weight``.
            scorer: any :class:`ViewScorer` (``ClaudeScorer``, a mock, a cache).
            n_heading_bins: heading resolution of the per-node memory.
            max_workers: concurrent scorer calls in flight.
            decay: memory decay per rewrite (1.0 = plain confidence-weighted mean).
            capture_radius: a (node, heading bin) counts as covered once views were
                requested within this distance of the node.
        """
        self.builder = builder
        self.scorer = scorer
        self.goal = goal
        self.device = torch.device(builder.config.device)
        self.memory = NodeHeadingMemory(n_heading_bins, self.device, decay)
        self.capture_radius = capture_radius
        builder.add_layer(ExternalLayer(self.LAYER_NAME, ingest_policy=MergePolicy.REPLACE), weight=layer_weight)
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="vlm-scorer")
        self._pending: list[tuple[Future, list[CameraObservation]]] = []
        self._requested: set[tuple[int, int]] = set()  # (node id, heading bin) already sent
        self.stats = {"requests": 0, "views": 0, "scored_views": 0, "failed_views": 0, "goal_seen": 0}
        self.last_scores: list[tuple[CameraObservation, ViewScore | None]] = []

    # ── capture / submit ─────────────────────────────────────────────────────

    def _nearby_ids(self, result, xy) -> torch.Tensor:
        pos = result.node_positions[:, :2]
        d = torch.linalg.norm(pos - torch.tensor(xy, dtype=pos.dtype, device=pos.device), dim=1)
        return result.node_ids[d <= self.capture_radius]

    def wants_capture(self, result, robot_xy, yaw: float) -> bool:
        """True if no view was requested yet for a node near the robot at this heading."""
        if result.num_nodes == 0:
            return False
        ids = self._nearby_ids(result, robot_xy)
        if ids.numel() == 0:
            return False
        b = int(self.memory.heading_bin(yaw))
        return any((int(i), b) not in self._requested for i in ids.tolist())

    def submit(self, views: Sequence[CameraObservation], result=None) -> None:
        """Queue views taken at one position for scoring (non-blocking)."""
        views = list(views)
        if result is not None and result.num_nodes:
            for v in views:
                b = int(self.memory.heading_bin(v.yaw))
                self._requested.update((int(i), b) for i in self._nearby_ids(result, v.position).tolist())
        fut = self._pool.submit(self.scorer.score_views, views, self.goal)
        self._pending.append((fut, views))
        self.stats["requests"] += 1
        self.stats["views"] += len(views)

    @property
    def pending(self) -> int:
        return len(self._pending)

    # ── apply results ────────────────────────────────────────────────────────

    def project(self, view: CameraObservation, score: ViewScore, result,
                belief: torch.Tensor | None = None, resolution: float | None = None,
                origin: tuple[float, float] = (0.0, 0.0)) -> tuple[torch.Tensor, torch.Tensor]:
        """Nodes covered by a view and their weights: (node_ids (M,), weights (M,))."""
        pos = result.node_positions[:, :2]
        cam = torch.tensor(view.position, dtype=pos.dtype, device=pos.device)
        d = pos - cam
        dist = torch.linalg.norm(d, dim=1)
        delta = torch.remainder(torch.atan2(d[:, 1], d[:, 0]) - view.yaw + math.pi, 2 * math.pi) - math.pi
        half = view.hfov / 2
        at_camera = dist < 0.5  # the capture node itself has no meaningful bearing
        inside = (dist <= view.max_range) & ((delta.abs() <= half) | at_camera)
        if belief is not None and resolution is not None and inside.any():
            inside &= self._line_of_sight(cam, pos, inside, belief, resolution, origin)
        falloff = torch.cos(torch.clamp(delta.abs() / half, 0, 1) * (math.pi / 2)) ** 2
        falloff = torch.where(at_camera, torch.ones_like(falloff), falloff)
        w = score.confidence * falloff
        keep = inside & (w > 1e-4)
        return result.node_ids[keep], w[keep]

    @staticmethod
    def _line_of_sight(cam, pos, mask, belief, resolution, origin) -> torch.Tensor:
        """(N,) bool — no occupied belief cell between camera and node (vectorised)."""
        idx = mask.nonzero().squeeze(1)
        tgt = pos[idx]
        n_samples = int(torch.linalg.norm(tgt - cam, dim=1).max().item() / (resolution * 0.5)) + 2
        t = torch.linspace(0, 1, n_samples, device=pos.device)
        pts = cam[None, None, :] + t[None, :, None] * (tgt - cam)[:, None, :]   # (M, S, 2)
        H, W = belief.shape
        c = ((pts[..., 0] - origin[0]) / resolution).long().clamp(0, W - 1)
        r = ((pts[..., 1] - origin[1]) / resolution).long().clamp(0, H - 1)
        blocked = (belief[r, c] == 100).any(dim=1)
        out = torch.zeros_like(mask)
        out[idx] = ~blocked
        return out

    def poll(self, result, belief: np.ndarray | torch.Tensor | None = None,
             resolution: float | None = None, origin: tuple[float, float] = (0.0, 0.0),
             wait_all: bool = False) -> int:
        """Apply every finished scoring request to the memory and the ``vlm_goal`` layer.

        Returns the number of views applied. Call ``builder.compute_layers()``
        afterwards to refresh the combined score.
        """
        if wait_all and self._pending:
            wait([f for f, _ in self._pending])
        done = [(f, v) for f, v in self._pending if f.done()]
        if not done:
            return 0
        self._pending = [(f, v) for f, v in self._pending if not f.done()]
        if belief is not None and not torch.is_tensor(belief):
            belief = torch.as_tensor(np.ascontiguousarray(belief), device=self.device)

        all_ids, all_bins, all_vals, all_w = [], [], [], []
        self.last_scores = []
        applied = 0
        for fut, views in done:
            try:
                scores = fut.result()
            except Exception:  # a scorer bug must not kill the rollout
                logger.exception("scorer raised; %d views left unscored", len(views))
                scores = [None] * len(views)
            for view, sc in zip(views, scores):
                self.last_scores.append((view, sc))
                if sc is None:
                    self.stats["failed_views"] += 1
                    continue
                self.stats["scored_views"] += 1
                self.stats["goal_seen"] += int(sc.goal_visible)
                if result is None or result.num_nodes == 0:
                    continue
                ids, w = self.project(view, sc, result, belief, resolution, origin)
                if ids.numel() == 0:
                    continue
                all_ids.append(ids)
                all_bins.append(self.memory.heading_bin(view.yaw).expand(ids.shape[0]))
                all_vals.append(torch.full_like(w, sc.score))
                all_w.append(w)
                applied += 1
        if all_ids:
            ids = torch.cat(all_ids)
            self.memory.write(ids, torch.cat(all_bins), torch.cat(all_vals), torch.cat(all_w))
            touched = ids.unique()
            self.builder.ingest_layer_scores(self.LAYER_NAME, touched, self.memory.node_value(touched))
        return applied

    # ── policy features ──────────────────────────────────────────────────────

    def node_features(self, result) -> torch.Tensor:
        """(N, 6) VLM features aligned with ``result.node_ids``."""
        return self.memory.node_features(result.node_ids)

    def flush(self, timeout: float | None = None) -> None:
        wait([f for f, _ in self._pending], timeout=timeout)

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


def policy_node_features(result, robot_xy, pipeline: VLMFrontierPipeline | None = None,
                         scale: float = 10.0) -> tuple[torch.Tensor, list[str]]:
    """Node feature matrix for a GNN policy: geometry + node type (+ VLM memory).

    Returns ((N, F) tensor, feature names).
    """
    pos = result.node_positions[:, :2]
    rel = (pos - torch.tensor(robot_xy, dtype=pos.dtype, device=pos.device)) / scale
    feats = [rel, rel.norm(dim=1, keepdim=True),
             (result.node_types == 2).float().unsqueeze(1),
             (result.node_types == 1).float().unsqueeze(1)]
    names = ["rel_x", "rel_y", "rel_dist", "is_frontier", "is_free"]
    if pipeline is not None:
        feats.append(pipeline.node_features(result))
        names += list(NodeHeadingMemory.FEATURE_NAMES)
    return torch.cat(feats, dim=1), names
