"""Built-in exploration scoring layer.

Assigns a score to every node in the graph. Frontier nodes receive high scores
based on three GPU-computed sub-signals:

1. **Information gain** — how much unknown space surrounds the node
   (convolution-based: fraction of unknown cells in a radius).
2. **Yaw alignment** — how well the node aligns with the robot's current
   heading (frontiers directly ahead score higher, reducing yaw change).
3. **Distance penalty** — closer nodes score higher (inverse-distance weighting).

Non-frontier nodes receive a base score of 0 plus any information gain,
keeping the tensor useful for downstream consumers that care about all nodes.

All computation is vectorized on the GPU — zero Python for-loops.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import numpy as np

from nav_graph.core.config import ExplorationConfig
from nav_graph.core.graph_layer import ComputeLayer, GraphContext


class ExplorationLayer(ComputeLayer):
    """GPU-accelerated exploration scoring for frontier-driven navigation.

    Args:
        config: Exploration scoring parameters.

    What: A `ComputeLayer` (the per-node scoring layer interface of `graph_layer.py`) registered
    under the name `exploration`, which rates how worthwhile each node is as the next exploration
    target. It holds only its `ExplorationConfig`; everything else comes from the `GraphContext` of
    the current frame.
    """

    name = "exploration"

    def __init__(self, config: ExplorationConfig | None = None):
        """Why: Stores the scoring weights; `NavigationGraphBuilder._setup` builds the layer with
        `NavGraphConfig.exploration`.

        What: Keeps `config`, or a default `ExplorationConfig` when none is given, as `self.config`.

        Args:
            config: `ExplorationConfig` with the weights and scales of the three sub-scores and the
                frontier bonus; `None` uses the defaults.
        """
        self.config = config or ExplorationConfig()

    def compute(self, ctx: GraphContext) -> torch.Tensor:
        """Compute exploration scores for all nodes.

        Returns:
            (N,) float32 tensor on ``ctx.device``. Higher = more valuable
            exploration target. Non-frontier nodes get 0 unless they have
            meaningful information gain.

        Why: The method `GraphLayerRegistry.compute_all` calls once per frame to get this layer's
        score for every node, so that a consumer of `NavGraphResult.node_scores` can rank
        exploration targets.

        What: Computes the three sub-scores, sums them weighted by `info_gain_weight`,
        `yaw_alignment_weight` and `distance_weight`, and adds `frontier_bonus` to the nodes of type
        frontier. Every node gets all three sub-scores, not only frontier nodes. The result is raw:
        the registry rescales it to 0..1 afterwards. An empty graph gives an empty tensor.

        Args:
            ctx: `GraphContext` of the current frame: node positions and types on the GPU, the
                robot's last recorded xy and its yaw (either may be None), and the latest int8
                occupancy grid with its resolution and origin (may be None).

        Returns:
            scores: (N,) float32 tensor on `ctx.device`, one raw score per node in the order of
                `ctx.node_positions`; higher means a better exploration target.
        """
        N = ctx.num_nodes
        if N == 0:
            return torch.empty(0, dtype=torch.float32, device=ctx.device)

        cfg = self.config

        # ── 1. Information gain (convolution on GPU) ─────────────────────
        info_gain = self._compute_info_gain(ctx)

        # ── 2. Yaw alignment ────────────────────────────────────────────
        yaw_score = self._compute_yaw_alignment(ctx)

        # ── 3. Distance score (inverse distance) ────────────────────────
        dist_score = self._compute_distance_score(ctx)

        # ── Combine ─────────────────────────────────────────────────────
        scores = (
            cfg.info_gain_weight * info_gain
            + cfg.yaw_alignment_weight * yaw_score
            + cfg.distance_weight * dist_score
        )

        # Frontier bonus — makes frontier nodes stand out
        frontier_mask = ctx.frontier_mask
        scores[frontier_mask] = scores[frontier_mask] + cfg.frontier_bonus

        return scores

    # ── Sub-score computations (all GPU-vectorized, zero for loops) ──────

    def _compute_info_gain(self, ctx: GraphContext) -> torch.Tensor:
        """Fraction of unknown cells in the (2k+1) x (2k+1) window around each node.

        1. Build a binary unknown mask on GPU: (1, 1, H, W)
        2. Count the unknown cells of every window with two 1-D box sums (rows,
           then columns): 2 * (2k+1) taps per cell instead of (2k+1)^2. The sums
           are whole numbers, so they are exact in float32.
        3. Sample the counts at each node's (row, col) and divide by the window
           area. Cells outside the grid count as known (zero padding).

        Why: Rates how much unexplored space lies around a node, so that nodes next to large unknown
        areas score higher.

        What: Marks the unknown cells (value -1) of `ctx.occupancy_grid`, counts them in a square
        window of half-width `k = max(int(info_gain_radius / resolution), 1)` cells around every
        cell with two 1-D box sums on the GPU, reads the count at each node's cell and divides by
        the window area. Positions outside the grid count as known. A node outside the grid is
        clamped to the nearest border cell and takes that cell's value. Returns zeros when the grid,
        its resolution or its origin is missing.

        Args:
            ctx: `GraphContext`; reads `occupancy_grid` ((H, W) int8 NumPy array, -1 unknown, row
                along +y and column along +x), `grid_resolution` (metres per cell), `grid_origin`
                (world xy of the outer corner of cell [0, 0]) and `node_positions`.

        Returns:
            info_gain: (N,) float32 on `ctx.device`: the fraction of unknown cells in the window
                around each node, 0 to 1.
        """
        N = ctx.num_nodes
        device = ctx.device

        if (ctx.occupancy_grid is None or ctx.grid_resolution is None
                or ctx.grid_origin is None):
            return torch.zeros(N, dtype=torch.float32, device=device)

        grid = ctx.occupancy_grid  # (H, W) int8
        res = ctx.grid_resolution
        ox, oy = ctx.grid_origin
        H, W = grid.shape
        radius = self.config.info_gain_radius

        # Unknown-cell count of every window: separable box sum
        unknown = torch.from_numpy(np.ascontiguousarray(grid == -1)).to(device)
        unknown = unknown.float().unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
        k = int(radius / res)
        k = max(k, 1)
        kernel_size = 2 * k + 1
        count = F.avg_pool2d(unknown, kernel_size=(kernel_size, 1), stride=1,
                             padding=(k, 0), divisor_override=1)
        count = F.avg_pool2d(count, kernel_size=(1, kernel_size), stride=1,
                             padding=(0, k), divisor_override=1)[0, 0]  # (H, W)

        # Convert node world positions → grid row/col indices
        node_xy = ctx.node_positions[:, :2]  # (N, 2)
        col = ((node_xy[:, 0] - ox) / res).long().clamp(0, W - 1)
        row = ((node_xy[:, 1] - oy) / res).long().clamp(0, H - 1)

        # Sample at each node position (fully vectorized)
        return count[row, col] / float(kernel_size * kernel_size)

    def _compute_yaw_alignment(self, ctx: GraphContext) -> torch.Tensor:
        """Score nodes by alignment with robot heading.

        Uses ``cos(angle_diff)`` rescaled to [0, 1]:
        1.0 = directly ahead, 0.0 = directly behind.

        Why: Prefers nodes in front of the robot, so that going to the best-scored node needs little
        turning.

        What: Takes the bearing from the robot to each node in the xy plane, subtracts the robot's
        yaw, wraps the difference to [-pi, pi] and returns `(cos(difference) + 1) / 2`. Returns
        zeros when the robot position or the yaw is unknown.

        Args:
            ctx: `GraphContext`; reads `robot_position` (world x, y in metres), `robot_yaw`
                (radians, 0 along +x, pi/2 along +y) and `node_positions`.

        Returns:
            yaw_score: (N,) float32 on `ctx.device`: 1 for a node straight ahead of the robot, 0.5
                for one at right angles, 0 for one straight behind.
        """
        N = ctx.num_nodes
        device = ctx.device

        if ctx.robot_position is None or ctx.robot_yaw is None:
            return torch.zeros(N, dtype=torch.float32, device=device)

        rx, ry = ctx.robot_position
        robot_xy = torch.tensor([rx, ry], dtype=torch.float32, device=device)
        node_xy = ctx.node_positions[:, :2]  # (N, 2)

        diff = node_xy - robot_xy  # (N, 2)
        angles = torch.atan2(diff[:, 1], diff[:, 0])  # (N,)

        # Wrap difference to [-pi, pi]
        angle_diff = angles - ctx.robot_yaw
        angle_diff = torch.remainder(angle_diff + math.pi, 2 * math.pi) - math.pi

        # cos(0) = 1 (ahead), cos(pi) = -1 (behind) → rescale to [0, 1]
        return (torch.cos(angle_diff) + 1.0) * 0.5

    def _compute_distance_score(self, ctx: GraphContext) -> torch.Tensor:
        """Inverse-distance score: ``1 / (1 + scale * dist)``.

        Why: Prefers nodes near the robot, so that the best-scored node is cheap to reach.

        What: Returns `1 / (1 + distance_penalty_scale * d)`, where `d` is the straight-line xy
        distance in metres from the robot to the node; obstacles and the graph's edges are ignored.
        Returns zeros when the robot position is unknown.

        Args:
            ctx: `GraphContext`; reads `robot_position` (world x, y in metres) and `node_positions`.

        Returns:
            dist_score: (N,) float32 on `ctx.device`: 1 at the robot's position, falling towards 0
                with distance.
        """
        N = ctx.num_nodes
        device = ctx.device

        if ctx.robot_position is None:
            return torch.zeros(N, dtype=torch.float32, device=device)

        rx, ry = ctx.robot_position
        robot_xy = torch.tensor([rx, ry], dtype=torch.float32, device=device)
        dists = torch.norm(ctx.node_positions[:, :2] - robot_xy, dim=1)

        scale = self.config.distance_penalty_scale
        return 1.0 / (1.0 + scale * dists)
