"""NavGraphResult — output dataclass returned by NavigationGraphBuilder.update()."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import torch

from nav_graph.core.config import (
    NODE_TYPE_FREE_SPACE,
    NODE_TYPE_FRONTIER,
)


@dataclass
class NavGraphResult:
    """Output of a navigation graph build step.

    All tensors are returned on the device specified in the config (default: GPU).
    Call `.cpu()` helpers or `.to_numpy()` to move to CPU/numpy.

    What: One snapshot of the navigation graph handed to the caller after a build step: N nodes and
    E edges as parallel tensors, where row i of every per-node array describes the same node and
    edges name their endpoints by node ID. `NavigationGraphBuilder._get_result` fills every field;
    `BatchGlobalGraphGenerator.get_result` builds one per environment with only the five graph
    arrays (cloned).
    """

    # (N, 3) float32 tensor on the global graph's device (CUDA when available): world-frame x, y, z
    # of each node in metres. z is 0 for costmap input and is sampled from the elevation map for
    # `input_type="elevation_map"`.
    node_positions: torch.Tensor
    """(N, 3) float32 — world-frame [x, y, z] of each node."""

    # (N,) int64: the ID of each node. IDs are stable across updates, never reused and not
    # contiguous, so an ID is not a row index; row i of every per-node array belongs to node
    # `node_ids[i]`.
    node_ids: torch.Tensor
    """(N,) int64 — unique integer ID per node."""

    # (N,) int32: 0 = unknown, 1 = free space, 2 = frontier (`NODE_TYPE_*` in `config.py`).
    node_types: torch.Tensor
    """(N,) int32 — 0=unknown, 1=free_space, 2=frontier."""

    # (E, 2) int64: the two node IDs (not row indices) joined by each undirected edge, one row per
    # edge. The layout is (E, 2), not PyTorch Geometric's (2, E).
    edge_index: torch.Tensor
    """(E, 2) int64 — pairs of node IDs forming edges."""

    # (E,) float32, row-aligned with `edge_index`: the weight of each edge. For edges created by the
    # global merge it is the Euclidean distance in metres between the two nodes at the time the edge
    # was proposed.
    edge_weights: torch.Tensor
    """(E,) float32 — Euclidean weight of each edge."""

    # (F, 2) float32 tensor on the CPU, or None: world [x, y] in metres of the raw frontier cells
    # the 2-D detector found in this frame's grid, before clustering and snapping onto nodes. None
    # when detection is off, nothing was found, or the result comes from `get_graph()` or
    # `build_from_image()`.
    frontiers: Optional[torch.Tensor] = None
    """(F, 2) float32 — world-frame [x, y] raw frontier detections (before
    snapping to graph nodes). Always 2D since frontier detection operates on
    the 2D grid. For 3D frontier positions, use ``frontier_node_positions``
    which returns the full (F, 3) [x, y, z] from snapped graph nodes."""

    # (N, L + 1) float32 or None: one column per registered graph layer, each min-max normalised to
    # [0, 1], then a last `combined` column (weighted sum of the layers, normalised again);
    # row-aligned with `node_ids`. None when layer computation was skipped, no layer is registered
    # or the graph is empty.
    node_scores: Optional[torch.Tensor] = None
    """(N, L) float32 — per-node scores from L registered graph layers.
    Column order matches ``score_layer_names``. Recomputed fresh each frame,
    aligned with ``node_ids`` by index (position i = node_ids[i]).
    None if no layers are registered."""

    # Column names of `node_scores`, in order; the last one is `combined`. Empty list when
    # `node_scores` is None.
    score_layer_names: List[str] = field(default_factory=list)
    """Names of each column in ``node_scores``, in order."""

    # (N,) bool, row-aligned with `node_ids`: True for keypose nodes (nodes placed at the robot's
    # own poses by `nav_graph.planners.trajectory.KeyposeGraph`; never a merge target, removed only
    # with `force=True`). None only in results built by `BatchGlobalGraphGenerator.get_result`,
    # which does not fill it.
    keypose_mask: Optional[torch.Tensor] = None
    """(N,) bool — True for robot keypose nodes (``nav_graph.planners.trajectory.KeyposeGraph``), aligned with
    ``node_ids``. Keyposes are never merged, pruned or removed; edges between two keyposes are the driven path.
    None only for results built without a global graph."""

    # (N,) float32 or None, row-aligned with `node_ids`: only when `FrontierConfig.mode ==
    # "utility"`, the number of TARE frontier voxels each node can see (0 for visited nodes and for
    # nodes not scored yet). None in the other frontier modes.
    frontier_utility: Optional[torch.Tensor] = None
    """(N,) float32 — ``FrontierConfig.mode == "utility"`` only: the number of TARE frontier voxels each node can see
    (0 for visited nodes), aligned with ``node_ids``. None in the other modes."""

    # ── Basic properties ─────────────────────────────────────────────────

    @property
    def num_nodes(self) -> int:
        """Why: Callers print and log the graph size and size their buffers from it without touching
        tensor shapes.

        What: Returns the length of `node_ids`.

        Returns:
            count: Number of nodes N in the graph (int).
        """
        return self.node_ids.shape[0]

    @property
    def num_edges(self) -> int:
        """Why: Callers print and log the number of edges without touching tensor shapes.

        What: Returns the number of rows of `edge_index`; each undirected edge is one row.

        Returns:
            count: Number of edges E in the graph (int).
        """
        return self.edge_index.shape[0]

    @property
    def num_frontiers(self) -> int:
        """Why: Reports how many raw frontier cells the 2-D detector found in this frame;
        `examples/01_basic_graph_generation.py` prints it and
        `sim/hm3d_ovon/scripts/graph_episode.py` logs it.

        What: Returns the number of rows of `frontiers`, or 0 when `frontiers` is None. It is not
        the number of frontier nodes: count `node_types == 2` for that.

        Returns:
            count: Number of raw 2-D frontier detections F of this frame (int); 0 when there are
                none.
        """
        if self.frontiers is None:
            return 0
        return self.frontiers.shape[0]

    @property
    def frontier_node_positions(self) -> torch.Tensor:
        """Positions of nodes marked as frontier in the graph.

        Why: Gives the graph nodes currently labelled frontier, with their z, which the raw 2-D
        `frontiers` array does not have; `plot_frontiers` in `nav_graph/viz/visualizer.py` draws
        them.

        What: Returns the rows of `node_positions` whose `node_types` equals `NODE_TYPE_FRONTIER`
        (2).

        Returns:
            positions: (K, 3) float32 tensor on the graph's device: world x, y, z in metres of the K
                frontier nodes; (0, 3) when there are none. K is unrelated to `num_frontiers`.
        """
        mask = self.node_types == NODE_TYPE_FRONTIER
        return self.node_positions[mask]

    @property
    def num_keyposes(self) -> int:
        """Why: The status line of `scripts/deploy/graph_sources_node.py` and
        `tests/test_keyposes_and_churn.py` need the number of robot keypose nodes in the graph.

        What: Sums `keypose_mask`; returns 0 when the mask is None.

        Returns:
            count: Number of keypose nodes K (int).
        """
        return 0 if self.keypose_mask is None else int(self.keypose_mask.sum())

    @property
    def keypose_ids(self) -> torch.Tensor:
        """(K,) int64 — IDs of the keypose nodes.

        Why: Lets a caller address the keypose nodes by ID; `tests/test_keyposes_and_churn.py`
        compares it with the IDs the keypose chain was given.

        What: Returns `node_ids` filtered by `keypose_mask`, or an empty slice of `node_ids` when
        the mask is None.

        Returns:
            ids: (K,) int64 tensor of the keypose nodes' IDs, in row order; length 0 when there are
                none.
        """
        if self.keypose_mask is None:
            return self.node_ids[:0]
        return self.node_ids[self.keypose_mask]

    @property
    def keypose_positions(self) -> torch.Tensor:
        """(K, 3) float32 — positions of the keypose nodes.

        Why: Companion of `keypose_ids` that gives the driven path's node positions. Not called
        anywhere in the repository.

        What: Returns `node_positions` filtered by `keypose_mask`, or an empty slice when the mask
        is None.

        Returns:
            positions: (K, 3) float32 tensor: world x, y, z in metres of the keypose nodes, in row
                order; (0, 3) when there are none.
        """
        if self.keypose_mask is None:
            return self.node_positions[:0]
        return self.node_positions[self.keypose_mask]

    @property
    def free_space_node_positions(self) -> torch.Tensor:
        """Positions of nodes marked as free_space in the graph.

        Why: Counterpart of `frontier_node_positions` for the nodes of type free space. Not called
        anywhere in the repository.

        What: Returns the rows of `node_positions` whose `node_types` equals `NODE_TYPE_FREE_SPACE`
        (1).

        Returns:
            positions: (K, 3) float32 tensor: world x, y, z in metres of the free-space nodes; (0,
                3) when there are none.
        """
        mask = self.node_types == NODE_TYPE_FREE_SPACE
        return self.node_positions[mask]

    def get_scores(self, layer_name: str) -> torch.Tensor:
        """Return (N,) scores for a specific layer by name.

        Raises KeyError if the layer is not present.

        Why: Callers want one layer's scores by name instead of working out its column in
        `node_scores`; `examples/07_graph_layer_scoring.py` colours the nodes with it.

        What: Looks the name up in `score_layer_names` and returns that column of `node_scores`.
        Raises `KeyError` when `node_scores` is None or the name is not a column; `combined` is a
        valid name.

        Args:
            layer_name: Name of a registered graph layer as listed in `score_layer_names`, or
                `combined` for the weighted sum.

        Returns:
            scores: (N,) float32 tensor: that layer's score per node in [0, 1], row-aligned with
                `node_ids` (a view of the `node_scores` column).
        """
        if self.node_scores is None or layer_name not in self.score_layer_names:
            raise KeyError(f"No score layer named '{layer_name}'")
        idx = self.score_layer_names.index(layer_name)
        return self.node_scores[:, idx]

    # ── Conversion methods (delegate to graph_ops) ───────────────────────

    def to_numpy(self) -> dict:
        """Return all fields as numpy arrays (CPU).

        Why: Plotting, tests and export code work on NumPy arrays; `plot_nav_graph` in
        `nav_graph/viz/visualizer.py` and `tests/test_graph_builder.py` call it.

        What: Delegates to `graph_ops.to_numpy`, which copies the five graph tensors to the CPU as
        NumPy arrays and adds `frontiers` when it is not None. `node_scores`, `score_layer_names`,
        `keypose_mask` and `frontier_utility` are not included.

        Returns:
            arrays: Dict with keys `node_positions` (N, 3), `node_ids` (N,), `node_types` (N,),
                `edge_index` (E, 2), `edge_weights` (E,) and, when present, `frontiers` (F, 2):
                NumPy arrays with the tensors' dtypes.
        """
        from nav_graph.core.graph_ops import to_numpy
        return to_numpy(self)

    def to_dict(self) -> dict:
        """Serializable dict (lists) for JSON export.

        Why: Gives a JSON-serialisable form of the graph; `examples/01_basic_graph_generation.py`
        and `examples/05_incremental_global_graph_generation.py` export with it.

        What: Delegates to `graph_ops.to_dict`, which calls `to_numpy` and turns every array into
        nested Python lists.

        Returns:
            lists: Dict with the same keys as `to_numpy` (`node_positions`, `node_ids`,
                `node_types`, `edge_index`, `edge_weights`, optional `frontiers`), each a nested
                list.
        """
        from nav_graph.core.graph_ops import to_dict
        return to_dict(self)

    def to_adjacency_tensor(self) -> torch.Tensor:
        """(N, N) float32 adjacency matrix.

        Why: Dense-adjacency consumers (a policy that takes an N x N matrix, the tests) need the
        edge list as a matrix indexed by row, not by node ID.

        What: Delegates to `graph_ops.to_adjacency_tensor`: maps each edge's two node IDs to row
        indices and writes the edge weight symmetrically into an (N, N) zero matrix, one edge at a
        time in a Python loop. Edges whose endpoint ID is not in `node_ids` are skipped; more than
        30,000 nodes raises `ValueError`.

        Returns:
            adjacency: (N, N) float32 tensor on the device of `node_positions`: entry [i, j] is the
                weight of the edge between the nodes in rows i and j, 0 where there is no edge;
                symmetric.
        """
        from nav_graph.core.graph_ops import to_adjacency_tensor
        return to_adjacency_tensor(self)

    def to_pyg(self):
        """Convert to a PyTorch Geometric Data object (requires torch_geometric).

        Why: Hands the graph to a PyTorch Geometric model; `examples/04_rl_observation.py` shows it.

        What: Delegates to `graph_ops.to_pyg`: remaps node IDs to row indices and builds a
        `torch_geometric.data.Data` with each undirected edge written in both directions. An edge
        that names a node ID missing from `node_ids` raises `KeyError`.

        Returns:
            data: PyG `Data`: `x` = `node_positions` (N, 3), `edge_index` (2, 2E) int64 row indices,
                `edge_attr` (2E, 1) float32 weights, `node_type` = `node_types` (N,).
        """
        from nav_graph.core.graph_ops import to_pyg
        return to_pyg(self)
