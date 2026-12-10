"""Global Graph Assembler.

This helper consumes per-frame/local graphs (such as the ones produced by
``WaypointGraphGenerator``) and incrementally builds a stitched, world-frame
graph stored entirely as GPU tensors. It handles:

* merging nearby free-space nodes (ignores skeleton nodes)
* persisting/freeing nodes using a retention factor (0 → only current frame,
  1 → keep everything forever)
* maintaining a probabilistic heatmap of boundary observations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Iterable, Set
import math

import cv2
import numpy as np
import networkx as nx
import os
import torch
import torch.utils.dlpack
import cupy as cp
import string

@dataclass
class GlobalGraphGenerator:
    """Incrementally build a stitched global graph.

    The global graph is stored entirely as GPU tensors. Local graphs arrive as
    networkx graphs and are converted to tensors during the merge step.

    Args:
        merge_distance: Maximum world-distance between two free-space nodes
            to consider them the "same" node when merging (meters).
        retention_factor: Controls how long unseen nodes stay around.
            0.0 → drop nodes immediately if not observed this frame.
            1.0 → keep nodes forever.
        boundary_increment: How much to increment the obstacle probability
            whenever a boundary node is re-observed.
        boundary_decay: How quickly unseen obstacle probabilities decay.

    What: The global graph as a set of torch tensors plus the methods that change it. Row i of
    `_global_pos`, `_global_ids`, `_global_node_types` and `_global_keypose` describes one node and
    row j of `_global_edge_ids` and `_global_edge_weights` one edge, so every change must go through
    the primitives (`add_nodes`, `remove_nodes`, `add_edges`, `remove_edges`) or keep the rows
    aligned itself. A keypose is a node at one of the robot's own past poses, added by
    `KeyposeGraph`; every other node is called a sampled node. Edges between sampled nodes are
    capped at `max_connections` per node and chosen from a pool of all known valid edges; edges that
    touch a keypose are outside the cap.
    """

    # Merge radius in metres (3-D distance): a local node closer than this to an existing sampled
    # node takes that node's ID and position instead of becoming a new node.
    # `NavigationGraphBuilder` fills it from `NavGraphConfig.global_merge_distance`.
    merge_distance: float = 0.05
    # Only range-checked: `add_local_graph` and `add_local_graph_gpu` raise `ValueError` when it is
    # outside 0 to 1. No code drops unseen nodes, so the value changes nothing, whatever the class
    # docstring says.
    retention_factor: float = 0.5
    # Read nowhere. Leftover of the older boundary-probability feature.
    boundary_increment: float = 0.2
    # Factor applied to unseen entries of `_boundary_probs` by `_decay_boundaries`, which nothing
    # calls: no effect.
    boundary_decay: float = 0.9
    # Cell size in metres of the unused boundary-probability grid (`_quantize`, `_cell_center`) and
    # of its shading in `debug_visualize`: no effect on the graph.
    boundary_cell_size: float = 0.05
    # Most edges a sampled node may have to other sampled nodes. Enforced by `_reselect_edges` on
    # prune frames and by the degree check of `add_edges`; edges that touch a keypose are not
    # counted, and between prune frames a node can exceed it.
    max_connections: int = 15
    # The degree cap is enforced on every N-th call of `_prune_redundant_edges`, which runs once per
    # merge that finds at least one node pair in range; on the frames in between new edges are
    # appended without the cap. It is used as a modulus, so 0 raises.
    pruning_frequency: int = 6
    # Metres (3-D distance): the merge proposes an edge only between a node of the current frame and
    # a sampled node closer than this, so it is the longest edge a merge creates. Edges added
    # through `add_edges` are not limited by it.
    max_candidate_edge_distance: float = 0.5
    # Metres (3-D distance): only sampled nodes within this distance of the centroid of the current
    # frame's nodes are edge partners in `_connect_local_nodes`. It limits the size of the distance
    # matrix; two nodes that both lie farther from the centroid than this are never paired.
    max_candidate_edge_search_distance: float = 10
    # Size of the remembered occupancy map `_ext_map` as a multiple of the local map's height and
    # width. `NavigationGraphBuilder` does not pass it, so the single-robot pipeline uses the
    # default.
    ext_scale_factor: float = 1.5          # extended map is this multiple of the local map size

    # The local map of the latest merge after its 180-degree rotation: (H, W) NumPy array, 255 =
    # free. `batch_collision_check` reads it only while `_ext_map` does not exist, and every merge
    # creates that map before any edge is tested; in practice it is a record of the last input.
    occ_grid: np.ndarray = None            # 255 = free, 0 = occupied
    # Cell size in metres of `occ_grid`; overwritten by every merge.
    occ_resolution: float = 0.04
    # World (x, y) in metres of the centre of `occ_grid`; overwritten by every merge.
    occ_center: Tuple[float, float] = (0.0, 0.0)   # world coords of grid center (user-provided)

    # Never read or written anywhere: an unused leftover.
    _colliding_edges: Set[Tuple[int, int]] = field(default_factory=set, init=False)

    # --- Global graph stored as tensors (on GPU when available) ---
    # (N, 3) float32: world x, y, z in metres of every node. Rows are appended by `add_nodes` and by
    # the merge and removed by `remove_nodes`; nothing moves an existing node.
    _global_pos: torch.Tensor = field(init=False)            # (N, 3) node positions
    # (N,) long: the stable ID of the node in the same row. IDs are handed out from `_next_node_id`,
    # have gaps once nodes are removed and are never reused, so an ID is not a row index.
    _global_ids: torch.Tensor = field(init=False)            # (N,)   node integer IDs
    # (N,) int32 type code per node: 0 unknown, 1 free space, 2 frontier. The merge overwrites a
    # node's type with the local type when a local node merges onto it, and `NavigationGraphBuilder`
    # writes frontier labels into this tensor directly.
    _global_node_types: torch.Tensor = field(init=False)     # (N,)   node type IDs (0=unknown, 1=free_space, 2=frontier)
    # (N,) bool: True for keypose nodes. A keypose is never a merge target, is skipped by
    # `remove_nodes` unless forced, is not an edge partner in the merge, and its edges are neither
    # counted nor pruned by the degree cap.
    _global_keypose: torch.Tensor = field(init=False)        # (N,)   bool, node is a robot keypose (see below)
    # (E, 2) long: the active edges as pairs of node IDs. Edges are undirected and stored once, in
    # either order; this is the edge set `get_global_graph` returns.
    _global_edge_ids: torch.Tensor = field(init=False)       # (E, 2) pairs of node IDs
    # (E,) float32: weight of the edge in the same row. The merge stores the 3-D distance in metres
    # between the endpoints; `add_edges` stores what the caller gives.
    _global_edge_weights: torch.Tensor = field(init=False)   # (E,)   edge weights
    # (P, 2) long: the candidate pool. One row per ID pair for every edge between two sampled nodes
    # that passed the merge's collision check or was accepted by `add_edges`, active or not;
    # `_reselect_edges` picks the active sampled edges from it.
    _cand_edge_ids: torch.Tensor = field(init=False)         # (P, 2) candidate pool: every known valid edge between
    # (P,) float32: weight of the pool entry in the same row, the smallest weight given for that
    # pair so far.
    _cand_edge_weights: torch.Tensor = field(init=False)     # (P,)   sampled nodes (selected or not), see _reselect_edges

    ## NOTE: THROUGHOUT THE CODE ENSURE THAT i-th NODE IN _global_pos CORRESPONDS TO i-th NODE ID in _global_ids,
    # _global_node_types and _global_keypose. SIMILARLY _global_edge_ids and _global_edge_weights, and
    # _cand_edge_ids and _cand_edge_weights.
    #
    # Node IDs are stable, non-contiguous, and monotonically assigned via
    # _next_node_id.  IDs are never reused after removal.  Edge endpoints
    # store node IDs (not array indices).
    #
    # Keyposes (nav_graph.planners.trajectory.KeyposeGraph): nodes at the robot's own poses, TARE's keypose graph in
    # this graph. They are never merge targets (local samples never collapse onto them), never removed unless
    # remove_nodes(..., force=True), and every edge touching one is outside the degree cap (neither pruned nor
    # counted). Edges between two keyposes are permanent: remove_edges skips them unless force=True.
    #
    # Edge selection (degree cap): every valid edge between two sampled nodes that was ever found (merge proposals
    # that passed the collision check, add_edges) is kept in the candidate pool; on prune frames the active edge set
    # is the greedy degree-capped selection over the WHOLE pool (ascending weight, ties by id pair), so it is a
    # function of the pool as a set: re-proposing an edge that lost changes nothing, arrival order does not matter.

    # The ID the next new node receives. It only grows: `add_nodes` and the merge advance it and
    # nothing lowers it, which is why removed IDs never return.
    _next_node_id: int = field(default=0, init=False)
    # Never read or written anywhere: an unused leftover.
    _node_usage: Dict[int, float] = field(default_factory=dict, init=False)
    # Dict from boundary cell key (ix, iy) to an obstacle probability, from the older boundary
    # feature. Nothing writes entries, so it stays empty; read only by `_decay_boundaries`,
    # `boundary_probabilities` and `debug_visualize`.
    _boundary_probs: Dict[Tuple[int, int], float] = field(default_factory=dict, init=False)

    # Node type encoding (matches graph_msg_utils)
    # Maps the type names of a networkx local graph (empty string, `free_space`, `frontier`) to the
    # codes 0, 1, 2. Read only by `tensor_merge_local_nodes`.
    _NODE_TYPE_ENCODE: Dict[str, int] = field(default_factory=lambda: {"": 0, "free_space": 1, "frontier": 2}, init=False, repr=False)

    def __post_init__(self):
        """Why: Creates the empty graph and the bookkeeping that is not a dataclass field, right after
        the generated constructor has stored the settings.

        What: Creates the eight node, edge and pool tensors with zero rows, on CUDA when it is
        available and on the CPU otherwise. It also sets `_banned_edge_keys` (keys of edges that
        must not come back), `_prune_counter`, `_edges_dirty` (the edges or the pool changed since
        the last selection), the diagnostics `last_select_rounds` and `last_merge_stats`, and the
        empty state of the remembered occupancy map (`_ext_map` None, `_ext_center`,
        `_ext_resolution`, `_ext_shape`).
        """
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._global_pos = torch.empty((0, 3), dtype=torch.float32, device=device)
        self._global_ids = torch.empty((0,), dtype=torch.long, device=device)
        self._global_node_types = torch.empty((0,), dtype=torch.int32, device=device)
        self._global_keypose = torch.empty((0,), dtype=torch.bool, device=device)
        self._global_edge_ids = torch.empty((0, 2), dtype=torch.long, device=device)
        self._global_edge_weights = torch.empty((0,), dtype=torch.float32, device=device)
        self._cand_edge_ids = torch.empty((0, 2), dtype=torch.long, device=device)
        self._cand_edge_weights = torch.empty((0,), dtype=torch.float32, device=device)
        self._banned_edge_keys = torch.empty((0,), dtype=torch.long, device=device)   # remove_edges(ban=True): kept out
        self._prune_counter = 0
        self._edges_dirty = False        # pool / active set changed since the last selection (selection is a fixed point)
        self.last_select_rounds = 0      # rounds of the last greedy selection (diagnostic)
        self.last_merge_stats: dict = {}   # candidates / collision_rejected / pooled_new of the last merge
        # Extended sliding-window occupancy map (populated on first add_local_graph call)
        self._ext_map = None              # (ext_H, ext_W) uint8 CUDA: 0=blocked, 128=unobserved, 255=free
        self._ext_center = (0.0, 0.0)    # world coords of ext_map centre
        self._ext_resolution = 0.04
        self._ext_shape = (0, 0)         # (ext_H, ext_W)

    def _occ_origin(self):
        """Why: Gives `batch_collision_check` the reference corner of `occ_grid` for its fallback path,
        the one used while no remembered map exists.

        What: Returns `occ_center` x plus half the grid's width in metres and `occ_center` y minus
        half its height: the grid's largest x and smallest y, because the stored grid's columns run
        against world x and its rows along world y. Returns (0, 0) when `occ_grid` is None.

        Returns:
            ox: World x in metres of the outer edge of column 0 of the stored grid, its largest x.
            oy: World y in metres of the outer edge of row 0 of the stored grid, its smallest y.
        """
        if self.occ_grid is None:
            return (0.0, 0.0)
        
        h, w = self.occ_grid.shape
        ox = self.occ_center[0] + (w * self.occ_resolution) / 2.0
        oy = self.occ_center[1] - (h * self.occ_resolution) / 2.0
        return (ox, oy)        

    # ------------------------------------------------------------------
    # Primitive graph mutation API
    # All node/edge mutations should go through these methods so that
    # the parallel-array invariant is maintained in one place.
    # ------------------------------------------------------------------

    def _id_to_mask(self, node_ids: torch.Tensor) -> torch.Tensor:
        """Return a boolean mask over ``_global_ids`` for the requested IDs.
        NOTE: If node_ids has Node IDs which do not exist in _global_ids then they would just be discarded. 
        torch.sum(lookup[self._global_ids.long()]) might not be equal to node_ids.shape[0]

        Args:
            node_ids: (K,) long tensor of node IDs to locate. **Auto-assigns the tensor to the GPU**

        Returns:
            (N,) bool tensor on **GPU** — True where ``_global_ids`` matches.

        Why: Turns a list of node IDs into a row mask over the node arrays, because an ID is not a
        row index. Used by `remove_nodes`, `NavigationGraphBuilder._update_frontiers_tare`,
        `TrajectoryLinker.step` and `GraphServer._add_edge`.

        What: Builds a boolean lookup table as long as the largest existing ID plus one, marks the
        requested IDs in it and reads it at `_global_ids`. IDs that do not exist are dropped without
        a message, so fewer rows can be True than IDs were asked for. It raises on an empty graph
        (maximum of an empty tensor), so callers check for that first. Nothing is changed.

        Args:
            node_ids: (K,) long tensor of node IDs on any device (moved to the graph's device);
                repeats are allowed.

        Returns:
            mask: (N,) bool on the graph's device, aligned with `_global_ids`: True where the node's
                ID is among `node_ids`.
        """
        device = self._global_pos.device
        node_ids = node_ids.to(device=device)
        # Size lookup only to _global_ids.max() — queried IDs beyond that can't match
        max_existing = self._global_ids.max() + 1
        lookup = torch.zeros(max_existing, dtype=torch.bool, device=device)
        lookup[node_ids[node_ids < max_existing].long()] = True
        return lookup[self._global_ids.long()]

    # ── Lookups ──

    # Class constant of `_edge_keys`: an undirected edge is identified by the single integer `min_id
    # * _KEY_SHIFT + max_id`, which is unique as long as node IDs stay below the constant.
    _KEY_SHIFT = 1 << 31   # edge key = min_id * 2^31 + max_id (node IDs stay below 2^31)

    @staticmethod
    def _edge_keys(pairs: torch.Tensor) -> torch.Tensor:
        """(K, 2) id pairs -> (K,) int64 direction-free keys.

        Why: Gives every undirected edge one integer, so that edge sets can be compared,
        de-duplicated and looked up with `torch.isin` and `torch.unique` whatever the order of the
        two endpoints.

        What: Returns `min(a, b) * _KEY_SHIFT + max(a, b)` for every row.

        Args:
            pairs: (K, 2) integer tensor of node ID pairs, on any device.

        Returns:
            keys: (K,) int64 on the same device: equal for (a, b) and (b, a), different for
                different pairs.
        """
        a, b = pairs[:, 0].long(), pairs[:, 1].long()
        return torch.minimum(a, b) * GlobalGraphGenerator._KEY_SHIFT + torch.maximum(a, b)

    def _id_index(self, ids: torch.Tensor) -> torch.Tensor:
        """Array index of each node ID, -1 where the ID does not exist.

        Why: The ID-to-row lookup behind the keypose tests and the endpoint check of `add_edges`.

        What: Builds a table from ID to row index sized by the largest existing ID and reads it at
        the requested IDs. Negative IDs, IDs above the largest existing one and removed IDs give -1;
        an empty graph or an empty query gives all -1. Nothing is changed.

        Args:
            ids: Long tensor of node IDs of any shape, on any device.

        Returns:
            index: Long tensor of the same shape on the graph's device: the row of each ID in the
                node arrays, -1 where the ID does not exist.
        """
        device = self._global_pos.device
        ids = ids.to(device).long()
        if self._global_ids.numel() == 0 or ids.numel() == 0:
            return torch.full(ids.shape, -1, dtype=torch.long, device=device)
        size = int(self._global_ids.max()) + 1          # sized by existing IDs only: queried IDs beyond can't match
        lut = torch.full((size,), -1, dtype=torch.long, device=device)
        lut[self._global_ids] = torch.arange(self._global_ids.numel(), device=device)
        out_of_range = (ids < 0) | (ids >= size)
        return lut[ids.clamp(0, size - 1)].masked_fill(out_of_range, -1)

    def _keypose_ids_mask(self, ids: torch.Tensor) -> torch.Tensor:
        """(K,) bool: the ID exists and is a keypose.

        Why: Tells which of the given IDs are keyposes; `remove_nodes` uses it to protect them and
        `_edge_keypose_flags` to classify edges.

        What: Looks up each ID with `_id_index` and reads `_global_keypose` at the rows found; an ID
        that does not exist gives False.

        Args:
            ids: Long tensor of node IDs of any shape.

        Returns:
            is_keypose: Bool tensor of the same shape: True where the ID exists and its node is a
                keypose.
        """
        idx = self._id_index(ids)
        out = torch.zeros(idx.shape, dtype=torch.bool, device=idx.device)
        ok = idx >= 0
        out[ok] = self._global_keypose[idx[ok]]
        return out

    def _edge_keypose_flags(self, pairs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """For (K, 2) id pairs: (any endpoint is a keypose, both endpoints are keyposes).

        Why: Classifies edges by their endpoints: an edge that touches a keypose is outside the
        degree cap and the pool, and an edge between two keyposes is permanent. Used by `add_edges`,
        `remove_edges`, `_capped_edges`, `_pool_add`, `_reselect_edges` and by
        `EdgeRepair._invalidate`.

        What: Returns two masks per pair, computed with `_keypose_ids_mask`. When there are no pairs
        or the graph has no keypose it returns two all-False masks without a lookup.

        Args:
            pairs: (K, 2) long tensor of node ID pairs.

        Returns:
            any_keypose: (K,) bool: at least one endpoint of the pair is a keypose.
            both_keypose: (K,) bool: both endpoints are keyposes.
        """
        if pairs.shape[0] == 0 or not bool(self._global_keypose.any()):
            z = torch.zeros(pairs.shape[0], dtype=torch.bool, device=pairs.device)
            return z, z
        k = self._keypose_ids_mask(pairs.reshape(-1)).view(-1, 2)
        return k.any(dim=1), k.all(dim=1)

    def is_keypose(self, node_ids: torch.Tensor) -> torch.Tensor:
        """(K,) bool per queried ID (False for unknown IDs).

        Why: Public form of `_keypose_ids_mask` for callers outside the class. Not called anywhere
        in the repository.

        What: Converts `node_ids` to a long tensor and returns `_keypose_ids_mask` of it.

        Args:
            node_ids: Node IDs as a tensor, list or array.

        Returns:
            is_keypose: (K,) bool: True where the ID exists and is a keypose, False for unknown IDs.
        """
        return self._keypose_ids_mask(torch.as_tensor(node_ids, dtype=torch.long))

    # ── Single-node operations ──

    def add_node(self, position: torch.Tensor, node_type: int = 1, keypose: bool = False) -> int:
        """Add one node and return its new ID.

        Args:
            position:  (3,) float32 tensor. Can be **CPU or GPU** (moved
                       automatically to match internal storage).
            node_type: 0=unknown, 1=free_space (default), 2=frontier.
            keypose:   mark the node as a robot keypose (see the class notes).

        Returns:
            int — the assigned node ID.  Internal tensors live on **GPU**.

        Why: Single-node form of `add_nodes`; `NavigationGraphBuilder.add_node` wraps it.

        What: Moves the position to the graph's device and calls `add_nodes` with one row.

        Args:
            position: (3,) float tensor: world x, y, z in metres, on the CPU or the GPU.
            node_type: Type code of the node: 0 unknown, 1 free space, 2 frontier.
            keypose: True marks the node as a robot keypose.

        Returns:
            node_id: The new node's ID as a Python int.
        """
        device = self._global_pos.device
        return int(self.add_nodes(
            position.to(device).view(1, 3),
            torch.tensor([node_type], dtype=torch.int32, device=device),
            keypose=keypose,
        )[0])

    def add_nodes(
        self,
        positions: torch.Tensor,
        node_types: torch.Tensor | None = None,
        keypose: bool | torch.Tensor = False,
    ) -> torch.Tensor:
        """Add multiple nodes and return their new IDs.

        Args:
            positions:  (K, 3) float32 tensor — world xyz.  Can be **CPU or
                        GPU** (moved automatically).
            node_types: (K,) int32 tensor — type per node.  Can be **CPU or
                        GPU**.  If ``None``, every node defaults to
                        ``1`` (free_space).
            keypose:    bool for all, or (K,) bool tensor — keypose flag per node.

        Returns:
            (K,) long tensor of newly assigned node IDs on **GPU**.

        Why: The primitive that creates nodes: everything outside the per-frame merge that adds a
        node goes through it (`KeyposeGraph.step` for keyposes, `TrajectoryLinker.step`,
        `GraphServer._add_node`, the builder's wrappers).

        What: Appends K rows to `_global_pos`, `_global_ids`, `_global_node_types` and
        `_global_keypose`, gives them the IDs from `_next_node_id` upwards and advances
        `_next_node_id` by K. It does not merge or look for duplicates: a node placed on top of an
        existing one stays a second node. No edge is created and the edge arrays are not touched.

        Args:
            positions: (K, 3) float tensor: world x, y, z in metres, on the CPU or the GPU; stored
                as float32.
            node_types: (K,) integer tensor of type codes (0 unknown, 1 free space, 2 frontier);
                `None` makes every node free space.
            keypose: One bool for all K nodes or a (K,) bool tensor: True marks keypose nodes.

        Returns:
            new_ids: (K,) long on the graph's device: the IDs given to the rows of `positions`, in
                order; empty when K is 0.
        """
        K = positions.shape[0]
        if K == 0:
            return torch.empty((0,), dtype=torch.long, device=self._global_pos.device)

        device = self._global_pos.device

        if node_types is None:
            node_types = torch.ones(K, dtype=torch.int32, device=device)
        if isinstance(keypose, torch.Tensor):
            kp = keypose.to(device=device, dtype=torch.bool).reshape(K)
        else:
            kp = torch.full((K,), bool(keypose), dtype=torch.bool, device=device)

        new_ids = torch.arange(
            self._next_node_id, self._next_node_id + K,
            dtype=torch.long, device=device,
        )

        self._global_pos = torch.cat([self._global_pos, positions.to(device=device, dtype=torch.float32)], dim=0)
        self._global_ids = torch.cat([self._global_ids, new_ids], dim=0)
        self._global_node_types = torch.cat(
            [self._global_node_types, node_types.to(device).int()], dim=0
        )
        self._global_keypose = torch.cat([self._global_keypose, kp], dim=0)
        self._next_node_id += K
        return new_ids

    def remove_node(self, node_id: int, force: bool = False) -> None:
        """Remove a single node and all its incident edges (keyposes only with ``force``).

        Args:
            node_id: integer ID of the node to remove.

        Operates entirely on **GPU** tensors.

        Why: Single-node form of `remove_nodes`; `NavigationGraphBuilder.remove_node` wraps it.

        What: Calls `remove_nodes` with a one-element tensor.

        Args:
            node_id: ID of the node to remove; an ID that does not exist removes nothing.
            force: True removes the node even when it is a keypose.
        """
        self.remove_nodes(
            torch.tensor([node_id], dtype=torch.long, device=self._global_pos.device), force=force
        )

    def remove_nodes(self, node_ids: torch.Tensor, force: bool = False) -> None:
        """Remove multiple nodes and every edge that references them.

        Args:
            node_ids: (K,) long tensor of node IDs to remove. Can be **CPU or
                      GPU** (moved automatically).
            force:    also remove keypose nodes (skipped silently otherwise).

        Operates entirely on **GPU** tensors.

        Why: The primitive that deletes nodes while keeping the node arrays parallel and the edge
        arrays free of IDs that no longer exist. `ExploreNode._delete_disconnected` deletes
        long-disconnected nodes with it, and `NavigationGraphBuilder.remove_nodes` wraps it.

        What: Drops keypose IDs from the request unless `force`, then filters `_global_pos`,
        `_global_ids`, `_global_node_types` and `_global_keypose` with the inverse of `_id_to_mask`.
        Every row of the active edges and of the candidate pool that names a removed ID is dropped
        too, and `_edges_dirty` is set. The IDs are gone for good, because `_next_node_id` does not
        go back. IDs that do not exist are ignored, and `_banned_edge_keys` is left as it is.

        Args:
            node_ids: (K,) long tensor of node IDs to remove, on the CPU or the GPU; an empty tensor
                returns at once.
            force: True also removes keypose nodes, which are skipped silently otherwise.
        """
        if node_ids.numel() == 0:
            return

        device = self._global_pos.device
        node_ids = node_ids.to(device).long().reshape(-1)
        if not force and bool(self._global_keypose.any()):
            node_ids = node_ids[~self._keypose_ids_mask(node_ids)]
            if node_ids.numel() == 0:
                return

        # ── Remove nodes ──
        if self._global_ids.numel() > 0:
            keep_mask = ~self._id_to_mask(node_ids)
            self._global_pos = self._global_pos[keep_mask]
            self._global_ids = self._global_ids[keep_mask]
            self._global_node_types = self._global_node_types[keep_mask]
            self._global_keypose = self._global_keypose[keep_mask]

        # ── Remove incident edges (active set and candidate pool) ──
        if self._global_edge_ids.shape[0] > 0:
            e = self._global_edge_ids
            edge_keep = ~(torch.isin(e[:, 0], node_ids) | torch.isin(e[:, 1], node_ids))
            self._global_edge_ids = self._global_edge_ids[edge_keep]
            self._global_edge_weights = self._global_edge_weights[edge_keep]
        if self._cand_edge_ids.shape[0] > 0:
            c = self._cand_edge_ids
            cand_keep = ~(torch.isin(c[:, 0], node_ids) | torch.isin(c[:, 1], node_ids))
            self._cand_edge_ids = self._cand_edge_ids[cand_keep]
            self._cand_edge_weights = self._cand_edge_weights[cand_keep]
        self._edges_dirty = True

    # ── Edge operations ──

    def add_edge(self, src_id: int, tgt_id: int, weight: float) -> None:
        """Add a single edge between two existing nodes.

        Args:
            src_id: source node ID.
            tgt_id: target node ID.
            weight: edge weight (e.g. Euclidean distance).

        Silently drops the edge if either endpoint does not exist.
        Operates on **GPU** tensors.

        Why: Single-edge form of `add_edges`; `NavigationGraphBuilder.add_edge` wraps it.

        What: Calls `add_edges` with one pair and one weight, so the same silent drops apply
        (missing endpoint, existing or banned edge, degree cap).

        Args:
            src_id: Node ID of one endpoint.
            tgt_id: Node ID of the other endpoint; the edge is undirected.
            weight: Edge weight, by convention the distance in metres between the two nodes.
        """
        device = self._global_edge_ids.device
        self.add_edges(
            torch.tensor([[src_id, tgt_id]], dtype=torch.long, device=device),
            torch.tensor([weight], dtype=torch.float32, device=device),
        )

    def add_edges(self, edge_pairs: torch.Tensor, weights: torch.Tensor) -> None:
        """Add multiple edges, dropping any that reference non-existent nodes.

        Args:
            edge_pairs: (K, 2) long tensor — ``[src_id, tgt_id]`` per row.
                        Can be **CPU or GPU** (moved automatically).
            weights:    (K,) float32 tensor — one weight per edge.
                        Can be **CPU or GPU** (moved automatically).

        Edges that already exist, and edges banned by ``remove_edges(..., ban=True)``, are dropped. Edges between
        sampled nodes must keep both endpoints within ``max_connections`` (counted over sampled-sampled edges, all
        new edges of the batch at once); edges touching a keypose skip that check. Accepted sampled-sampled edges
        also enter the candidate pool.

        Internal tensors are updated on **GPU**.

        Why: The primitive that adds edges from outside the per-frame merge: `EdgeRepair._add`
        (re-tested missing edges), `KeyposeGraph` (driven edges and keypose links),
        `TrajectoryLinker.step`, `GraphServer._add_edge` and the builder's wrappers.

        What: Drops pairs with an endpoint that does not exist, pairs that are already active (in
        either order) and pairs banned by `remove_edges(ban=True)`. For pairs between two sampled
        nodes it counts each node's degree over the active sampled edges plus all new pairs at once
        and keeps a pair only if both endpoints end up with at most `max_connections` edges, so when
        a batch overfills a node every new edge at that node is dropped; pairs that touch a keypose
        skip this check. The survivors are appended to `_global_edge_ids` and
        `_global_edge_weights`, the sampled ones also enter the candidate pool, and `_edges_dirty`
        is set. Nothing is reported about dropped pairs.

        Args:
            edge_pairs: (K, 2) long tensor of node ID pairs, on the CPU or the GPU; undirected.
            weights: (K,) float tensor, one weight per pair (distance in metres by convention);
                stored as float32.
        """
        if edge_pairs.shape[0] == 0 or self._global_ids.numel() == 0:
            return

        device = self._global_edge_ids.device
        edge_pairs = edge_pairs.to(device).long()
        weights = weights.to(device=device, dtype=torch.float32)

        valid = (self._id_index(edge_pairs.reshape(-1)).view(-1, 2) >= 0).all(dim=1)
        if not valid.any():
            return

        new_pairs = edge_pairs[valid]
        new_weights = weights[valid]

        # ── Dedup: drop edges that already exist (or are banned) ──
        new_keys = self._edge_keys(new_pairs)
        drop = torch.zeros_like(new_keys, dtype=torch.bool)
        if self._global_edge_ids.shape[0] > 0:
            drop |= torch.isin(new_keys, self._edge_keys(self._global_edge_ids))
        if self._banned_edge_keys.numel() > 0:
            drop |= torch.isin(new_keys, self._banned_edge_keys)
        new_pairs, new_weights = new_pairs[~drop], new_weights[~drop]

        if new_pairs.shape[0] == 0:
            return

        # ── Degree check: drop sampled-sampled edges that would exceed max_connections ──
        # NOTE: degree is computed assuming all new edges are added at once, so mutual contention is not resolved greedily.
        any_kp, _ = self._edge_keypose_flags(new_pairs)
        capped = ~any_kp
        if bool(capped.any()):
            deg_pairs = torch.cat([self._capped_edges(), new_pairs[capped]], dim=0)
            all_nodes = deg_pairs.reshape(-1)
            degree = torch.zeros(int(max(int(all_nodes.max()), int(new_pairs.max()))) + 1, dtype=torch.long, device=device)
            degree.index_add_(0, all_nodes, torch.ones_like(all_nodes))
            under_limit = (degree[new_pairs[:, 0]] <= self.max_connections) & (degree[new_pairs[:, 1]] <= self.max_connections)
            ok = any_kp | under_limit
        else:
            ok = any_kp
        new_pairs, new_weights, capped = new_pairs[ok], new_weights[ok], capped[ok]

        if new_pairs.shape[0] > 0:
            self._global_edge_ids = torch.cat([self._global_edge_ids, new_pairs], dim=0)
            self._global_edge_weights = torch.cat([self._global_edge_weights, new_weights], dim=0)
            self._pool_add(new_pairs[capped], new_weights[capped])
            self._edges_dirty = True

    def remove_edges(self, edge_pairs: torch.Tensor, force: bool = False, ban: bool = False) -> None:
        """Remove edges matching the given ``(src, tgt)`` pairs (order-independent).

        Args:
            edge_pairs: (K, 2) long tensor of edges to remove.  Can be **CPU
                        or GPU** (moved automatically).  Direction is ignored
                        — ``(a, b)`` matches ``(b, a)``.
            force:      also remove permanent (keypose-keypose) edges, skipped otherwise.
            ban:        keep the pairs out for good: neither the merge nor add_edges proposes them again.

        The pairs leave the candidate pool too, so the degree selection does not bring them back.
        Operates on **GPU** tensors.

        Why: The primitive that deletes edges, with an option to keep them out for good.
        `EdgeRepair.block` uses the ban for an edge the vehicle failed to drive, and
        `NavigationGraphBuilder.remove_edges` wraps the plain form.

        What: Matches pairs in either order by their keys and removes them from the active edges and
        from the candidate pool, so the degree selection cannot bring them back; `_edges_dirty` is
        set. Edges between two keyposes are skipped unless `force`. With `ban` the keys are also
        added to `_banned_edge_keys`, even for pairs that are not edges now, and from then on
        neither the merge nor `add_edges` accepts them; nothing in the class ever lifts a ban.

        Args:
            edge_pairs: (K, 2) long tensor of node ID pairs, on the CPU or the GPU; the order inside
                a pair does not matter.
            force: True also removes edges between two keyposes, which are permanent otherwise.
            ban: True records the pairs as banned so that they are never added again.
        """
        if edge_pairs.shape[0] == 0:
            return

        device = self._global_edge_ids.device
        edge_pairs = edge_pairs.to(device).long()
        if not force:
            _, both_kp = self._edge_keypose_flags(edge_pairs)
            edge_pairs = edge_pairs[~both_kp]
            if edge_pairs.shape[0] == 0:
                return
        keys = self._edge_keys(edge_pairs)
        if ban:
            self._banned_edge_keys = torch.unique(torch.cat([self._banned_edge_keys, keys]))

        if self._global_edge_ids.shape[0] > 0:
            keep = ~torch.isin(self._edge_keys(self._global_edge_ids), keys)
            self._global_edge_ids = self._global_edge_ids[keep]
            self._global_edge_weights = self._global_edge_weights[keep]
        if self._cand_edge_ids.shape[0] > 0:
            keep = ~torch.isin(self._edge_keys(self._cand_edge_ids), keys)
            self._cand_edge_ids = self._cand_edge_ids[keep]
            self._cand_edge_weights = self._cand_edge_weights[keep]
        self._edges_dirty = True

    # ── Degree-capped edge selection ──

    def _capped_edges(self) -> torch.Tensor:
        """Active edges that count toward the degree cap: both endpoints sampled (not keyposes), no self loops.

        Why: Gives `add_edges` the edges that count towards a node's degree.

        What: Returns the active edges that have no keypose endpoint and two different endpoints.

        Returns:
            edges: (M, 2) long: the rows of `_global_edge_ids` between two sampled nodes, self loops
                left out.
        """
        e = self._global_edge_ids
        if e.shape[0] == 0:
            return e
        any_kp, _ = self._edge_keypose_flags(e)
        return e[~any_kp & (e[:, 0] != e[:, 1])]

    def _pool_add(self, pairs: torch.Tensor, weights: torch.Tensor) -> None:
        """Insert sampled-sampled edges into the candidate pool (one entry per id pair, smallest weight,
        first-insertion order). Keypose edges and self loops are not pooled.

        Why: Records valid edges between sampled nodes in the candidate pool, the set the
        degree-capped selection chooses from. Called by `_connect_local_nodes` for pairs that passed
        the collision check, by `add_edges` and by `_reselect_edges`.

        What: Leaves out pairs that touch a keypose and self loops, then merges the rest into
        `_cand_edge_ids` and `_cand_edge_weights` with one entry per ID pair: a pair keeps its first
        position and takes the smallest weight seen. Sets `_edges_dirty` when the pool grew or a
        stored weight changed. It does not look at the bans: its callers filter those.

        Args:
            pairs: (K, 2) long tensor of node ID pairs.
            weights: (K,) float tensor, one weight per pair.
        """
        if pairs.shape[0] == 0:
            return
        device = self._global_edge_ids.device
        pairs, weights = pairs.to(device).long(), weights.to(device=device, dtype=torch.float32)
        any_kp, _ = self._edge_keypose_flags(pairs)
        keep = ~any_kp & (pairs[:, 0] != pairs[:, 1])
        pairs, weights = pairs[keep], weights[keep]
        if pairs.shape[0] == 0:
            return
        all_pairs = torch.cat([self._cand_edge_ids, pairs], dim=0)
        all_w = torch.cat([self._cand_edge_weights, weights], dim=0)
        uniq, inv = torch.unique(self._edge_keys(all_pairs), return_inverse=True)
        n = all_pairs.shape[0]
        first = torch.full((uniq.numel(),), n, dtype=torch.long, device=device)
        first.scatter_reduce_(0, inv, torch.arange(n, device=device), reduce="amin")     # deterministic (integer min)
        w = torch.full((uniq.numel(),), float("inf"), dtype=torch.float32, device=device)
        w.scatter_reduce_(0, inv, all_w, reduce="amin")                                   # deterministic (exact min)
        order = torch.argsort(first)
        n_old = self._cand_edge_ids.shape[0]
        new_w = w[order]
        if order.numel() != n_old or not torch.equal(new_w[:n_old], self._cand_edge_weights):
            self._edges_dirty = True
        self._cand_edge_ids = all_pairs[first[order]]
        self._cand_edge_weights = new_w

    def _greedy_select(self, pairs: torch.Tensor, weights: torch.Tensor, cap: torch.Tensor) -> torch.Tensor:
        """Greedy degree-capped edge selection, exactly as the sequential rule

            for e in sorted(edges, key=(weight, min id, max id)):
                if cap_left[u] > 0 and cap_left[v] > 0: accept e; cap_left[u] -= 1; cap_left[v] -= 1

        but vectorised in rounds: an undecided edge is accepted as soon as, at both endpoints, fewer undecided edges
        rank before it than the endpoint has capacity left (the sequential scan must accept it then, whatever happens
        to those), and rejected as soon as an endpoint has none left. The lightest undecided edge is always decided,
        so the loop ends; in practice it takes a handful of rounds (``last_select_rounds``).

        Args:
            pairs:   (K, 2) node-id pairs, no self loops, unique keys.
            weights: (K,) float.
            cap:     (K, 2) long — capacity left at each endpoint before any of these edges.

        Returns:
            (K,) bool — accepted.

        Why: Chooses which edges stay active under the degree cap, with the same result as a
        sequential scan in order of weight but computed with tensor operations. Called by
        `_reselect_edges`; `tests/test_keyposes_and_churn.py` compares it with the sequential
        reference.

        What: Ranks the edges by (weight, smaller ID, larger ID), which is a total order. In each
        round an undecided edge is accepted when, at both endpoints, fewer undecided edges rank
        before it than the node has free slots, and rejected when one endpoint has no free slot
        left; accepted edges then use up one slot at each endpoint. Rounds repeat until every edge
        is decided, and their number is stored in `last_select_rounds`. The result depends only on
        the set of edges, not on their order in the arrays.

        Args:
            pairs: (K, 2) long tensor of node ID pairs without self loops and without repeated
                pairs.
            weights: (K,) float tensor of edge weights; lighter edges are chosen first.
            cap: (K, 2) long: free slots at each endpoint before any of these edges is accepted; a
                node that appears with different values gets the largest.

        Returns:
            accepted: (K,) bool on the device of `pairs`: True for the edges that are kept.
        """
        K = pairs.shape[0]
        device = pairs.device
        if K == 0:
            self.last_select_rounds = 0
            return torch.zeros(0, dtype=torch.bool, device=device)
        keys = self._edge_keys(pairs)
        order = torch.argsort(keys)
        order = order[torch.argsort(weights[order], stable=True)]           # by weight, ties by key: a total order
        rank = torch.empty(K, dtype=torch.long, device=device)
        rank[order] = torch.arange(K, device=device)

        nodes, inv = torch.unique(pairs.reshape(-1), return_inverse=True)    # (U,), (2K,)
        cap_left = torch.zeros(nodes.numel(), dtype=torch.long, device=device)
        cap_left.scatter_reduce_(0, inv, cap.reshape(-1).long(), reduce="amax", include_self=False)
        ent_node = inv                                                       # entry j = (edge j // 2, endpoint)
        ent_edge = torch.arange(K, device=device).repeat_interleave(2)
        so = torch.argsort(ent_node * K + rank[ent_edge])                    # by (node, edge rank): unique int keys
        s_node, s_edge = ent_node[so], ent_edge[so]
        pos = torch.arange(2 * K, device=device)
        first = torch.ones(2 * K, dtype=torch.bool, device=device)
        first[1:] = s_node[1:] != s_node[:-1]
        grp_start = torch.cummax(torch.where(first, pos, torch.zeros_like(pos)), dim=0).values

        undecided = torch.ones(K, dtype=torch.bool, device=device)
        accepted = torch.zeros(K, dtype=torch.bool, device=device)
        rounds = 0
        while True:
            rounds += 1
            und = undecided[s_edge].long()
            excl = torch.cumsum(und, 0) - und                                # undecided entries before, whole array
            before = excl - excl[grp_start]                                  # ... within this node's group
            c = cap_left[s_node]
            ok_ent = before < c
            dead_ent = c <= 0
            n_ok = torch.zeros(K, dtype=torch.long, device=device).index_add_(0, s_edge, ok_ent.long())
            n_dead = torch.zeros(K, dtype=torch.long, device=device).index_add_(0, s_edge, dead_ent.long())
            acc_now = undecided & (n_ok == 2)
            rej_now = undecided & (n_dead > 0) & ~acc_now
            accepted |= acc_now
            undecided &= ~(acc_now | rej_now)
            used = torch.zeros(nodes.numel(), dtype=torch.long, device=device)
            used.index_add_(0, inv, acc_now.repeat_interleave(2).long())
            cap_left -= used
            if not bool(undecided.any()) or rounds > K:
                break
        self.last_select_rounds = rounds
        return accepted

    @staticmethod
    def _first_occurrence(keys: torch.Tensor) -> torch.Tensor:
        """(K,) bool: True at the first position of every distinct key (deterministic).

        Why: Keeps one row per edge key in a way that gives the same result on every run; used by
        `_connect_local_nodes`, `_reselect_edges` and `_dedup_edges`.

        What: For each distinct value it finds the smallest position holding it with an integer
        scatter-min and marks that position.

        Args:
            keys: (K,) integer tensor, for example edge keys from `_edge_keys`.

        Returns:
            first: (K,) bool: True at the first position of every distinct value.
        """
        if keys.numel() == 0:
            return torch.zeros(0, dtype=torch.bool, device=keys.device)
        uniq, inv = torch.unique(keys, return_inverse=True)
        pos = torch.arange(keys.numel(), device=keys.device)
        first = torch.full((uniq.numel(),), keys.numel(), dtype=torch.long, device=keys.device)
        first.scatter_reduce_(0, inv, pos, reduce="amin")
        return first[inv] == pos

    def _reselect_edges(self) -> None:
        """Active edges := keypose edges + the greedy degree-capped selection over the candidate pool.

        Kept edges stay in their array order, newly selected ones are appended in pool order. Sampled-sampled edges
        that are active but not pooled (none, unless a caller wrote the tensors directly) are pooled first.

        Why: Enforces the degree cap by rebuilding the active edge set from the candidate pool.
        Called only by `_prune_redundant_edges`, on prune frames.

        What: First pools any active edge between sampled nodes that is not in the pool yet. Then it
        runs `_greedy_select` over the whole pool with `max_connections` free slots per node. The
        new `_global_edge_ids` and `_global_edge_weights` are the active edges that touch a keypose
        or were selected, in their old order and without repeated pairs, followed by the selected
        pool edges that were not active. Finally it clears `_edges_dirty`.
        """
        device = self._global_edge_ids.device
        e = self._global_edge_ids
        any_kp, _ = self._edge_keypose_flags(e)
        if e.shape[0] > 0:
            loose = ~any_kp & (e[:, 0] != e[:, 1])
            if self._cand_edge_ids.shape[0] > 0:
                loose &= ~torch.isin(self._edge_keys(e), self._edge_keys(self._cand_edge_ids))
            if bool(loose.any()):
                self._pool_add(e[loose], self._global_edge_weights[loose])
        c, cw = self._cand_edge_ids, self._cand_edge_weights
        cap = torch.full((c.shape[0], 2), int(self.max_connections), dtype=torch.long, device=device)
        sel = self._greedy_select(c, cw, cap)
        sel_keys = self._edge_keys(c[sel])
        if e.shape[0] > 0:
            ek = self._edge_keys(e)
            keep = (any_kp | torch.isin(ek, sel_keys)) & self._first_occurrence(ek)
            new = sel & ~torch.isin(self._edge_keys(c), ek)
        else:
            keep = torch.zeros(0, dtype=torch.bool, device=device)
            new = sel
        self._global_edge_ids = torch.cat([e[keep], c[new]], dim=0)
        self._global_edge_weights = torch.cat([self._global_edge_weights[keep], cw[new]], dim=0)
        self._edges_dirty = False

    def return_closest_node_ids(self, query_node_positions: torch.Tensor, max_distance_graph: float = 10.0) -> torch.Tensor:
        """
        Returns the node_ids in self._global_ids which are closest to the position given in query_node_positions.

        Args:
            query_node_positions: (N, 3) float32 tensor stored as [x, y, z] can be **CPU or GPU**.
            max_distance_graph: If a query's nearest node is at least this far (meters),
                the returned ID for that query is -1.

        Returns:
            closest_node_ids: (N,) long tensor; entry is -1 when no node is within
                max_distance_graph.

        Note:
            torch.cdist produces an (N, M) float32 matrix (M = num global nodes).
            For large N this can exhaust VRAM, so the query is chunked based on
            available CUDA memory (1 GB safety buffer, capped at 8 GB budget).

        Why: Nearest-node lookup for world positions. `TrajectoryLinker.step` and
        `GraphServer._node_at` find the node under the robot with it, `ExploreNode._stall_check` the
        node at a path point and `NavigationGraphNode.map_callback` the node to mark as visited.

        What: Computes the 3-D distance from every query to every node with `torch.cdist` (all
        nodes, keyposes included), in chunks sized from the free CUDA memory, and takes the ID of
        the nearest node. A query whose nearest node is at `max_distance_graph` or farther gets -1.
        When the graph has no nodes or the query is empty it returns a tensor with zero elements,
        not one -1 per query. Nothing is changed.

        Args:
            query_node_positions: (Q, 3) float tensor of world x, y, z in metres, on the CPU or the
                GPU. The distance is 3-D, so the z given matters; the four callers named above pass
                z = 0.
            max_distance_graph: Metres: a nearest node at this distance or farther counts as no
                match.

        Returns:
            closest_ids: (Q,) long on the graph's device: ID of the nearest node per query, -1 for
                no match; shape (0,) when the graph or the query is empty.
        """
        device = self._global_pos.device

        if self._global_pos.shape[0] == 0:
            return torch.zeros((0,), dtype=torch.long, device=device)
        if query_node_positions.shape[0] == 0:
            return torch.zeros((0,), dtype=torch.long, device=device)

        query_node_positions = query_node_positions.to(device)
        N = query_node_positions.shape[0]
        M = self._global_pos.shape[0]
        bytes_per_row = M * 4  # cdist output is float32

        if device.type == "cuda":
            free_bytes, _ = torch.cuda.mem_get_info(device)
            budget_bytes = max(0, free_bytes - 1 * 1024**3)   # leave 1 GB headroom
            budget_bytes = min(budget_bytes, 8 * 1024**3)     # hard cap at 8 GB
        else:
            budget_bytes = 8 * 1024**3
        chunk_size = max(1, budget_bytes // bytes_per_row)

        if N <= chunk_size:
            dists = torch.cdist(query_node_positions, self._global_pos)  # (N, M)
            min_dist, index = torch.min(dists, dim=1)
        else:
            min_dist_parts, index_parts = [], []
            for start in range(0, N, chunk_size):
                chunk = query_node_positions[start:start + chunk_size]
                d = torch.cdist(chunk, self._global_pos)                 # (chunk, M)
                md, idx = torch.min(d, dim=1)
                min_dist_parts.append(md)
                index_parts.append(idx)
            min_dist = torch.cat(min_dist_parts)
            index = torch.cat(index_parts)

        far_off_points = min_dist >= max_distance_graph
        closest_ids = self._global_ids[index]
        closest_ids[far_off_points] = -1
        return closest_ids

    def edge_valid_kernel(self, width, height):
        """
        CuPy ElementWiseKernel to check if the line segment (edge) between
        two points [x0, y0] and [x1, y1] is valid (i.e., contains no obstacles).
        Uses Bresenham's line algorithm for efficient grid traversal.

        Why: Builds the GPU kernel that tests many straight edges against an occupancy map in one
        call. `batch_collision_check` is its only caller; `nav_graph/batch/lines.py` names it as the
        model for the batched line kernel.

        What: Returns a CuPy `ElementwiseKernel` with the map's width and height written into its
        source. For edge i the kernel walks the Bresenham line between the two cells, both end cells
        included, and writes `valid[i]` = 0 as soon as a cell inside the map holds 0, otherwise 1.
        Cells outside the map are skipped, so they never block an edge. A new kernel object is built
        at every call.

        Args:
            width: Number of columns of the map the kernel will run on; a cell is read at `y * width
                + x`.
            height: Number of rows of that map.

        Returns:
            kernel: CuPy kernel called as `kernel(edges, map, valid, size=K)`: `edges` flat int32
                `[x0, y0, x1, y1]` per edge in cells (x column, y row), `map` flat uint8 in
                row-major order with non-zero = passable, `valid` uint8 output of length K.
        """
        _edge_valid_kernel = cp.ElementwiseKernel(
            in_params="raw int32 edges, raw uint8 map",
            out_params="raw U valid",
            preamble=string.Template(
                """
                __device__ int get_map_idx(int x, int y) {
                    // The map is flat: (y + x * height). Assuming (x,y) are in (width, height) format
                    // but the kernel uses x for width index and y for height index.
                    // Assuming row-major storage: idx = y * width + x
                    // Or column-major (often for grid maps in robotics): idx = x * height + y
                    // Let's stick to the common: idx = y * width + x for (row, col) = (y, x)
                    return y * ${width} + x;
                }
                __device__ bool is_inside_map(int x, int y) {
                    return (x >= 0 && y >= 0 && x<${width} && y<${height});
                }
                """
            ).substitute(width=width, height=height),
            operation=string.Template(
                """
                // Input: edges[i * 4 + 0, 1, 2, 3] = [x0, y0, x1, y1]
                // Input: map[y * width + x] = 1 (clear/free) or 0 (occupied)
                // Output: valid[i] = 1 (valid/clear) or 0 (invalid/obstacle)
                int x0 = edges[i * 4 + 0];
                int y0 = edges[i * 4 + 1];
                int x1 = edges[i * 4 + 2];
                int y1 = edges[i * 4 + 3];
                // Bresenham's algorithm setup
                int dx = abs(x1 - x0);
                int sx = x0 < x1 ? 1 : -1;
                int dy = -abs(y1 - y0);
                int sy = y0 < y1 ? 1 : -1;
                int error = dx + dy;
                bool is_clear = true;
                // Iterate over all cells along line
                while (1){
                    // 1. Check if the current cell (x0, y0) is inside and clear
                    if (is_inside_map(x0, y0)){
                        int idx = get_map_idx(x0, y0);
                        // map is 1=free, 0=occupied. We check if it is NOT free (i.e., occupied)
                        if (!map[idx]){
                            is_clear = false;
                            break;
                        }
                    }
                    // 2. Termination condition
                    if (x0 == x1 && y0 == y1){
                        break;
                    }
                    // 3. Compute next grid cell index in line (Bresenham step)
                    int e2 = 2 * error;
                    if (e2 >= dy){ // x-step
                        if(x0 == x1) break; // Re-check termination
                        error += dy;
                        x0 += sx;
                    }
                    if (e2 <= dx){ // y-step
                        if (y0 == y1) break; // Re-check termination
                        error += dx;
                        y0 += sy;
                    }
                }
                // Mark the validity
                valid[i] = is_clear ? 1 : 0;
                """
            ).substitute(height=height, width=width),
            name="edge_valid_kernel",
        )
        return _edge_valid_kernel

    def batch_collision_check(self, p1_xy, p2_xy, p1_ids, p2_ids):
        """Check collision for each (p1, p2) edge against the extended occupancy map.

        Uses the extended sliding-window map (_ext_map) when available, falling back
        to the raw local occ_grid otherwise.  Out-of-bounds cells are treated as
        unobserved (passable) by the Bresenham kernel's is_inside_map guard.

        Edge coordinates are int32 — fixes the silent uint8 overflow for maps wider/
        taller than 255 pixels.

        Why: Decides for a batch of proposed edges whether the straight line between the endpoints
        crosses a blocked cell. `_connect_local_nodes` calls it for the merge's candidates and
        `KeyposeGraph._connect` for the links from a new keypose to nearby nodes.

        What: Uses the remembered map `_ext_map`, in which every cell that is not 0 is passable, so
        unobserved cells do not block; while that map does not exist it falls back to `occ_grid`
        (only 255 passable) or, with no map at all, returns all True. World points become cells with
        `column = (ox - x) / res` and `row = (y - oy) / res`, where `ox` is the map's largest x and
        `oy` its smallest y, truncated to int32. The cell pairs go to the kernel of
        `edge_valid_kernel`, which is the library's one sanctioned hop from torch to CuPy, and the
        result returns through DLPack. The graph is not changed.

        Args:
            p1_xy: (K, 2) or (K, 3) float tensor: world position in metres of the first endpoint of
                each edge; only columns 0 (x) and 1 (y) are read.
            p2_xy: Tensor of the same form for the second endpoint of each edge.
            p1_ids: Node IDs of the first endpoints. Not used by the function.
            p2_ids: Node IDs of the second endpoints. Not used by the function.

        Returns:
            valid: (K,) bool tensor on the GPU: True where no cell on the line inside the map is
                blocked.
        """
        device = p1_xy.device

        # ── Select map source ──
        if self._ext_map is not None:
            ext_H, ext_W = self._ext_shape
            cx, cy = self._ext_center
            res = self._ext_resolution
            ox = cx + (ext_W * res) / 2.0
            oy = cy - (ext_H * res) / 2.0
            H, W = ext_H, ext_W
            # Passable = not blocked (free=255 or unobserved=128); blocked=0
            grid_bin = (self._ext_map != 0).to(dtype=torch.uint8).flatten().contiguous()
            grid_cp = cp.asarray(grid_bin)
        elif self.occ_grid is not None:
            H, W = self.occ_grid.shape
            ox, oy = self._occ_origin()
            res = self.occ_resolution
            grid_cp = cp.asarray((self.occ_grid == 255).astype(np.uint8).flatten())
        else:
            return torch.ones(len(p1_xy), dtype=torch.bool, device=device)

        # ── World → grid (int32, no overflow) ──
        ox_t = torch.tensor(ox, dtype=torch.float32, device=device)
        oy_t = torch.tensor(oy, dtype=torch.float32, device=device)
        res_t = torch.tensor(res, dtype=torch.float32, device=device)

        gx0 = ((-p1_xy[:, 0] + ox_t) / res_t).to(torch.int32)
        gy0 = ((+p1_xy[:, 1] - oy_t) / res_t).to(torch.int32)
        gx1 = ((-p2_xy[:, 0] + ox_t) / res_t).to(torch.int32)
        gy1 = ((+p2_xy[:, 1] - oy_t) / res_t).to(torch.int32)

        edges_cp = cp.asarray(torch.stack([gx0, gy0, gx1, gy1], dim=1).contiguous())

        # ── Run Bresenham kernel ──
        valid_cp = cp.zeros(len(edges_cp), dtype=cp.uint8)
        self.edge_valid_kernel(W, H)(edges_cp, grid_cp, valid_cp, size=len(edges_cp))

        # DLPack keeps the buffer on the device instead of copying it to the CPU and straight back
        # for every collision check of every frame (measured 0.05-0.11 ms saved per call). It is
        # behind a flag because the cupy->torch hop is the one place where the two allocators meet
        # and a lifetime bug there surfaces as a stall inside the driver, not as an exception.
        if os.environ.get("NG_DLPACK", "1") == "1":
            return torch.from_dlpack(valid_cp).to(torch.bool)
        return torch.from_numpy(cp.asnumpy(valid_cp).astype(np.bool_)).to(device)
    
    def quantize(world_xy, resolution=0.04):
        """
        Convert world coordinates to quantized grid cell key.

        Why: Purpose unclear from the code: a helper that turns a world position into integer cell
        indices for a given cell size. Not called anywhere in the repository.

        What: Floor-divides x and y by `resolution` and returns the two integers. It is defined
        inside the class without `self` and without `@staticmethod`, so it works only when called on
        the class itself; called on an instance, the instance arrives as `world_xy` and the call
        fails.

        Args:
            world_xy: World (x, y) in metres as any indexable pair.
            resolution: Cell size in metres.

        Returns:
            xq: Integer cell index along x: floor of x / `resolution`.
            yq: Integer cell index along y: floor of y / `resolution`.
        """
        xq = int(world_xy[0] // resolution)
        yq = int(world_xy[1] // resolution)
        return (xq, yq)



    def add_local_graph(self, local_graph: nx.Graph, occ_center_x, occ_center_y, occ_grid, resolution) -> None:
        """Merge a local graph (networkx) into the persistent global graph. Same rules as ``add_local_graph_gpu``.

        Why: Older entry point of the per-frame merge that takes the local graph as a networkx
        graph, the output format of the CPU waypoint generators. Not called anywhere in the
        repository; `add_local_graph_gpu` is the one in use.

        What: Same steps as `add_local_graph_gpu`: rotates the map by 180 degrees, stores it in
        `occ_grid` with `occ_center` and `occ_resolution`, updates the remembered map through its
        binary path, checks `retention_factor`, merges the nodes with `tensor_merge_local_nodes`,
        stores the returned next ID in `_next_node_id` and calls `_connect_local_nodes`. Only the
        nodes of the networkx graph are read; its edges are ignored.

        Args:
            local_graph: networkx graph whose nodes carry `world` (x, y, z in metres) and optionally
                `node_type` (a type name).
            occ_center_x: World x in metres of the centre of the local map.
            occ_center_y: World y in metres of the centre of the local map.
            occ_grid: (H, W) NumPy map of the current window, 255 = free and 0 = blocked or unknown,
                in the orientation described for `add_local_graph_gpu`.
            resolution: Cell size of the map in metres.
        """

        ## TODO: NEED GENERAL RULE ON HOW TO INPUT OCCUPANCY GRID MAP. THE CODE BELOW IS DUE TO OUR ELEVATION MAPPING OUTPUT.
        occ_grid = np.rot90(occ_grid, 2)  # To account for the occ grid convention as per GridMap

        self.occ_center = (occ_center_x, occ_center_y)
        self.occ_grid = occ_grid
        self.occ_resolution = resolution
        self._update_extended_map(occ_grid, occ_center_x, occ_center_y, resolution)

        if not 0.0 <= self.retention_factor <= 1.0:
            raise ValueError("retention_factor must be between 0 and 1")

        device = self._global_pos.device

        ## NOTE: local_ids: [old(self._next_node_id) : old(self._next_node_id) + number of nodes added]
        local_ids, local_pos, self._next_node_id = self.tensor_merge_local_nodes(
            local_graph,
            self._global_pos,
            self._global_ids,
            self._next_node_id,
            self.merge_distance,
            device=device
        )
        self._connect_local_nodes(local_ids, local_pos)

    def add_local_graph_gpu(
        self,
        local_pos: torch.Tensor,           # (N, 3) float32 CUDA — world XYZ
        local_node_types: torch.Tensor,    # (N,)   int32  CUDA — 1=free_space
        occ_center_x: float,
        occ_center_y: float,
        occ_grid,                          # numpy occupancy grid (binary: 255=free, 0=blocked)
        resolution: float,
        occ_grid_int8: np.ndarray = None,  # optional int8 grid (-1/0/100) for 3-state ext map
    ) -> None:
        """Tensor-native equivalent of add_local_graph.

        Accepts node positions and types directly as CUDA tensors (the exact
        output of WaypointGraphGeneratorGPU.build_graph_from_grid_map) instead
        of a NetworkX graph, skipping the per-node Python extraction loop.

        Per frame: local nodes merge onto the nearest sampled global node within ``merge_distance`` (never onto a
        keypose) or become new nodes; candidate edges = (local node, sampled global node within
        ``max_candidate_edge_search_distance`` of the local centroid) pairs shorter than
        ``max_candidate_edge_distance``, minus existing and banned pairs, collision-checked once on the extended map.
        Passing candidates enter the candidate pool; on prune frames (every ``pruning_frequency``) the active set is
        re-selected from the pool (``_reselect_edges``), otherwise they are appended directly.

        #TODO: Deprecate add_local_graph and deprecate the use of two local maps. use a single one (the int8 one sicne we need ternary info not binary)

        Why: The per-frame entry point of the global graph: `NavigationGraphBuilder.update` and
        `build_from_image` pass it the nodes that the local generator sampled from the current map
        window.

        What: Rotates both grids by 180 degrees, stores the binary one in `occ_grid` with
        `occ_center` and `occ_resolution`, and updates the remembered occupancy map with
        `_update_extended_map`. Then `tensor_merge_local_nodes_gpu` merges the local nodes onto
        existing nodes or appends them (node arrays and `_next_node_id` change), and
        `_connect_local_nodes` proposes, collision-checks and selects edges (edge arrays and
        candidate pool change). It raises `ValueError` when `retention_factor` is outside 0 to 1,
        after the map update and before the node merge. The frame's sampled positions and the IDs
        they received are kept in `_last_local_pos` and `_last_local_ids` for visualisation.

        Args:
            local_pos: (N, 3) float32 CUDA tensor: world x, y, z in metres of this frame's sampled
                nodes, as returned by `WaypointGraphGeneratorGPU.build_graph_from_grid_map`.
            local_node_types: (N,) int32 CUDA tensor of type codes; the local generator gives 1
                (free space) to every node.
            occ_center_x: World x in metres of the centre of the map window.
            occ_center_y: World y in metres of the centre of the map window.
            occ_grid: (H, W) NumPy map of the window, 255 = free and 0 = blocked or unknown, with
                row 0 at the largest y and column 0 at the smallest x (`update` passes its cost map
                flipped upside down).
            resolution: Cell size of both grids in metres.
            occ_grid_int8: Optional (H, W) int8 grid in the same orientation: -1 unknown, 0 free,
                100 occupied. With it the remembered map keeps unknown apart from occupied; without
                it both are written as blocked.
        """
        occ_grid = np.rot90(occ_grid, 2)
        if occ_grid_int8 is not None:
            occ_grid_int8 = np.rot90(np.ascontiguousarray(occ_grid_int8), 2)
        self.occ_center = (occ_center_x, occ_center_y)
        self.occ_grid = occ_grid
        self.occ_resolution = resolution
        self._update_extended_map(occ_grid, occ_center_x, occ_center_y, resolution, occ_grid_int8=occ_grid_int8)

        if not 0.0 <= self.retention_factor <= 1.0:
            raise ValueError("retention_factor must be between 0 and 1")

        device = self._global_pos.device

        local_ids, local_id_positions, self._next_node_id = self.tensor_merge_local_nodes_gpu(
            local_pos,
            local_node_types,
            self._global_pos,
            self._global_ids,
            self._next_node_id,
            self.merge_distance,
            device=device,
        )
        # debug / visualisation: this frame's local graph = the sampled nodes and the global IDs they merged into
        self._last_local_pos = local_pos
        self._last_local_ids = local_ids
        self._connect_local_nodes(local_ids, local_id_positions)

    def _connect_local_nodes(self, local_ids: torch.Tensor, local_id_positions: torch.Tensor) -> None:
        """Candidate edges of this frame's local nodes -> collision check -> candidate pool -> active set.

        Early returns (no local nodes / no candidates) skip the prune counter, as before.

        Why: Second half of the per-frame merge: gives this frame's nodes their edges. Called by
        `add_local_graph_gpu` and `add_local_graph` right after the node merge.

        What: Edge partners are the sampled nodes within `max_candidate_edge_search_distance` of the
        centroid of the frame's nodes; every (frame node, partner) pair closer than
        `max_candidate_edge_distance` is a candidate, once per ID pair and without self pairs. Pairs
        that are already active, already in the pool or banned are left out untested; the rest go
        through `batch_collision_check`, and those that pass enter the candidate pool with their 3-D
        distance as weight. On a prune frame `_prune_redundant_edges` then re-selects the active
        edges from the pool; on other frames the passing pairs are appended to `_global_edge_ids`
        and `_global_edge_weights` directly, so a node's degree can exceed the cap until the next
        prune. The counts of tested, rejected and pooled pairs are stored in `last_merge_stats`.

        Args:
            local_ids: (L,) long: the global node ID of each node of this frame, as returned by the
                node merge; several entries can hold the same ID.
            local_id_positions: (L, 3) float32: the stored position of each of those nodes (the
                existing node's position for merged ones).
        """
        self.last_merge_stats = {"candidates": 0, "collision_rejected": 0, "pooled_new": 0}
        if local_ids.numel() == 0:
            return

        # Re-read global state after merge (new nodes may have been appended). Keyposes are not candidates: their
        # edges come from the keypose step only, so the sampled graph does not depend on the trajectory layer.
        global_pos = self._global_pos
        global_ids_tensor = self._global_ids

        centroid = local_id_positions.mean(dim=0)
        mask = (torch.norm(global_pos - centroid, dim=1) < self.max_candidate_edge_search_distance) & ~self._global_keypose
        candidate_pos = global_pos[mask]
        candidate_ids_tensor = global_ids_tensor[mask]

        if len(candidate_pos) == 0:
            return

        dists = torch.cdist(local_id_positions, candidate_pos, p=2)
        valid_mask = dists < self.max_candidate_edge_distance
        local_idx, cand_idx = torch.nonzero(valid_mask, as_tuple=True)

        if len(local_idx) == 0:
            return

        local_nodes_temp = local_ids[local_idx]
        global_nodes_temp = candidate_ids_tensor[cand_idx]
        no_self_loop_mask = local_nodes_temp != global_nodes_temp

        local_idx  = local_idx[no_self_loop_mask]
        cand_idx   = cand_idx[no_self_loop_mask]
        local_nodes  = local_ids[local_idx]
        global_nodes = candidate_ids_tensor[cand_idx]
        weights      = dists[local_idx, cand_idx]

        # One candidate per id pair (several local samples can merge onto the same node; both directions appear),
        # minus pairs already active, already pooled, or banned: those were decided before and are not re-tested.
        # The ext map keeps occupied cells for good inside its window, so a re-test could only flip an edge
        # because its cells rolled out of the window (unknown = passable) -- the old source of add/remove noise.
        pairs = torch.stack([local_nodes, global_nodes], dim=1)
        keys = self._edge_keys(pairs)
        uniq = self._first_occurrence(keys)
        known = torch.zeros_like(uniq)
        if self._global_edge_ids.shape[0] > 0:
            known |= torch.isin(keys, self._edge_keys(self._global_edge_ids))
        if self._cand_edge_ids.shape[0] > 0:
            known |= torch.isin(keys, self._edge_keys(self._cand_edge_ids))
        if self._banned_edge_keys.numel() > 0:
            known |= torch.isin(keys, self._banned_edge_keys)
        sel = uniq & ~known
        local_idx, cand_idx, pairs, weights = local_idx[sel], cand_idx[sel], pairs[sel], weights[sel]
        self.last_merge_stats["candidates"] = int(pairs.shape[0])

        if pairs.shape[0] > 0:
            p1 = local_id_positions[local_idx]
            p2 = candidate_pos[cand_idx]
            collision_free_mask = self.batch_collision_check(p1, p2, pairs[:, 0], pairs[:, 1])
            self.last_merge_stats["collision_rejected"] = int((~collision_free_mask).sum())
            pairs, weights = pairs[collision_free_mask], weights[collision_free_mask]
            self.last_merge_stats["pooled_new"] = int(pairs.shape[0])

        prune_frame = (self._prune_counter + 1) % self.pruning_frequency == 0
        if pairs.shape[0] > 0:
            self._pool_add(pairs, weights)
            if not prune_frame:      # between prunes edges go straight in (degree may exceed the cap until the next prune)
                self._global_edge_ids = torch.cat([self._global_edge_ids, pairs], dim=0)
                self._global_edge_weights = torch.cat([self._global_edge_weights, weights], dim=0)
                self._edges_dirty = True

        self._prune_redundant_edges()

    def tensor_merge_local_nodes(self, local_graph: nx.Graph, global_worlds: torch.Tensor, global_ids_tensor: torch.Tensor, next_node_id, merge_distance, device="cuda"):
        """
        Merge local graph nodes into global graph (networkx input). Same rules as ``tensor_merge_local_nodes_gpu``.

        Returns (local_ids, local_id_positions, updated_next_id)
          - local_ids:          (N,) long tensor of global node IDs assigned to each local node (on GPU)
          - local_id_positions: (N, 3) positions (global pos for merged, local pos for new)     (on GPU)
          - updated_next_id:    int, next available node ID                                     (int)

        Why: The networkx front end of the node merge. Its only caller is `add_local_graph`, which
        itself has no caller.

        What: Reads each node's `world` position and `node_type` name from the graph, converts the
        names to type codes with `_NODE_TYPE_ENCODE` (a missing or unrecognised name becomes 1, free
        space) and passes the two tensors to `tensor_merge_local_nodes_gpu`. An empty graph returns
        empty tensors and the unchanged next ID.

        Args:
            local_graph: networkx graph; every node needs a `world` attribute (x, y, z in metres),
                `node_type` is optional.
            global_worlds: Must be this generator's `_global_pos`.
            global_ids_tensor: Must be this generator's `_global_ids`.
            next_node_id: First ID to give to a new node; the caller passes `_next_node_id`.
            merge_distance: Merge radius in metres (3-D distance).
            device: Torch device on which the local tensors are created; the caller passes the
                graph's device.

        Returns:
            local_ids: (N,) long: the global node ID given to each local node, in the order of
                `local_graph.nodes()`.
            local_id_positions: (N, 3) float32: the stored position of each of those nodes.
            updated_next_id: The next free node ID after the merge; the caller has to store it in
                `_next_node_id`.
        """
        local_nodes = list(local_graph.nodes())
        if len(local_nodes) == 0:
            return torch.empty((0,), dtype=torch.long, device=device), torch.empty((0, 3), dtype=torch.float32, device=device), next_node_id

        encode = self._NODE_TYPE_ENCODE
        local_worlds = torch.tensor(
            [local_graph.nodes[n]["world"] for n in local_nodes],
            dtype=torch.float32,
            device=device
        )  # (N, D)

        local_types = torch.tensor(
            [encode.get(local_graph.nodes[n].get("node_type", "free_space"), 1) for n in local_nodes],
            dtype=torch.int32,
            device=device
        )  # (N,)
        return self.tensor_merge_local_nodes_gpu(local_worlds, local_types, global_worlds, global_ids_tensor,
                                                 next_node_id, merge_distance, device=device)

    def tensor_merge_local_nodes_gpu(
        self,
        local_worlds: torch.Tensor,       # (N, 3) float32 CUDA — world XYZ
        local_types: torch.Tensor,        # (N,)   int32  CUDA — node type IDs
        global_worlds: torch.Tensor,
        global_ids_tensor: torch.Tensor,
        next_node_id: int,
        merge_distance: float,
        device: str = "cuda",
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Merge local nodes onto existing global nodes.

        Each local node takes the ID of the nearest *sampled* global node (keyposes excluded) closer than
        ``merge_distance`` and that node's position; otherwise it becomes a new node. ``global_worlds`` /
        ``global_ids_tensor`` must be this generator's ``_global_pos`` / ``_global_ids``.

        Returns:
            local_ids:          (N,) long tensor — global ID assigned to each local node.
            local_id_positions: (N, 3) float32  — global pos for merged nodes, local pos for new.
            updated_next_id:    int — next available node ID.

        Why: First half of the per-frame merge: decides for each sampled local node whether it is an
        existing global node seen again or a new one, which keeps the graph from growing by a full
        set of nodes every frame. Called by `add_local_graph_gpu`.

        What: Finds for each local node the nearest sampled global node by 3-D distance; keyposes
        are never targets. If it is closer than `merge_distance`, the local node takes that node's
        ID and stored position, and the node's entry in `_global_node_types` is overwritten with the
        local type. Otherwise the local node gets a fresh ID counted up from `next_node_id` and is
        appended to `_global_pos`, `_global_ids`, `_global_node_types` and `_global_keypose`
        (False). Local nodes are not merged with each other, and `_next_node_id` is not written
        here: the caller stores the returned value.

        Args:
            local_worlds: (N, 3) float32 tensor on the graph's device: world x, y, z in metres of
                the local nodes.
            local_types: (N,) int32 tensor of type codes of the local nodes.
            global_worlds: Must be this generator's `_global_pos`: distances are measured against
                the argument while the writes go to the generator's own arrays.
            global_ids_tensor: Must be this generator's `_global_ids`.
            next_node_id: First ID to give to a new node; the caller passes `_next_node_id`.
            merge_distance: Merge radius in metres (3-D distance, strictly less than).
            device: Torch device for the new ID tensor and for the empty results; the caller passes
                the graph's device.

        Returns:
            local_ids: (N,) long: the global ID of each local node, an existing ID for merged nodes
                and a new one otherwise; several local nodes can receive the same ID.
            local_id_positions: (N, 3) float32: the existing node's position for merged nodes, the
                local position for new ones.
            updated_next_id: `next_node_id` plus the number of new nodes, as an int.
        """
        N = local_worlds.shape[0]

        if N == 0:
            return (
                torch.empty((0,), dtype=torch.long, device=device),
                torch.empty((0, 3), dtype=torch.float32, device=device),
                next_node_id,
            )

        mergeable = ~self._global_keypose if self._global_keypose.shape[0] == global_worlds.shape[0] else None
        if mergeable is not None and not bool(mergeable.all()):
            target_idx = torch.nonzero(mergeable, as_tuple=True)[0]        # rows of sampled nodes
        else:
            target_idx = None

        n_targets = global_worlds.shape[0] if target_idx is None else target_idx.numel()
        if n_targets == 0:
            new_ids = torch.arange(next_node_id, next_node_id + N, device=device, dtype=torch.long)
            final_ids      = new_ids
            new_local_mask = torch.ones(N, dtype=torch.bool, device=device)
            updated_next_id = next_node_id + N
            local_id_positions = local_worlds
        else:
            tw = global_worlds if target_idx is None else global_worlds[target_idx]
            dists = torch.cdist(local_worlds, tw)                          # (N, M')
            min_dists, min_sub = torch.min(dists, dim=1)
            min_idx = min_sub if target_idx is None else target_idx[min_sub]   # rows of the full arrays

            merge_mask  = min_dists < merge_distance
            merged_ids  = global_ids_tensor[min_idx]

            new_local_mask  = ~merge_mask
            num_new         = int(new_local_mask.sum().item())
            new_ids         = torch.arange(next_node_id, next_node_id + num_new, device=device, dtype=torch.long)

            final_ids = merged_ids.clone()
            final_ids[new_local_mask] = new_ids
            updated_next_id = next_node_id + num_new

            # Merged nodes snap to the existing global position.
            local_id_positions = local_worlds.clone()
            local_id_positions[~new_local_mask] = global_worlds[min_idx[~new_local_mask]]

            # Local observation overrides the stored node type for merged nodes.
            if merge_mask.any():
                self._global_node_types[min_idx[merge_mask]] = local_types[merge_mask]

        if new_local_mask.any():
            k = int(new_local_mask.sum())
            self._global_pos        = torch.cat([self._global_pos,        local_worlds[new_local_mask]], dim=0)
            self._global_ids        = torch.cat([self._global_ids,        new_ids],                      dim=0)
            self._global_node_types = torch.cat([self._global_node_types, local_types[new_local_mask].int()], dim=0)
            self._global_keypose    = torch.cat([self._global_keypose,
                                                 torch.zeros(k, dtype=torch.bool, device=self._global_keypose.device)], dim=0)

        return final_ids, local_id_positions, updated_next_id


    def _dedup_edges(self) -> None:
        """Remove duplicate edges (direction-free), keeping the first occurrence's position and the smallest weight.
        Deterministic and order-preserving.

        Why: Removes repeated rows of the same undirected edge from the active set. Not called
        anywhere: `_reselect_edges` removes repeated rows itself, and `scripts/deploy/edge_churn.py`
        only lists the name among the methods it wraps.

        What: Groups the rows of `_global_edge_ids` by edge key, keeps the first row of each group
        and gives it the smallest weight of the group. Returns without a change when there are no
        edges or no repeats.
        """
        if self._global_edge_ids.shape[0] == 0:
            return
        keys = self._edge_keys(self._global_edge_ids)
        uniq, inv = torch.unique(keys, return_inverse=True)
        if uniq.numel() == keys.numel():
            return
        w = torch.full((uniq.numel(),), float("inf"), dtype=torch.float32, device=keys.device)
        w.scatter_reduce_(0, inv, self._global_edge_weights, reduce="amin")
        first = self._first_occurrence(keys)
        self._global_edge_ids = self._global_edge_ids[first]
        self._global_edge_weights = w[inv[first]]

    def _prune_redundant_edges(self) -> None:
        """Enforce the degree cap every ``pruning_frequency`` calls: the active sampled-sampled edges become the
        greedy degree-capped selection over the candidate pool (``_reselect_edges``); keypose edges are untouched.

        The selection is a function of the pool as a set (order of arrival, re-proposals and array order do not
        matter), and a fixed point: running it again on its own output changes nothing. The old rule (drop an edge
        ranked >= max_connections at EITHER endpoint, ranks from a duplicate-index ``scatter_`` and a float32 sort
        key) was neither: it left nodes under the cap, so the next frame's re-proposals got back in, and it picked
        different edges from identical input.

        Why: The per-frame hook of the degree cap: it runs the re-selection only on every
        `pruning_frequency`-th call. Called at the end of `_connect_local_nodes`.

        What: Increments `_prune_counter` and returns unless the counter is a multiple of
        `pruning_frequency`. On such a prune frame it calls `_reselect_edges` if `_edges_dirty` is
        set and there is at least one active or pooled edge; when nothing changed since the last
        selection it only sets `last_select_rounds` to 0. Edges that touch a keypose are never
        dropped by it.
        """
        self._prune_counter += 1
        if self._prune_counter % self.pruning_frequency != 0:
            return
        if not self._edges_dirty:            # nothing changed since the last selection: it is a fixed point
            self.last_select_rounds = 0
            return
        if self._global_edge_ids.shape[0] == 0 and self._cand_edge_ids.shape[0] == 0:
            return
        self._reselect_edges()

    def _decay_boundaries(self, seen: Set[Tuple[int, int]]) -> None:
        """Why: Leftover of the older boundary-probability feature: it made boundary cells that were
        not seen again fade. Not called anywhere in the repository.

        What: Multiplies every entry of `_boundary_probs` whose key is not in `seen` by
        `boundary_decay` and deletes entries that fall below 0.001. The dict is always empty in the
        current code, so a call would do nothing.

        Args:
            seen: Set of boundary cell keys (ix, iy) observed in the current frame; these are not
                decayed.
        """
        for key in list(self._boundary_probs.keys()):
            if key in seen:
                continue
            self._boundary_probs[key] *= self.boundary_decay
            if self._boundary_probs[key] < 1e-3:
                del self._boundary_probs[key]

    def _quantize(self, world_xy: Tuple[float, float]) -> Tuple[int, int]:
        """Why: Leftover of the boundary-probability feature: maps a world position to the key of its
        boundary cell. Not called anywhere in the repository.

        What: Returns the floor of x and of y divided by `boundary_cell_size`.

        Args:
            world_xy: World (x, y) in metres.

        Returns:
            ix: Integer index along x of the boundary cell that contains the point.
            iy: Integer index along y of that cell.
        """
        cell = self.boundary_cell_size
        return (int(math.floor(world_xy[0] / cell)), int(math.floor(world_xy[1] / cell)))

    def _cell_center(self, key: Tuple[int, int]) -> Tuple[float, float]:
        """Why: Inverse of `_quantize`; `debug_visualize` uses it to draw a boundary cell.

        What: Returns the world position of the centre of the boundary cell with the given key.

        Args:
            key: (ix, iy) integer cell key as produced by `_quantize`.

        Returns:
            x: World x in metres of the cell centre.
            y: World y in metres of the cell centre.
        """
        cell = self.boundary_cell_size
        return (key[0] * cell + cell / 2.0, key[1] * cell + cell / 2.0)

    def _update_extended_map(
        self,
        new_local_grid: np.ndarray,
        center_x: float,
        center_y: float,
        resolution: float,
        occ_grid_int8: np.ndarray = None,
    ) -> None:
        """Maintain a sliding-window extended occupancy map (ext_scale_factor × local map size).

        Three states (uint8) stored in _ext_map:
          0   = occupied  — observed wall; never overwritten
          128 = unknown   — unobserved/unknown; treated as passable in collision check
          255 = free      — observed clear; overwritten only when new data shows occupied

        Merge rule (mirrors the ROS2 map_callback aggressive mask):
          ext == 128 (unknown)  & new != unknown   →  overwrite (unknown → free or occupied)
          ext == 255 (free)     & new == occupied  →  overwrite (free → occupied)
          ext == 0   (occupied)                    →  never overwrite

        When occ_grid_int8 is provided (-1/0/100), the 3-state rule is applied exactly.
        Without it (binary fallback), both 0=occupied and 0=unknown from new_local_grid
        overwrite unknown cells — which can incorrectly mark unexplored areas as occupied.
        Always prefer passing occ_grid_int8 when available.

        Shift robustness:
          Large robot jumps (|shift| >= ext dimension) fully reset the map to unknown
          before pasting the current local map, so nothing is left in a stale state.

        Args:
            new_local_grid: (H, W) rotated array, binary: 255=free, 0=blocked.
            center_x, center_y: world coords of the local (and extended) map centre.
            resolution: metres per pixel.
            occ_grid_int8: optional (H, W) int8 array — -1=unknown, 0=free, 100=occupied,
                           already rot90'd to match new_local_grid orientation.

        Why: Keeps a memory of occupancy larger than the current window, so that the collision check
        of an edge sees obstacles observed in earlier frames and not only the current local map.
        Called by every merge before the nodes are merged.

        What: The map `_ext_map` is `ext_scale_factor` times the local map in each direction and
        holds 0 (occupied), 128 (never observed) or 255 (free). It is created full of 128 on the
        first call and when the resolution or the size changes; otherwise it is shifted with
        `torch.roll` by the whole number of cells the centre moved, the rows and columns that come
        into view are set to 128, and `_ext_center` advances by exactly that shift so that rounding
        does not accumulate. The local map is then pasted at the centre: an unobserved cell takes
        any observation, a free cell becomes occupied when it is observed occupied, and an occupied
        cell is never cleared while it is inside the map. A jump as large as the map resets it to
        unobserved.

        Args:
            new_local_grid: (H, W) NumPy map already rotated by the caller, 255 = free and 0 =
                blocked or unknown. Always used for the size; used for the values only when
                `occ_grid_int8` is None.
            center_x: World x in metres of the centre of the local map.
            center_y: World y in metres of the centre of the local map.
            resolution: Cell size in metres.
            occ_grid_int8: Optional (H, W) int8 grid, already rotated: -1 unknown, 0 free, 100
                occupied; any other value counts as unknown. `None` selects the binary path, in
                which unknown cells are written as occupied.
        """
        H, W = new_local_grid.shape
        ext_H = int(H * self.ext_scale_factor)
        ext_W = int(W * self.ext_scale_factor)
        device = self._global_pos.device

        # ── Reinitialise on first call or when params change ──
        needs_init = (
            self._ext_map is None
            or abs(resolution - self._ext_resolution) > 1e-9
            or self._ext_shape != (ext_H, ext_W)
        )
        if needs_init:
            self._ext_map = torch.full((ext_H, ext_W), 128, dtype=torch.uint8, device=device)
            self._ext_resolution = resolution
            self._ext_shape = (ext_H, ext_W)
            self._ext_center = (center_x, center_y)   # fresh map, anchor exactly

        else:
            # ── Compute pixel shift from old centre to new centre ──
            # Convention (from batch_collision_check):
            #   gx = (ox - wx) / res,  ox = cx + W*res/2  →  gx increases as cx increases
            #   gy = (wy - oy) / res,  oy = cy - H*res/2  →  gy decreases as cy increases
            old_cx, old_cy = self._ext_center
            shift_col = int(round((center_x - old_cx) / resolution))
            shift_row = int(round(-(center_y - old_cy) / resolution))

            if abs(shift_col) >= ext_W or abs(shift_row) >= ext_H:
                # Robot jumped completely outside old footprint — full reset;
                # content is blank, so re-anchor to the exact center.
                self._ext_map.fill_(128)
                self._ext_center = (center_x, center_y)
            else:
                if shift_col != 0 or shift_row != 0:
                    self._ext_map = torch.roll(
                        self._ext_map, shifts=(shift_row, shift_col), dims=(0, 1)
                    )
                    # Overwrite newly exposed border cells with unobserved (128).
                    # Filling full rows/cols means corners are covered by whichever axis runs first.
                    if shift_row > 0:
                        self._ext_map[:shift_row, :] = 128    # top rows newly exposed
                    elif shift_row < 0:
                        self._ext_map[shift_row:, :] = 128    # bottom rows newly exposed
                    if shift_col > 0:
                        self._ext_map[:, :shift_col] = 128    # left cols newly exposed
                    elif shift_col < 0:
                        self._ext_map[:, shift_col:] = 128    # right cols newly exposed
                # Track the QUANTIZED center: the map moved by whole pixels, so
                # the stored center must advance by exactly that amount. Storing
                # the exact center (old behaviour) discarded the rounding
                # residual each frame, letting content misalignment accumulate
                # without bound (sub-pixel creep never rolls the map while the
                # interpretation origin walks away — walls smear permanently
                # under occupied-never-overwritten). Residuals now carry into
                # the next frame's shift; alignment error stays < res/2.
                self._ext_center = (
                    old_cx + shift_col * resolution,
                    old_cy - shift_row * resolution,
                )

        row_off = (ext_H - H) // 2
        col_off = (ext_W - W) // 2
        ext_slice = self._ext_map[row_off:row_off + H, col_off:col_off + W]  # view into _ext_map

        # ── Build local_ext: convert local observation to ext-map values (0/128/255) ──
        if occ_grid_int8 is not None:
            # 3-state path: -1=unknown → 128, 0=free → 255, 100=occupied → 0
            int8_t = torch.from_numpy(np.ascontiguousarray(occ_grid_int8)).to(device)  # (H, W) int8
            local_ext = torch.full((H, W), 128, dtype=torch.uint8, device=device)
            local_ext[int8_t == 0]   = 255   # free
            local_ext[int8_t == 100] = 0     # occupied
        else:
            # Binary fallback: 255=free → 255, 0=blocked-or-unknown → 0
            local_ext = torch.from_numpy(np.ascontiguousarray(new_local_grid)).to(device).to(torch.uint8)

        # ── GPU-vectorised merge (no Python loops) ──
        #   unknown  (128) & new != unknown  →  overwrite  (first observation wins)
        #   free     (255) & new == occupied →  overwrite  (confirmed wall)
        #   occupied (0)                     →  never overwrite
        cond = ((ext_slice == 128) & (local_ext != 128)) | ((ext_slice == 255) & (local_ext == 0))
        ext_slice[cond] = local_ext[cond]

    def get_global_graph(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the global graph as raw GPU tensors.

        Returns:
            (global_pos, global_ids, global_node_types, global_edge_ids, global_edge_weights)
            - global_pos:          (N, 3)  float32 node positions
            - global_ids:          (N,)    long    node integer IDs
            - global_node_types:   (N,)    int32   node type IDs (0=unknown, 1=free_space, 2=frontier)
            - global_edge_ids:     (E, 2)  long    edge endpoint pairs
            - global_edge_weights: (E,)    float32 edge weights

        Why: Hands the graph to `NavigationGraphBuilder._get_result` and `compute_layers`, which
        build the `NavGraphResult` and the layer scores from it.

        What: Returns the five node and edge tensors themselves, not copies, so an in-place write by
        the caller changes the graph.

        Returns:
            global_pos: (N, 3) float32 node positions: world x, y, z in metres.
            global_ids: (N,) long node IDs, aligned with the positions.
            global_node_types: (N,) int32 type codes: 0 unknown, 1 free space, 2 frontier.
            global_edge_ids: (E, 2) long: the active edges as pairs of node IDs.
            global_edge_weights: (E,) float32 edge weights, aligned with the edge pairs.
        """
        return (
            self._global_pos,
            self._global_ids,
            self._global_node_types,
            self._global_edge_ids,
            self._global_edge_weights,
        )

    def get_keypose_mask(self) -> torch.Tensor:
        """(N,) bool aligned with ``get_global_graph()``'s nodes: True for robot keypose nodes.

        Why: Lets `NavigationGraphBuilder` keep keypose nodes out of frontier labelling
        (`_snap_to_nodes`, `_tare_votes`) and pass the flag on in its result (`_get_result`).

        What: Returns `_global_keypose` itself, not a copy.

        Returns:
            keypose_mask: (N,) bool aligned with the node arrays: True for keypose nodes.
        """
        return self._global_keypose

    def boundary_probabilities(self) -> Dict[Tuple[int, int], float]:
        """Return the current obstacle probability map.

        Why: Accessor of the older boundary-probability feature. Not called anywhere in the
        repository.

        What: Returns a copy of `_boundary_probs`, which is always empty in the current code because
        nothing writes to it.

        Returns:
            probabilities: Dict from boundary cell key (ix, iy) to probability; empty in practice.
        """
        return dict(self._boundary_probs)

    def debug_visualize(self, path: str, scale: float = 100.0) -> None:
        """Render a simple 2D visualization of the global graph.

        Why: Debugging aid that draws the global graph into an image file. Not called anywhere in
        the repository.

        What: Copies positions and edges to the CPU and draws with OpenCV on a black canvas sized
        from the extent of the node positions at `scale` pixels per metre plus a 32-pixel margin:
        edges as yellow lines, nodes as blue dots, +x to the right and +y up. Entries of
        `_boundary_probs`, if there were any, would be drawn as shaded dots underneath. With no
        nodes it writes a black image of 512 x 512 pixels. It loops over edges and nodes in Python,
        so it is slow on a large graph.

        Args:
            path: File path of the image to write; `cv2.imwrite` picks the format from the
                extension.
            scale: Pixels per metre.

        Outputs:
            image file at `path`: The drawing of the graph; nothing is returned.
        """

        num_nodes = self._global_ids.shape[0]
        if num_nodes == 0:
            blank = np.zeros((512, 512, 3), dtype=np.uint8)
            cv2.imwrite(path, blank)
            return

        pos_cpu = self._global_pos.cpu().numpy()  # (N, 3)
        xs = pos_cpu[:, 0]
        ys = pos_cpu[:, 1]

        min_x, max_x = float(xs.min()), float(xs.max())
        min_y, max_y = float(ys.min()), float(ys.max())
        width = max(64, int((max_x - min_x) * scale) + 64)
        height = max(64, int((max_y - min_y) * scale) + 64)
        canvas = np.zeros((height, width, 3), dtype=np.uint8)

        def to_px(wx: float, wy: float) -> Tuple[int, int]:
            """Why: Maps a world position to a pixel of the canvas of `debug_visualize`.

            What: Returns `(int((wx - min_x) * scale) + 32, int((max_y - wy) * scale) + 32)`, so +x
            goes right and +y goes up in the image.

            Args:
                wx: World x in metres.
                wy: World y in metres.

            Returns:
                x: Pixel column of the point.
                y: Pixel row of the point.
            """
            x = int((wx - min_x) * scale) + 32
            y = int((max_y - wy) * scale) + 32
            return x, y

        # Draw boundary probability shading (probabilities updated via exponential decay)
        if self._boundary_probs:
            overlay = canvas.copy()
            for key, prob in self._boundary_probs.items():
                wx, wy = self._cell_center(key)
                x, y = to_px(wx, wy)
                radius = max(2, int(self.boundary_cell_size * scale * 0.8))
                clamped = max(0.0, min(1.0, prob))
                color_val = int(clamped * 255)
                color = (0, color_val, 255 - color_val)
                cv2.circle(overlay, (x, y), radius, color, -1)
            canvas = cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0)

        # Draw edges
        if self._global_edge_ids.shape[0] > 0:
            # Build ID → index map for position lookup
            ids_cpu = self._global_ids.cpu().numpy()
            id_to_idx = {int(nid): i for i, nid in enumerate(ids_cpu)}

            edge_ids_cpu = self._global_edge_ids.cpu().numpy()
            for u, v in edge_ids_cpu:
                idx_u = id_to_idx.get(int(u))
                idx_v = id_to_idx.get(int(v))
                if idx_u is None or idx_v is None:
                    continue
                x1, y1 = to_px(float(pos_cpu[idx_u, 0]), float(pos_cpu[idx_u, 1]))
                x2, y2 = to_px(float(pos_cpu[idx_v, 0]), float(pos_cpu[idx_v, 1]))
                cv2.line(canvas, (x1, y1), (x2, y2), (0, 255, 255), 1)

        # Draw nodes
        for i in range(num_nodes):
            x, y = to_px(float(pos_cpu[i, 0]), float(pos_cpu[i, 1]))
            color = (255, 0, 0)  # all nodes drawn as "new"
            cv2.circle(canvas, (x, y), 3, color, -1)

        cv2.imwrite(path, canvas)