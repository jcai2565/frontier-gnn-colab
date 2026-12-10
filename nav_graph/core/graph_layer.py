"""Extensible node scoring layer system.

Provides two layer types — per-node information tensors that live on the GPU
alongside the graph:

- :class:`ComputeLayer` — computes scores from graph state each frame.
  Can also receive transient **observations** from external modules that
  get blended with computed scores and consumed (zeroed) after each frame.

- :class:`ExternalLayer` — holds persistent scores ingested from outside
  the library (e.g. VLM predictions, learned value functions). No compute
  logic; output comes purely from ingested data.

Users register layers on the :class:`NavigationGraphBuilder`. Scores are
produced by ``compute_layers()`` (called automatically in ``update()``
or triggered manually) and attached to :class:`NavGraphResult`.

Built-in layers (e.g. exploration scoring) live in ``nav_graph.core.exploration``.

Usage — ComputeLayer with observations::

    from nav_graph.core.graph_layer import ComputeLayer, GraphContext, OutputMergePolicy
    import torch

    class FrontierScoreLayer(ComputeLayer):
        name = "frontier_score"
        output_merge_policy = OutputMergePolicy.BLEND
        output_merge_beta = 0.4   # 40% observations, 60% computed

        def compute(self, ctx: GraphContext) -> torch.Tensor:
            scores = torch.zeros(ctx.num_nodes, dtype=torch.float32,
                                 device=ctx.device)
            # ... GPU computation ...
            return scores

    # Externally (e.g. VLM callback):
    #   ids = builder.global_builder.return_closest_node_ids(positions)
    #   builder.ingest_layer_scores("frontier_score", ids, vlm_scores)
    #   vlm_scores correspond to positions and ids

Usage — ExternalLayer::

    from nav_graph.core.graph_layer import ExternalLayer, MergePolicy

    builder.add_layer(ExternalLayer("vlm_relevance", ingest_policy=MergePolicy.EMA))
    # EMA : Expected Moving Average
    # When VLM results arrive:
    ids = builder.global_builder.return_closest_node_ids(vlm_positions)
    builder.ingest_layer_scores("vlm_relevance", ids, scores)
    # Scores persist across frames until overwritten or cleared.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch


# ── Merge policies ──────────────────────────────────────────────────────

class MergePolicy(Enum):
    """How new ingested values combine with existing data.

    For **ComputeLayer** observations (transient, consumed each frame):
        Only REPLACE is meaningful since observations are zeroed after use.

    For **ExternalLayer** scores (persistent):
        REPLACE: ``scores[ids] = values``
            Overwrites for the given IDs. Nodes not in the batch keep old values.

        EMA: ``scores[ids] = α * values + (1-α) * scores[ids]``
            Exponential moving average. First write for a node blends with 0
            (result is α * value), so the initial write is attenuated.

        CUSTOM: ``scores[ids] = fn(scores[ids], values)``
            User-provided callable ``(old, new) → merged``.

    What: How newly ingested values combine with the scores an `ExternalLayer` already holds for the
    same node IDs. It is chosen per layer (`ingest_policy`) or for one call through
    `ingest_layer_scores(policy=...)`; observations of a `ComputeLayer` always replace.
    """

    # The new value overwrites the stored one for the given IDs; nodes not in the batch keep theirs.
    REPLACE = "replace"
    # Exponential moving average: `alpha * new + (1 - alpha) * old`. A node's first write is blended
    # with 0, so it is stored as `alpha * new`.
    EMA = "ema"
    # The stored value becomes `fn(old, new)` with a user function on tensors; a missing function
    # raises `ValueError` at ingest.
    CUSTOM = "custom"


class OutputMergePolicy(Enum):
    """How observations and computed scores combine at read time.

    Only relevant for *ComputeLayer* instances that also receive observations.
    ExternalLayer always returns its scores directly.

    BLEND:
        ``β * observations + (1-β) * computed`` where observations ≠ 0,
        else ``computed``.  Default β = 0.5.

    OBSERVATION_PRIORITY:
        ``observations`` where ≠ 0, else ``computed``.
        Observations are treated as ground truth; compute is the fallback
        for nodes that have no observation data.
        Cannot distinguish "ingested 0.0" from "never ingested."

    COMPUTE_PRIORITY:
        Always returns ``computed``; observations are ignored at output.
        Useful when ingest is for logging/viz only.

    CUSTOM:
        ``fn(computed, observations) → output``.

    What: How a `ComputeLayer`'s computed scores and its pending observations are combined when the
    scores are read (`GraphLayerRegistry._apply_output_merge`). An observation counts as present
    only where its value is not 0, so an ingested 0.0 cannot be told from no observation.
    """

    # `beta * observation + (1 - beta) * computed` where an observation is present and the computed
    # score elsewhere; `beta` is the layer's `output_merge_beta`.
    BLEND = "blend"
    # The observation replaces the computed score where one is present; other nodes keep the
    # computed score.
    OBSERVATION_PRIORITY = "observation_priority"
    # Observations are ignored and the computed score is returned for every node.
    COMPUTE_PRIORITY = "compute_priority"
    # The output is `output_merge_fn(computed, observations)` over all nodes (observations are 0
    # where absent), called only when at least one observation is present; a missing function raises
    # `ValueError`.
    CUSTOM = "custom"


#: Callable: (existing_or_computed, new_or_observations) → merged tensor.
MergeFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass
class GraphContext:
    """Context (pointers to the graph data structure) passed to compute layers for score computation.

    All tensors live on the same GPU device. Layers should keep computation
    on-device and return tensors on ``self.device``.

    What: Bundle of the graph tensors and the robot and map state of one evaluation, handed to every
    `ComputeLayer.compute`. `NavigationGraphBuilder._get_result` and `compute_layers` build it from
    the live graph, so the tensors are the builder's own storage: a layer that writes into them
    changes the graph.
    """

    # (N, 3) float32 tensor: world xyz of every node in metres.
    node_positions: torch.Tensor
    """(N, 3) float32 — world-frame [x, y, z] of every node."""

    # (N,) int32 tensor: 0 unknown, 1 free space, 2 frontier.
    node_types: torch.Tensor
    """(N,) int32 — 0=unknown, 1=free_space, 2=frontier."""

    # (N,) int64 tensor: the stable node ID of each row. IDs are sparse, so they are not row
    # indices.
    node_ids: torch.Tensor
    """(N,) int64 — unique integer ID per node."""

    # (E, 2) int64 tensor: the two endpoint node IDs (not row indices) of each undirected edge.
    edge_index: torch.Tensor
    """(E, 2) int64 — edge endpoint pairs (node IDs)."""

    # (E,) float32 tensor: weight of each edge, the Euclidean length in metres for the edges the
    # library creates.
    edge_weights: torch.Tensor
    """(E,) float32 — Euclidean edge weights."""

    # (x, y) of the robot in the world frame, metres: the last position recorded by the builder, or
    # None when none was recorded.
    robot_position: Optional[Tuple[float, float]]
    """(x, y) world-frame robot position, or None if unknown."""

    # Robot heading in radians (0 = +x, pi/2 = +y), or None.
    robot_yaw: Optional[float]
    """Robot heading in radians (0 = +x, pi/2 = +y), or None."""

    # (H, W) int8 NumPy array (CPU) of the last map given to `update`, in the costmap layout: -1
    # unknown, 0 free, 100 occupied, row along +y, column along +x. None before the first update.
    occupancy_grid: Optional[np.ndarray]
    """(H, W) int8 occupancy grid (-1=unknown, 0=free, 100=occupied)."""

    # Cell size of `occupancy_grid` in metres, or None.
    grid_resolution: Optional[float]
    """Meters per cell of the occupancy grid."""

    # (origin_x, origin_y) as passed to `update`: the world position of the grid's min-x / min-y
    # corner in costmap mode. In elevation_map mode the builder stores the map centre here although
    # the grid is corner-anchored (suspected bug, see `NavigationGraphBuilder.update`).
    grid_origin: Optional[Tuple[float, float]]
    """(origin_x, origin_y) of the occupancy grid bottom-left cell."""

    # Torch device of the graph tensors (normally `cuda`); a layer must return its scores on it.
    device: torch.device
    """Device where all tensors live (typically ``cuda``)."""

    @property
    def num_nodes(self) -> int:
        """Why: Layers need the node count to size their output tensor, and `compute_all` uses it to
        detect an empty graph.

        What: Returns the number of rows of `node_positions`.

        Returns:
            n: Number of nodes N (int).
        """
        return self.node_positions.shape[0]

    @property
    def frontier_mask(self) -> torch.Tensor:
        """(N,) bool — True for frontier nodes.

        Why: Layers treat frontier nodes differently; `ExplorationLayer.compute` adds its frontier
        bonus through this mask.

        What: Compares `node_types` with 2, the frontier code.

        Returns:
            mask: (N,) bool tensor on the graph's device: True for frontier nodes.
        """
        return self.node_types == 2

    @property
    def frontier_indices(self) -> torch.Tensor:
        """(F,) int64 — indices of frontier nodes.

        Why: Gives the row indices of the frontier nodes to layers that gather per-frontier data.
        Nothing in the repository reads it.

        What: Returns the positions of the True entries of `frontier_mask`.

        Returns:
            indices: (F,) int64 tensor of row indices (not node IDs) of the frontier nodes.
        """
        return torch.nonzero(self.frontier_mask, as_tuple=True)[0]


class ComputeLayer(ABC):
    """Abstract base class for per-node scoring layers with compute logic.

    Subclass this to attach custom information to every node in the graph.
    Each layer produces an ``(N,)`` float32 tensor — one value per node.

    Layers can also receive **observations** — external per-node data ingested
    between frames.  Observations are transient: they are consumed (zeroed)
    after each ``compute_layers()`` call.  The ``output_merge_policy``
    controls how observations blend with the computed scores.

    The ``name`` attribute must be unique across all registered layers.

    Example — combined compute + ingest layer::

        # Geometric frontier score computed on GPU each frame.
        # A VLM running asynchronously ingests semantic relevance scores
        # for frontiers it has evaluated.  The output blends both signals.

        class FrontierScoreLayer(ComputeLayer):
            name = "frontier_score"
            output_merge_policy = OutputMergePolicy.BLEND
            output_merge_beta = 0.4   # 40% VLM observations, 60% geometric

            def compute(self, ctx: GraphContext) -> torch.Tensor:
                # Geometric: inverse-distance to robot + info gain
                scores = torch.zeros(ctx.num_nodes, dtype=torch.float32,
                                     device=ctx.device)
                # ... GPU computation ...
                return scores

        # Then externally:
        #   vlm_ids = builder.global_builder.return_closest_node_ids(positions)
        #   builder.ingest_layer_scores("frontier_score", vlm_ids, vlm_scores)
        #   result = builder.compute_layers()

    Example — separate layers (one compute, one external)::

        # Keep geometric and VLM as independent layers,
        # combined via the registry's weighted sum.

        class GeometricFrontierLayer(ComputeLayer):
            name = "geometric_frontier"

            def compute(self, ctx: GraphContext) -> torch.Tensor:
                # Pure GPU computation, no observations needed
                ...

        # VLM scores as an ExternalLayer:
        #   builder.add_layer(ExternalLayer("vlm_frontier"), weight=0.4)
        #   vlm_ids = builder.global_builder.return_closest_node_ids(vlm_positions)
        #   builder.ingest_layer_scores("vlm_frontier", vlm_ids, vlm_scores)

    What: Abstract base class of a layer that computes one float score per node from a
    `GraphContext` at every evaluation. A subclass sets `name` and implements `compute`; the other
    class attributes choose how one-shot observations ingested for the layer are merged into the
    computed scores. `GraphLayer` is kept as an alias of this class.
    """

    # Unique layer name: the registry key and the column name in `score_layer_names`. A subclass
    # must set it; an empty name is rejected at registration.
    name: str = ""
    """Unique identifier for this layer. Must be set by subclasses."""

    # `OutputMergePolicy` applied when observations exist for the layer.
    output_merge_policy: OutputMergePolicy = OutputMergePolicy.BLEND
    """How observations combine with computed scores at read time.

    - BLEND (default): ``β * obs + (1-β) * computed`` for nodes with observations,
      pure ``computed`` for the rest.
    - OBSERVATION_PRIORITY: observations fully override computed scores for nodes
      that have observation data; nodes without observations get pure ``computed``.
    - COMPUTE_PRIORITY: observations are ignored; always returns ``computed``.
    - CUSTOM: uses ``output_merge_fn(computed, obs_vals)``.
    """

    # Weight of the observation in the BLEND policy; the computed score gets 1 minus this.
    output_merge_beta: float = 0.5
    """Blend factor for BLEND policy: β * observations + (1-β) * computed."""

    # `(computed, observations) -> output` function on (N,) tensors for the CUSTOM policy; None
    # otherwise.
    output_merge_fn: Optional[MergeFn] = None
    """Custom merge function for CUSTOM output merge policy."""

    @abstractmethod
    def compute(self, ctx: GraphContext) -> torch.Tensor:
        """Compute per-node scores.

        Args:
            ctx: Full graph and robot state for this frame.

        Returns:
            (N,) float32 tensor on ``ctx.device``.

        Why: The one method a compute layer must implement; `GraphLayerRegistry.compute_all` calls
        it once per evaluation for every registered compute layer. `ExplorationLayer`, the proximity
        layer of the ROS wrapper node and the example layer in `examples/07_graph_layer_scoring.py`
        implement it.

        What: Abstract: the body here is empty. An implementation returns one raw score per node, in
        the row order of `ctx`; any scale is allowed because the registry normalises the result
        afterwards.

        Args:
            ctx: `GraphContext` with the graph tensors, the robot pose and the last occupancy grid
                of this evaluation.

        Returns:
            scores: (N,) float32 tensor on `ctx.device`: one raw score per node, aligned with
                `ctx.node_ids`.
        """
        ...


class ExternalLayer:
    """Layer with no compute logic — output comes purely from ingested scores.

    Scores are **persistent**: they remain across frames until overwritten
    by a subsequent ingest or cleared explicitly.  The ``ingest_policy``
    controls how successive ingestions combine (REPLACE, EMA, or CUSTOM).

    Example::

        # A VLM evaluates frontier images and produces relevance scores.
        # These arrive asynchronously — not every frame.

        builder.add_layer(ExternalLayer("vlm_relevance"), weight=0.4)

        # When VLM results arrive:
        ids = builder.global_builder.return_closest_node_ids(vlm_positions)
        builder.ingest_layer_scores("vlm_relevance", ids, vlm_scores)

        # On frames with no new VLM data, the last ingested scores persist.

    What: A layer without compute logic: it stores scores ingested from outside (for example VLM
    relevance or a visit count) in a float32 tensor indexed by node ID and returns them at every
    evaluation, 0 for nodes never written. The scores persist until they are overwritten or cleared.
    `VisitedTimeLayer` in the ROS wrapper node subclasses it.
    """

    def __init__(
        self,
        name: str,
        ingest_policy: MergePolicy = MergePolicy.REPLACE,
        ema_alpha: float = 0.9,
        custom_ingest_fn: Optional[MergeFn] = None,
    ):
        """Why: Creates an empty score store with its merge settings;
        `examples/07_graph_layer_scoring.py` builds one for VLM-style scores and `VisitedTimeLayer`
        in the ROS wrapper node calls it from its own constructor.

        What: Stores the name and the ingest settings. The score tensor is not allocated here; the
        first `ingest` creates it.

        Args:
            name: Unique layer name: the registry key and the column name in the score output.
            ingest_policy: `MergePolicy` applied when values are ingested (REPLACE, EMA or CUSTOM).
            ema_alpha: Weight of the new value in the EMA policy; the stored value gets 1 minus
                this.
            custom_ingest_fn: `(old, new) -> merged` function on tensors for the CUSTOM policy; None
                otherwise.
        """
        self.name = name
        self.ingest_policy = ingest_policy
        self.ema_alpha = ema_alpha
        self.custom_ingest_fn = custom_ingest_fn

        # Persistent scores — (capacity,) float32 on GPU, indexed by node ID
        self._scores: Optional[torch.Tensor] = None

    def _ensure_capacity(self, max_id: int, device: torch.device):
        """Grow the scores tensor if needed.

        Why: The scores are indexed by node ID and IDs grow with the graph; `ingest` calls this so
        that the largest incoming ID fits.

        What: Creates the score tensor with `max_id + 1` zeros when there is none, or replaces it by
        a larger zero-filled tensor that holds the old values. It grows to exactly the needed size,
        so a stream of ever larger IDs reallocates on every call.

        Args:
            max_id: Largest node ID about to be written.
            device: Torch device of a newly allocated tensor.

        Outputs:
            _scores (in place): The persistent score tensor has at least `max_id + 1` entries.
        """
        needed = max_id + 1
        if self._scores is None:
            self._scores = torch.zeros(needed, dtype=torch.float32, device=device)
        elif needed > self._scores.shape[0]:
            new_scores = torch.zeros(needed, dtype=torch.float32, device=device)
            new_scores[:self._scores.shape[0]] = self._scores
            self._scores = new_scores

    def ingest(self, node_ids: torch.Tensor, values: torch.Tensor, device: torch.device):
        """Write external scores into the persistent storage.

        Args:
            node_ids: (K,) long — node IDs (from return_closest_node_ids etc.).
                      Entries with value -1 are silently ignored.
            values:   (K,) float32 — scores to store.
            device:   Device for tensor allocation.

        Why: Writes externally produced per-node scores into the layer's persistent store; reached
        through `NavigationGraphBuilder.ingest_layer_scores` and `GraphLayerRegistry.ingest`.

        What: Drops entries whose ID is negative, moves the rest to `device`, grows the store to the
        largest ID and merges by `ingest_policy`: REPLACE overwrites, EMA stores `ema_alpha * new +
        (1 - ema_alpha) * old`, and CUSTOM stores `custom_ingest_fn(old, new)` or raises
        `ValueError` when no function is set. Scores of nodes that are not in the batch are left
        alone.

        Args:
            node_ids: (K,) long tensor of node IDs; entries below 0 are ignored (-1 marks a miss of
                `return_closest_node_ids`).
            values: (K,) float32 tensor with one score per ID.
            device: Torch device the IDs and values are moved to and on which the store is
                allocated.

        Outputs:
            _scores (in place): The persistent score tensor, updated at the given IDs.
        """
        valid = node_ids >= 0
        node_ids = node_ids[valid]
        values = values[valid]
        if node_ids.numel() == 0:
            return

        node_ids = node_ids.to(device)
        values = values.to(device)
        self._ensure_capacity(node_ids.max().item(), device)

        if self.ingest_policy == MergePolicy.REPLACE:
            self._scores[node_ids] = values
        elif self.ingest_policy == MergePolicy.EMA:
            old = self._scores[node_ids]
            self._scores[node_ids] = self.ema_alpha * values + (1 - self.ema_alpha) * old
        elif self.ingest_policy == MergePolicy.CUSTOM:
            if self.custom_ingest_fn is None:
                raise ValueError("CUSTOM ingest policy requires custom_ingest_fn")
            old = self._scores[node_ids]
            self._scores[node_ids] = self.custom_ingest_fn(old, values)

    def read(self, node_ids: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Read scores for the given node IDs.

        Returns (N,) float32 — 0.0 for nodes that were never ingested.

        Why: `GraphLayerRegistry.compute_all` needs the stored scores in the row order of the
        current nodes.

        What: Gathers the stored score of each node ID and returns 0 for IDs beyond the store, which
        are nodes never written; with no store at all it returns zeros. The result is a new tensor,
        so changing it does not alter the store.

        Args:
            node_ids: (N,) long tensor of the current node IDs.
            device: Device of the all-zero result returned when nothing was ever ingested; otherwise
                the result is on the store's device.

        Returns:
            scores: (N,) float32 tensor aligned with `node_ids`.
        """
        if self._scores is None:
            return torch.zeros(node_ids.shape[0], dtype=torch.float32, device=device)
        cap = self._scores.shape[0]
        safe_ids = node_ids.clamp(max=cap - 1)
        out = self._scores[safe_ids]
        # Zero out any IDs that were beyond capacity (never ingested)
        out[node_ids >= cap] = 0.0
        return out

    def clear(self):
        """Wipe all ingested scores.

        Why: Forgets every ingested score; reached through
        `NavigationGraphBuilder.clear_layer_scores`.

        What: Sets the store to None, so every node reads 0 until the next `ingest`.
        """
        self._scores = None


class GraphLayerRegistry:
    """Manages compute layers and external layers.

    Handles two layer types:
      - :class:`ComputeLayer` — has ``compute()`` + optional transient observations.
      - :class:`ExternalLayer` — persistent scores, no computation.

    Both produce ``(N,)`` float32 per-node outputs that get normalized and
    combined into a weighted sum.

    What: Holds the registered compute and external layers with their weights, and the pending
    observations of the compute layers. `compute_all` evaluates every layer, normalises each column
    to [0, 1] and appends the weighted `combined` column. `NavigationGraphBuilder._setup` creates
    one and puts the default `ExplorationLayer` into it.
    """

    def __init__(self):
        """Why: Creates the empty registry that `NavigationGraphBuilder._setup` then fills with the
        default exploration layer.

        What: Initialises four dicts keyed by layer name: the compute layers, the external layers,
        the weights and the observation tensors of compute layers.
        """
        self._compute_layers: Dict[str, ComputeLayer] = {}
        self._external_layers: Dict[str, ExternalLayer] = {}
        self._weights: Dict[str, float] = {}
        # Observations for compute layers: transient, consumed after compute_all
        # layer_name → (capacity,) float32 tensor indexed by node ID
        self._observations: Dict[str, torch.Tensor] = {}

    def add(self, layer, weight: float = 1.0):
        """Register a layer. Replaces any existing layer with the same name.

        Args:
            layer: A :class:`ComputeLayer` or :class:`ExternalLayer` instance.
            weight: Relative weight when computing the combined score column.

        Why: Registers a layer so that `compute_all` evaluates it; called by
        `NavigationGraphBuilder.add_layer` and by `_setup` for the default layer.

        What: Stores the layer under its `name` in the compute or the external dict according to its
        type, removes a layer of that name from the other dict and records the weight, so a layer
        with an existing name is replaced. An empty name raises `ValueError` and an object of any
        other type raises `TypeError`.

        Args:
            layer: A `ComputeLayer` subclass instance or an `ExternalLayer` instance; its `name` is
                the key.
            weight: Factor of this layer's normalised column in the weighted sum behind `combined`.
        """
        if isinstance(layer, ExternalLayer):
            if not layer.name:
                raise ValueError("ExternalLayer.name must be a non-empty string")
            self._external_layers[layer.name] = layer
            self._compute_layers.pop(layer.name, None)
        elif isinstance(layer, ComputeLayer):
            if not layer.name:
                raise ValueError("ComputeLayer.name must be a non-empty string")
            self._compute_layers[layer.name] = layer
            self._external_layers.pop(layer.name, None)
        else:
            raise TypeError(f"Expected ComputeLayer or ExternalLayer, got {type(layer)}")
        self._weights[layer.name] = weight

    def remove(self, name: str):
        """Remove a layer by name.

        Why: Unregisters a layer; reached through `NavigationGraphBuilder.remove_layer`.

        What: Deletes the name from both layer dicts, the weights and the observations. An unknown
        name is ignored.

        Args:
            name: Name of the layer to remove.
        """
        self._compute_layers.pop(name, None)
        self._external_layers.pop(name, None)
        self._weights.pop(name, None)
        self._observations.pop(name, None)

    def set_weight(self, name: str, weight: float):
        """Change the combination weight for an existing layer.

        Why: Changes a layer's share of the `combined` column without registering it again; reached
        through `NavigationGraphBuilder.set_layer_weight`.

        What: Overwrites the stored weight and raises `KeyError` when no layer of that name is
        registered.

        Args:
            name: Name of a registered layer.
            weight: New factor of the layer's normalised column in the weighted sum.
        """
        if name not in self._compute_layers and name not in self._external_layers:
            raise KeyError(f"No layer named '{name}'")
        self._weights[name] = weight

    @property
    def layer_names(self) -> List[str]:
        """Why: Lists the registered layers in output order. Nothing in the repository reads it.

        What: Returns the names of the compute layers followed by those of the external layers, each
        group in registration order: the column order of `compute_all` without the final `combined`.

        Returns:
            names: List of layer names (str).
        """
        return list(self._compute_layers.keys()) + list(self._external_layers.keys())

    def __len__(self) -> int:
        """Why: Lets the builder and `compute_all` test for an empty registry with `len(registry)` and
        skip the score computation.

        What: Returns the number of compute layers plus the number of external layers.

        Returns:
            count: Number of registered layers (int).
        """
        return len(self._compute_layers) + len(self._external_layers)

    # ── Ingestion ───────────────────────────────────────────────────────

    def ingest(
        self,
        layer_name: str,
        node_ids: torch.Tensor,
        values: torch.Tensor,
        device: torch.device,
        policy: Optional[MergePolicy] = None,
        alpha: float = 0.9,
        custom_fn: Optional[MergeFn] = None,
    ):
        """Ingest external per-node scores for a layer.

        For **ComputeLayer**: writes into transient observations (REPLACE only).
            Observations are consumed after the next ``compute_all()`` call.

        For **ExternalLayer**: delegates to the layer's ingest method using
            the layer's configured merge policy (or override with ``policy``).

        Args:
            layer_name: Name of the registered layer.
            node_ids: (K,) long — node IDs. Entries of -1 are ignored.
            values: (K,) float32 — per-node scores.
            device: Device for tensor allocation.
            policy: Override merge policy (only for ExternalLayer).
            alpha: EMA alpha (only used with EMA policy).
            custom_fn: Custom merge function (only used with CUSTOM policy).

        Why: Routes externally supplied per-node values to the right storage: the persistent scores
        of an `ExternalLayer` or the one-shot observations of a `ComputeLayer`. Called by
        `NavigationGraphBuilder.ingest_layer_scores`.

        What: Drops IDs below 0 and returns when none is left, before the layer name is looked at.
        For an external layer it calls `ExternalLayer.ingest`; when `policy` is given, the layer's
        policy, its `ema_alpha` (set to `alpha`) and, if `custom_fn` is given, its custom function
        are swapped in for this one call and restored afterwards. For a compute layer the values are
        written into that layer's observation tensor, which is indexed by node ID and grown as
        needed; they overwrite earlier observations and are zeroed by the next `compute_all`. A name
        that is neither kind raises `KeyError`.

        Args:
            layer_name: Name of a registered layer.
            node_ids: (K,) long tensor of node IDs; entries of -1 (or any negative value) are
                dropped.
            values: (K,) float32 tensor with one value per ID.
            device: Torch device the IDs and values are moved to and on which storage is allocated.
            policy: `MergePolicy` used for this call instead of the external layer's own; None keeps
                the layer's settings. Ignored for a compute layer.
            alpha: EMA weight of the new value. Applied only together with `policy`, where it
                replaces the layer's `ema_alpha` for the call, also when it is left at its default.
            custom_fn: `(old, new) -> merged` function; applied only together with `policy`, in
                place of the layer's function.

        Outputs:
            layer storage (in place): The external layer's persistent scores or the compute layer's
                observation tensor, updated at the given IDs.
        """
        # Filter -1s (from return_closest_node_ids misses)
        valid = node_ids >= 0
        node_ids = node_ids[valid].to(device)
        values = values[valid].to(device)
        if node_ids.numel() == 0:
            return

        if layer_name in self._external_layers:
            layer = self._external_layers[layer_name]
            if policy is not None:
                # Temporarily override layer policy for this call
                orig_policy = layer.ingest_policy
                orig_alpha = layer.ema_alpha
                orig_fn = layer.custom_ingest_fn
                layer.ingest_policy = policy
                layer.ema_alpha = alpha
                if custom_fn is not None:
                    layer.custom_ingest_fn = custom_fn
                layer.ingest(node_ids, values, device)
                layer.ingest_policy = orig_policy
                layer.ema_alpha = orig_alpha
                layer.custom_ingest_fn = orig_fn
            else:
                layer.ingest(node_ids, values, device)

        elif layer_name in self._compute_layers:
            # Compute layer: write into transient observations (REPLACE)
            max_id = node_ids.max().item() + 1
            if layer_name not in self._observations:
                self._observations[layer_name] = torch.zeros(
                    max_id, dtype=torch.float32, device=device
                )
            obs = self._observations[layer_name]
            if max_id > obs.shape[0]:
                new_obs = torch.zeros(max_id, dtype=torch.float32, device=device)
                new_obs[:obs.shape[0]] = obs
                obs = new_obs
                self._observations[layer_name] = obs
            obs[node_ids] = values
        else:
            raise KeyError(f"No layer named '{layer_name}'")

    def clear_observations(self, layer_name: str):
        """Clear transient observations for a compute layer.

        Why: Discards pending observations of a compute layer before they are used; reached through
        `NavigationGraphBuilder.clear_layer_observations`.

        What: Removes the layer's observation tensor from the registry. An unknown name is ignored.

        Args:
            layer_name: Name of the compute layer whose observations are dropped.
        """
        self._observations.pop(layer_name, None)

    def clear_ingested(self, layer_name: str):
        """Clear persistent scores for an external layer.

        Why: Wipes the persistent scores of an external layer; reached through
        `NavigationGraphBuilder.clear_layer_scores`.

        What: Calls `clear()` on the named `ExternalLayer`. A name that is not an external layer is
        ignored.

        Args:
            layer_name: Name of the external layer to clear.
        """
        if layer_name in self._external_layers:
            self._external_layers[layer_name].clear()

    # ── Computation ─────────────────────────────────────────────────────

    def compute_all(self, ctx: GraphContext) -> Tuple[torch.Tensor, List[str]]:
        """Run all layers and return a stacked (N, L+1) score tensor.

        For compute layers: runs ``compute()``, applies observations via
        the layer's ``output_merge_policy``, then consumes (zeros) observations.

        For external layers: reads persistent scores directly.

        The last column is the ``"combined"`` weighted sum (normalized to [0, 1]).

        Returns:
            scores: (N, L+1) float32 tensor on ``ctx.device``.
            names:  List of L+1 strings — layer names in column order,
                    with ``"combined"`` last.
            If N=0 or no layers registered, returns (N, 0) empty tensor
            and empty list.

        Why: Produces the `node_scores` tensor of a `NavGraphResult`: one comparable column per
        layer plus one combined ranking. Called by `NavigationGraphBuilder._get_result` and
        `compute_layers`.

        What: Runs `compute` of every compute layer in registration order; where observations were
        ingested for a layer it reads them at the current node IDs, merges them with
        `_apply_output_merge` and then zeroes them. It then reads the stored scores of every
        external layer. Each column is min-max normalised to [0, 1] over the current nodes, and the
        last column `combined` is the sum of the normalised columns times their weights, normalised
        again. With no nodes or no layers it returns an (N, 0) tensor and an empty list.

        Args:
            ctx: `GraphContext` of the current graph: `node_ids` selects the stored scores and
                observations, `device` hosts the output.

        Returns:
            scores: (N, L + 1) float32 tensor on `ctx.device`: compute layers first, then external
                layers, then `combined`.
            names: List of the L + 1 column names in the same order.
        """
        N = ctx.num_nodes
        L = len(self)

        if N == 0 or L == 0:
            return (torch.empty(N, 0, dtype=torch.float32, device=ctx.device),
                    [])

        columns: List[torch.Tensor] = []
        names: List[str] = []
        combined = torch.zeros(N, dtype=torch.float32, device=ctx.device)

        # ── Compute layers ──
        for name, layer in self._compute_layers.items():
            raw = layer.compute(ctx)

            # Apply observations if any exist for this layer
            if name in self._observations:
                obs = self._observations[name]
                obs_vals = self._read_observations(obs, ctx.node_ids)
                raw = self._apply_output_merge(layer, raw, obs_vals)
                # Consume observations
                obs.zero_()

            raw = self._normalize(raw)
            columns.append(raw)
            names.append(name)
            combined = combined + self._weights[name] * raw

        # ── External layers ──
        for name, layer in self._external_layers.items():
            raw = layer.read(ctx.node_ids, ctx.device)
            raw = self._normalize(raw)
            columns.append(raw)
            names.append(name)
            combined = combined + self._weights[name] * raw

        # Normalize combined to [0, 1]
        combined = self._normalize(combined)
        columns.append(combined)
        names.append("combined")

        scores = torch.stack(columns, dim=1)
        return scores, names

    # ── Private helpers ─────────────────────────────────────────────────

    @staticmethod
    def _normalize(raw: torch.Tensor) -> torch.Tensor:
        """Normalize a (N,) tensor to [0, 1].

        Why: Puts every layer on the same [0, 1] scale before the weighted sum in `compute_all`, so
        that the weights compare like with like.

        What: Min-max scaling: `(raw - min) / (max - min)`. When all values are equal to within 1e-8
        it returns all ones if that value is above 1e-8 and all zeros otherwise.

        Args:
            raw: (N,) float tensor of raw scores with N >= 1.

        Returns:
            normalised: (N,) float tensor in [0, 1] on the same device.
        """
        rmin, rmax = raw.min(), raw.max()
        if rmax - rmin > 1e-8:
            return (raw - rmin) / (rmax - rmin)
        return torch.ones_like(raw) if rmax > 1e-8 else torch.zeros_like(raw)

    @staticmethod
    def _read_observations(obs: torch.Tensor, node_ids: torch.Tensor) -> torch.Tensor:
        """Read observation values for the given node IDs.

        Why: Observations are stored by node ID; `compute_all` needs them in the row order of the
        current nodes.

        What: Gathers `obs` at the node IDs and returns 0 for IDs beyond the tensor's length, which
        are nodes that never received an observation. The result is a copy.

        Args:
            obs: (capacity,) float32 tensor of observations indexed by node ID.
            node_ids: (N,) long tensor of the current node IDs.

        Returns:
            values: (N,) float32 tensor aligned with `node_ids`; 0 means no observation.
        """
        cap = obs.shape[0]
        safe_ids = node_ids.clamp(max=cap - 1)
        out = obs[safe_ids].clone()
        out[node_ids >= cap] = 0.0
        return out

    @staticmethod
    def _apply_output_merge(
        layer: ComputeLayer,
        computed: torch.Tensor,
        obs_vals: torch.Tensor,
    ) -> torch.Tensor:
        """Blend computed scores with observations per the layer's policy.

        Why: Applies a compute layer's `output_merge_policy`, which lets externally observed values
        correct or override what the layer computed.

        What: Treats an observation as present where its value is not 0 and returns the computed
        scores unchanged when none is present. Otherwise COMPUTE_PRIORITY returns the computed
        scores, OBSERVATION_PRIORITY replaces them by the observations where present, BLEND mixes
        the two there with weight `output_merge_beta` on the observation, and CUSTOM returns
        `output_merge_fn(computed, obs_vals)` for all nodes. CUSTOM without a function raises
        `ValueError`.

        Args:
            layer: The `ComputeLayer` whose `output_merge_policy`, `output_merge_beta` and
                `output_merge_fn` are read.
            computed: (N,) float32 tensor returned by the layer's `compute`.
            obs_vals: (N,) float32 tensor of observations aligned with `computed`; 0 = no
                observation.

        Returns:
            merged: (N,) float32 tensor of the scores to normalise; the same object as `computed`
                when nothing was merged.
        """
        has_obs = obs_vals != 0
        if not has_obs.any():
            return computed

        policy = layer.output_merge_policy
        if policy == OutputMergePolicy.COMPUTE_PRIORITY:
            return computed
        elif policy == OutputMergePolicy.OBSERVATION_PRIORITY:
            out = computed.clone()
            out[has_obs] = obs_vals[has_obs]
            return out
        elif policy == OutputMergePolicy.BLEND:
            beta = layer.output_merge_beta
            out = computed.clone()
            out[has_obs] = beta * obs_vals[has_obs] + (1 - beta) * computed[has_obs]
            return out
        elif policy == OutputMergePolicy.CUSTOM:
            if layer.output_merge_fn is None:
                raise ValueError(
                    f"Layer '{layer.name}' uses CUSTOM output merge but "
                    f"output_merge_fn is None"
                )
            return layer.output_merge_fn(computed, obs_vals)
        return computed


# ── Backwards compatibility ─────────────────────────────────────────────
# ExplorationLayer inherits from ComputeLayer (was GraphLayer).
GraphLayer = ComputeLayer
