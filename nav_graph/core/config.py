"""Configuration and constants for navigation graph generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


# ── Node type encoding ──────────────────────────────────────────────────────
# Node type code 0, `unknown`. Nothing in the GPU pipeline assigns it (the local generator emits 1,
# the frontier step writes 1 or 2); it occurs only in the two name maps below and when a caller
# passes 0 to `add_node` / `add_nodes`.
NODE_TYPE_UNKNOWN = 0
# Node type code 1: an ordinary sampled waypoint in free space. Every node the local generators emit
# has this type, and a frontier node is demoted to it.
NODE_TYPE_FREE_SPACE = 1
# Node type code 2: a node labelled as an exploration frontier by `NavigationGraphBuilder`. Stored
# in `GlobalGraphGenerator._global_node_types` and returned as `NavGraphResult.node_types`.
NODE_TYPE_FRONTIER = 2

# Maps the three type codes to the names `unknown`, `free_space`, `frontier`. Re-exported by
# `nav_graph.core` and read nowhere else in the repository.
NODE_TYPE_TO_STR: Dict[int, str] = {
    NODE_TYPE_UNKNOWN: "unknown",
    NODE_TYPE_FREE_SPACE: "free_space",
    NODE_TYPE_FRONTIER: "frontier",
}

# The inverse map, name to code. Re-exported by `nav_graph.core` and read nowhere else in the
# repository.
STR_TO_NODE_TYPE: Dict[str, int] = {v: k for k, v in NODE_TYPE_TO_STR.items()}


@dataclass
class FrontierConfig:
    """Configuration for GPU frontier detection.

    What: Settings of the frontier step of `NavigationGraphBuilder`: how `FrontierDetector` finds
    frontier cells in the 2-D occupancy grid, how they are clustered and snapped onto graph nodes,
    which filters demote frontier nodes, and (field `mode`) whether the 3-D frontier voxels of the
    TARE port (`nav_graph/mapping/frontier3d.py`; TARE is the reference exploration planner) filter,
    replace or score those labels. `FrontierDetector` reads only the first six fields, the builder
    reads the rest. A different class of the same name in `nav_graph/mapping/frontier3d.py`
    configures the voxel extraction itself.
    """

    # Half-width in cells of the square window (2k+1 cells a side) that the frontier kernel scans
    # around each unknown cell; read by `FrontierDetector`. An unknown cell closer than this to the
    # grid edge counts its out-of-grid neighbours as occupied.
    kernel_size: int = 5
    """Half-width of the neighbourhood window around each cell."""

    # An unknown cell is a frontier only if at least this fraction of the window's (2k+1)^2 - 1
    # neighbours is free. Turned into a whole count (at least 1) once in
    # `FrontierDetector.__init__`, so changing the field afterwards has no effect.
    min_free_fraction: float = 0.15
    """Minimum fraction of free neighbours (relative to window area)."""

    # The same rule for unknown neighbours: at least this fraction of the window's neighbours must
    # be unknown, so a small unknown hole inside free space is not a frontier. Also fixed when the
    # `FrontierDetector` is built.
    min_unknown_fraction: float = 0.15
    """Minimum fraction of unknown neighbours."""

    # Most positions in the window that may be neither free nor unknown (occupied cells and
    # positions outside the grid). With 0, one occupied cell anywhere in the window disqualifies the
    # cell, so no frontier is reported within `kernel_size` cells of an obstacle or of the grid
    # edge.
    max_occupied_neighbours: int = 0
    """Maximum occupied neighbours allowed for a cell to be a frontier."""

    # Bin size in metres of `FrontierDetector.cluster_frontiers`: raw frontier cells are grouped by
    # the world-aligned square bin of this size and each bin gives one centroid. It is not an
    # enforced spacing: centroids of neighbouring bins can be closer than this.
    minimum_distance_between_frontiers: float = 0.1
    """Grid-binning cell size for clustering raw frontiers."""

    # `cluster_frontiers` drops a bin that holds fewer raw frontier cells than this; a larger value
    # suppresses small frontier patches.
    minimum_points_in_cluster: int = 2
    """Minimum raw frontier points per cluster to keep."""

    # Largest xy distance in metres at which a clustered frontier (grid and filter mode) or a TARE
    # voxel (tare mode) labels its nearest node as frontier; farther ones label nothing. Keypose
    # nodes (nodes added at the robot's own poses) are never chosen. Read in the builder's
    # `_snap_to_nodes` and `_tare_votes`.
    frontier_to_graph_distance_threshold: float = 0.7
    """Max distance (m) to snap a clustered frontier onto the nearest graph node."""

    # Degree filter of `NavigationGraphBuilder._filter_frontiers`: a frontier node with more than
    # this many edges (every active edge counts) is demoted to free space. Part of the default
    # filter set in grid and filter mode only.
    max_edge_connectivity: int = 8
    """Frontier nodes with degree > this are demoted to free_space."""

    # Whether the default filter set (grid and filter mode with `node_filters` None) includes the
    # angular-gap filter. Ignored when `node_filters` is given, and in tare and utility mode.
    use_angular_gap_filter: bool = True
    """If True, apply angular gap filter after the edge connectivity filter.
    Demotes frontiers whose neighbors cover more than (360 - angular_gap_min_gap_deg)
    degrees around them, indicating the node is interior, not at a boundary."""

    # Angular-gap filter: other graph nodes within this xy distance in metres of a frontier node
    # count as its neighbours.
    angular_gap_radius: float = 2.0
    """Radius (m) to search for neighboring nodes around each frontier."""

    # Angular-gap filter: a frontier node keeps its label only if the largest angle between the
    # directions to consecutive neighbours is at least this many degrees; a smaller largest gap
    # means neighbours surround it and it is demoted to free space. A node with no neighbour in
    # range is kept.
    angular_gap_min_gap_deg: float = 150.0
    """Minimum largest angular gap (degrees) for a node to remain a frontier.
    If the biggest gap in neighbor directions is smaller than this, the node
    is considered surrounded and demoted. 180 = neighbors must leave at least
    half the circle uncovered."""

    # Odom filter: a frontier node closer than this xy distance in metres to any of the last 500
    # robot positions (recorded by `update(robot_xy=...)` and `record_robot_position`) is demoted to
    # free space.
    odom_proximity_threshold: float = 1.0
    """Frontiers within this distance (m) of any visited position are removed."""

    # ── Frontier source: which frontiers label graph nodes ──
    # Which source labels nodes as frontier in `NavigationGraphBuilder.update`: `grid` (2-D frontier
    # cells, clustered and snapped to nodes), `filter` (the same cells, kept only near a TARE
    # frontier voxel), `tare` (voxels vote for their nearest node), `utility` (frontier where a node
    # sees at least `utility_min` voxels).
    mode: str = "grid"
    """``"grid"`` (default, the behaviour above): 2-D frontier cells of the input map, clustered and snapped onto
    nodes; a label lasts until a merge re-observes the node. ``"filter"``: the same 2-D cells, but a cell survives
    only if one of TARE's 3-D frontier voxels (``update(frontiers_3d=...)``) lies within ``tare_match_xy`` in xy.
    ``"tare"``: the TARE voxels label nodes directly (each voxel votes for its nearest node); the 2-D detector only
    feeds ``NavGraphResult.frontiers``. In filter / tare mode labels are re-derived inside TARE's box whenever new
    TARE frontiers arrive, and left untouched by updates without them (see ``NavigationGraphBuilder.update``).
    ``"utility"``: no snapping. Every node gets a frontier utility = the number of TARE frontier voxels it can see
    (``nav_graph.mapping.visibility``: within ``utility_range`` in xy, inside ``tare_z_band`` of its ground, no
    OCCUPIED voxel of ``update(occupancy_3d=...)`` on the line from ``utility_eye_height`` above it); recomputed inside
    TARE's box whenever new TARE frontiers arrive, kept outside it; 0 for good once the robot has passed within
    ``utility_visit_radius`` (visited). ``node_type`` = frontier where utility >= ``utility_min``;
    ``NavGraphResult.frontier_utility`` carries the counts. ``node_filters`` do not apply."""

    # Filter mode: a 2-D frontier cell survives only if a TARE frontier voxel lies within this xy
    # distance in metres. A remembered frontier node inside TARE's box but outside this update's 2-D
    # map survives if a voxel lies within this plus `frontier_to_graph_distance_threshold`.
    tare_match_xy: float = 1.0
    """filter mode: max xy distance (m) from a 2-D frontier cell to the nearest TARE frontier voxel for the cell to
    survive. A remembered frontier node inside TARE's box but outside this update's 2-D map survives if a voxel lies
    within ``tare_match_xy + frontier_to_graph_distance_threshold`` (the farthest a fresh label can be from one)."""

    # `(lo, hi)` in metres, applied only with `input_type="elevation_map"`: a voxel votes for a node
    # (tare mode) or is counted for it (utility mode) only when `lo <= voxel_z - node_z <= hi`.
    # Costmap nodes have z = 0, so the band is skipped there. `lo > hi` raises `ValueError`.
    tare_z_band: tuple = (-1.0, 2.0)
    """tare mode, ``input_type="elevation_map"`` only: a voxel votes only for nodes with
    ``lo <= voxel_z - node_z <= hi`` (m). Costmap input has node z = 0, so z is ignored there."""

    # Tare mode: a node becomes a frontier when at least this many voxels have it as their nearest
    # node within `frontier_to_graph_distance_threshold`.
    tare_min_votes: int = 1
    """tare mode: a node becomes a frontier when at least this many voxels chose it. The voxel -> node snap distance
    is ``frontier_to_graph_distance_threshold`` (xy)."""

    # True keeps the frontier labels (utility mode: the utility values) of nodes outside the box
    # TARE searched in this update (`frontiers_3d_box`), the graph's memory of frontiers TARE no
    # longer looks at. False clears every label, or zeroes every utility, outside the box.
    tare_keep_outside_box: bool = True
    """filter / tare mode: keep frontier labels on nodes outside TARE's extraction box (graph memory of frontiers
    TARE no longer searches). False clears every label not confirmed by the current TARE frontiers."""

    # Utility mode: a frontier voxel counts for a node only within this xy distance in metres
    # (`max_range` of `nav_graph.mapping.visibility.visible_counts`).
    utility_range: float = 15.0
    """utility mode: max xy distance (m) from a node to a frontier voxel it can see. TARE's coverage model uses
    ``kSensorRange`` (7.5 m indoor, 15 m campus) for its 30-48 m viewpoint lattice and covers farther frontiers with
    its global layer; graph nodes do both jobs, and on the indoor replay 15 m reached 79-85 % of TARE's clusters
    (7.5 m: 49-63 %, 30 m: 79-88 %)."""

    # Utility mode: height in metres above the node's z from which the line of sight to each voxel
    # is traced (the sensor height).
    utility_eye_height: float = 0.75
    """utility mode: line-of-sight origin above the node's z (m); the dev-env sensor height (TARE's viewpoint height)."""

    # Utility mode: a node within this xy distance in metres of any stored point of the robot's
    # trajectory is marked visited for good (per node ID) and its utility stays 0.
    utility_visit_radius: float = 1.5
    """utility mode: a node within this xy distance (m) of the robot's trajectory is visited and keeps utility 0 for
    good. Half the 3 m node spacing (= the merge radius): the robot stood on the node. TARE zeroes viewpoints within
    ``kNeighborRange`` 3 m of its visited positions."""

    # Utility mode: spacing in metres of the stored trajectory. Each new robot position is joined to
    # the previous one by interpolated points at most this far apart; a move shorter than a tenth of
    # it is not stored.
    utility_visit_step: float = 0.5
    """utility mode: the trajectory is stored as positions at most this far apart (m), interpolated between updates."""

    # Utility mode: a node is typed frontier when its utility (number of visible voxels) is at least
    # this, and free space otherwise; re-derived at every update.
    utility_min: float = 1.0
    """utility mode: ``node_type`` = frontier where utility >= this (visible voxels)."""

    # Tuple of `odom`, `degree`, `angular_gap`: the filters that demote frontier nodes after
    # labelling, used as given in grid, filter and tare mode. `None` takes the default: all three in
    # grid and filter mode (angular gap only if `use_angular_gap_filter`), odom alone in tare mode.
    # Utility mode runs none.
    node_filters: tuple | None = None
    """Which node-level filters run after marking: any of ``"odom"`` (``odom_proximity_threshold``), ``"degree"``
    (``max_edge_connectivity``), ``"angular_gap"``. ``None`` = per-mode default: grid / filter run odom + degree +
    angular gap (the last only if ``use_angular_gap_filter``), exactly as before; tare runs odom only. An explicit
    tuple is used as given in every mode (``use_angular_gap_filter`` is then ignored)."""

    def __post_init__(self):
        """Why: Reports a mistyped frontier setting when the config is built, not later inside an
        update.

        What: Raises `ValueError` if `mode` is not one of `grid`, `filter`, `tare`, `utility`, if
        `node_filters` names anything other than `odom`, `degree`, `angular_gap`, or if
        `tare_z_band` has `lo > hi`. No other field is checked.
        """
        if self.mode not in ("grid", "filter", "tare", "utility"):
            raise ValueError(f"FrontierConfig.mode must be 'grid', 'filter', 'tare' or 'utility', got {self.mode!r}")
        if self.node_filters is not None:
            bad = set(self.node_filters) - {"odom", "degree", "angular_gap"}
            if bad:
                raise ValueError(f"FrontierConfig.node_filters: unknown filters {sorted(bad)}")
        lo, hi = self.tare_z_band
        if lo > hi:
            raise ValueError(f"FrontierConfig.tare_z_band must be (lo, hi) with lo <= hi, got {self.tare_z_band}")


@dataclass
class ExplorationConfig:
    """Configuration for the built-in exploration scoring layer.

    What: Weights and scales of the built-in `ExplorationLayer` (`nav_graph/core/exploration.py`),
    which scores every node from three sub-scores: unknown space around the node, alignment with the
    robot's heading and closeness to the robot. `NavigationGraphBuilder` passes
    `NavGraphConfig.exploration` to that layer; nothing else reads these fields.
    """

    # Half-width in metres of the square window around each node in which unknown cells of the
    # latest occupancy grid are counted; converted to `max(int(radius / resolution), 1)` cells.
    info_gain_radius: float = 2.0
    """Radius (m) around each node to count unknown cells for information gain."""

    # The `scale` in the distance sub-score `1 / (1 + scale * d)`, where `d` is the straight-line xy
    # distance in metres from the robot to the node; a larger value makes the score fall off faster
    # with distance.
    distance_penalty_scale: float = 1.0
    """Controls how steeply distance penalizes scores (higher = stronger penalty)."""

    # Multiplies the yaw sub-score (1 for a node straight ahead of the robot, 0 for one straight
    # behind) in the weighted sum.
    yaw_alignment_weight: float = 1.0
    """Weight of yaw-alignment sub-score in the exploration layer."""

    # Multiplies the information-gain sub-score (fraction of unknown cells in the window, 0 to 1) in
    # the weighted sum.
    info_gain_weight: float = 1.0
    """Weight of information-gain sub-score in the exploration layer."""

    # Multiplies the distance sub-score in the weighted sum. That sub-score is larger for nearer
    # nodes, so a positive weight favours near nodes and a negative one favours far nodes.
    distance_weight: float = 0.5
    """Weight of distance sub-score (negative = penalty) in the exploration layer."""

    # Added to the raw score of every frontier node, before `GraphLayerRegistry.compute_all`
    # rescales the layer's scores to the range 0 to 1.
    frontier_bonus: float = 2.0
    """Additive bonus applied to frontier nodes before normalization."""


@dataclass
class ElevationMapConfig:
    """Configuration for elevation-map-based traversability extraction.

    What: Thresholds for turning an elevation map into traversable, non-traversable and unknown
    cells when `NavigationGraphBuilder.update` gets `input_type="elevation_map"` without a ready
    traversability map (`_compute_traversability`). The batched builder fills the same class from
    its own `elevation_*` fields and passes it to
    `nav_graph.batch.elevation.batched_traversability`.
    """

    # Sigma, in cells, of the Gaussian smoothing applied to the elevation (unknown cells are left
    # out of the average) before the height and slope tests.
    gaussian_sigma: float = 0.5
    """Sigma for Gaussian smoothing of the elevation map."""

    # Side length in cells of the square window whose highest minus lowest smoothed height is the
    # local height difference. The batched version raises on an even value.
    window_size: int = 5
    """Window size for local height variation filter."""

    # A cell is traversable only if the height difference inside its window is below this many
    # metres.
    max_height_diff: float = 0.2
    """Maximum local height difference (m) for traversability."""

    # A cell is traversable only if the gradient magnitude of the smoothed elevation is below this.
    # The gradient is taken per cell, not per metre, so the value is a height change in metres
    # between neighbouring cells and its meaning changes with the map resolution.
    max_slope: float = 0.5
    """Maximum slope magnitude for traversability."""

    # Traversable cells within this many cells of the map edge are set to unknown; non-traversable
    # cells there stay as they are. 0 turns it off.
    border_cells: int = 10
    """Number of border cells to mark as unknown in traversability."""


@dataclass
class NavGraphConfig:
    """Full configuration for the NavigationGraphBuilder. In meters(m)

    What: The single configuration object of `NavigationGraphBuilder`. Its `_setup` copies the
    local-graph fields into the config of the GPU waypoint generator (`WaypointGraphGeneratorGPU`)
    and the `global_*` fields into `GlobalGraphGenerator`, and hands `frontier`, `exploration` and
    `elevation_map` to the frontier step, the exploration layer and the traversability step.
    Distances are in metres; several fields are read by nothing in this pipeline, and each of those
    says so.
    """

    # ── Local graph params ──
    # Read nowhere: `NavigationGraphBuilder._setup` does not forward it and the GPU local generator
    # has no skeleton stage. Callers such as `explore_node.py` set and log it; the CPU generators
    # and the batched builder have a field of this name in their own config classes.
    skeleton_sample_distance: float = 1.25
    # Multiplier on `safety_distance`: every cell closer than `factor * safety_distance` to a
    # non-free cell or to the map border lies in the inflated zone, where no node is placed;
    # boundary nodes are sampled along the zone's edge. Must be above 1.0 (the local generator's
    # config raises otherwise).
    boundary_inflation_factor: float = 1.2
    # Spacing in metres of the nodes sampled along the edge of the inflated zone. Default path: a
    # random subset of the edge pixels, thinned so nodes are at least `max(this,
    # merge_node_distance)` apart. With `structured_boundary_sampling`: every `int(this /
    # resolution)`-th pixel along each traced contour.
    boundary_sample_distance: float = 1.0
    # Native mode: interior nodes are added (at most 12 passes) until every safe free cell is within
    # this many metres of a node or of the inflated zone, new nodes at least `max(this / 2,
    # merge_node_distance)` apart. It is also the lattice pitch in uniform mode and on a map that is
    # free everywhere.
    free_space_sampling_threshold: float = 1.0
    # Local stage: with `prune_graph` on, a sampled node closer than this many metres to an earlier
    # node of the same frame is dropped; it is also the floor of the spacing used when sampling
    # boundary and interior nodes. The merge into the global graph uses `global_merge_distance`
    # instead.
    merge_node_distance: float = 0.5
    # Read nowhere: not forwarded by `NavigationGraphBuilder._setup` (the GPU local generator builds
    # no edges, so it has no small sub-graph to drop). The CPU generators and the batched builder
    # have their own field of this name.
    min_subgraph_length: float = 0.50
    # Read nowhere: not forwarded by `NavigationGraphBuilder._setup`, and the GPU local generator
    # has no skeleton stage whatever the value. `explore_node.py` and two scripts in
    # `scripts/deploy/` set it to True without effect.
    use_skeleton_graph: bool = False
    # `native`: nodes come from the boundary and free-space stages. `uniform`: one world-anchored
    # lattice of `free_space_sampling_threshold` pitch over safe free cells replaces both (the
    # ARiADNE-style condition), so every window samples the same world positions. Not validated: any
    # other string behaves as `native`.
    sampling_mode: str = "native"           # "native" | "uniform" (world-anchored lattice, ARiADNE-style)
    # Native mode: turns the boundary stage (nodes along the edge of the inflated zone) on or off.
    use_boundary_sampling: bool = True
    # Native mode: turns the free-space stage (interior nodes that cover the remaining free cells)
    # on or off.
    use_free_space_sampling: bool = True
    # Read nowhere: not forwarded by `NavigationGraphBuilder._setup`. A field of the same name in
    # `waypoint_graph_generator_nvidia_base.py` adds Delaunay shortcut edges in that CPU generator
    # only.
    use_delaunay_shortcuts: bool = True
    # Whether the local generator drops nodes that lie within `merge_node_distance` of an earlier
    # node of the same frame.
    prune_graph: bool = True
    # True: boundary nodes are placed by tracing each contour of the inflated zone on the CPU and
    # taking pixels at a fixed step along it. False: a random subset of the boundary pixels chosen
    # on the GPU, different from call to call.
    structured_boundary_sampling: bool = False
    # Robot clearance in metres. Multiplied by `boundary_inflation_factor` it gives the width of the
    # no-node zone around every non-free cell; on a map that is free everywhere it is the margin
    # kept from the map border.
    safety_distance: float = 0.03
    # For uint8 input to the local generator: a cell is free when its value is above this. `update`
    # hands the generator a map that is 255 for free and 0 otherwise, so the value only matters for
    # `build_from_image` with grey levels; int8 grids ignore it.
    occupancy_threshold: int = 127

    # Elevation-map input only: radius in cells of a minimum filter (window `2r + 1`, unknown cells
    # ignored) applied to the elevation before each node's z is read from it, which pulls node
    # heights down to the lowest nearby surface. 0 turns it off.
    elevation_min_filter_radius: int = 0
    """Radius (cells) of a NaN-aware min-filter applied to the elevation map
    before per-node Z is sampled (elevation_map mode only). Snaps node Z to the
    lowest plausible surface, countering grazing-angle LiDAR bias on boundary
    nodes. Kernel is ``2*r + 1``; 0 disables."""

    # ── Global graph merge params ──
    # Passed as `GlobalGraphGenerator.merge_distance`: a new local node within this 3-D distance in
    # metres of an existing sampled node takes that node's ID and position instead of becoming a new
    # node.
    global_merge_distance: float = 0.4
    """Max world-distance (m) to consider two free-space nodes the same when merging."""

    # Passed to `GlobalGraphGenerator`, which only checks at every merge that it lies between 0 and
    # 1 (`ValueError` otherwise). No code drops unseen nodes, so the value changes nothing: nodes
    # stay until they are removed explicitly.
    retention_factor: float = 1.0
    """How long unseen nodes persist (0.0 → drop immediately, 1.0 → keep forever)."""

    # Passed as `GlobalGraphGenerator.boundary_increment`, which nothing reads: a leftover of the
    # older boundary-probability feature.
    global_boundary_increment: float = 0.2
    """How much to increment obstacle probability when a boundary node is re-observed."""

    # Passed as `GlobalGraphGenerator.boundary_decay`, read only by `_decay_boundaries`, which
    # nothing calls: no effect.
    global_boundary_decay: float = 0.9
    """How quickly unseen obstacle probabilities decay each frame."""

    # Passed as `GlobalGraphGenerator.boundary_cell_size`, read only by the unused
    # boundary-probability helpers and by `debug_visualize`: no effect on the graph.
    global_boundary_cell_size: float = 0.05
    """Cell size (m) for boundary probability tracking grid."""

    # Passed as `GlobalGraphGenerator.max_connections`: the most edges a sampled node may have to
    # other sampled nodes. Enforced when edges are re-selected on prune frames and in `add_edges`;
    # edges that touch a keypose node are not counted.
    global_max_connections: int = 15
    """Maximum degree (edges) per node in the global graph."""

    # Passed as `GlobalGraphGenerator.pruning_frequency`: the degree cap is enforced on every N-th
    # merge. In between, new edges are appended as they come, so a node can exceed
    # `global_max_connections` until the next prune; 1 enforces it on every frame.
    global_pruning_frequency: int = 6
    """Prune redundant edges every N frames."""

    # Passed as `GlobalGraphGenerator.max_candidate_edge_distance`: an edge is proposed only between
    # a node of the current frame and a sampled node closer than this 3-D distance in metres, so it
    # is the longest edge the merge creates.
    global_max_candidate_edge_distance: float = 0.8
    """Max distance (m) to consider two nodes for a new edge connection."""

    # Passed as `GlobalGraphGenerator.max_candidate_edge_search_distance`: only global nodes within
    # this many metres of the centroid of the current frame's nodes are considered as edge partners.
    # Nothing checks it against the window size: too small a value leaves nodes near the window
    # corners without some partners.
    global_max_candidate_edge_search_distance: float = 10.0
    """Search radius (m) around local nodes for candidate edges."""

    # ── Frontier detection ──
    # The `FrontierConfig` given to `FrontierDetector` and read by the builder's frontier labelling
    # and node filters.
    frontier: FrontierConfig = field(default_factory=FrontierConfig)

    # ── Exploration scoring ──
    # The `ExplorationConfig` given to the built-in `ExplorationLayer`, which the builder registers
    # with weight 1.0.
    exploration: ExplorationConfig = field(default_factory=ExplorationConfig)

    # ── Elevation map ──
    # The `ElevationMapConfig` used to compute traversability when
    # `update(input_type="elevation_map")` is called without a `traversability` array.
    elevation_map: ElevationMapConfig = field(default_factory=ElevationMapConfig)

    # ── Device ──
    # Read nowhere: the builder creates its tensors on `cuda` literally and `GlobalGraphGenerator`
    # picks CUDA whenever it is available, so setting `cpu` does not move the pipeline to the CPU.
    device: str = "cuda"
    """'cuda' or 'cpu'. GPU is required for frontier detection kernels."""
