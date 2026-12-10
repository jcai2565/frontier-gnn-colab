"""High-level API for GPU-accelerated navigation graph generation.

This module wraps the local waypoint graph generator and global graph
assembler together with GPU frontier detection into a single, easy-to-use class.

Usage::

    from nav_graph import NavigationGraphBuilder

    builder = NavigationGraphBuilder()

    # Feed occupancy grids (e.g. from a simulator or ROS costmap)
    result = builder.update(occupancy_grid, resolution=0.05, origin_x=0.0, origin_y=0.0)

    # Or with an elevation map (produces a 3D graph):
    result = builder.update(elevation, resolution=0.04, origin_x=cx, origin_y=cy,
                            input_type="elevation_map")

    # Or build a one-shot graph from a single image
    result = builder.build_from_occupancy_grid(grid, resolution=0.05)

    # Access results
    print(result.num_nodes, result.num_frontiers)
    positions = result.node_positions          # (N,3) GPU tensor
    adj = result.to_adjacency_tensor()         # (N,N) adjacency matrix
    pyg_data = result.to_pyg()                 # PyG Data object for GNNs
"""

from __future__ import annotations

import logging
import math
import time
from typing import Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

from nav_graph.core.waypoint_graph_generator_gpu import (
    WaypointGraphGeneratorGPU,
    WaypointGraphGeneratorConfig,
)
from nav_graph.core.global_graph_generator import GlobalGraphGenerator

from nav_graph.core.frontier_detector import FrontierDetector
from nav_graph.core.config import NavGraphConfig, ElevationMapConfig
from nav_graph.core.graph_result import NavGraphResult
from nav_graph.core.graph_layer import (
    ComputeLayer, ExternalLayer, GraphLayerRegistry, GraphContext,
    MergePolicy, MergeFn,
)
from nav_graph.core.exploration import ExplorationLayer


class NavigationGraphBuilder:
    """Incremental GPU navigation graph builder with frontier detection.

    Wraps three components:
      1. **FrontierDetector** — CUDA kernel-based frontier identification
      2. **WaypointGraphGeneratorGPU** — local graph from occupancy image
      3. **GlobalGraphGenerator** — GPU merge of local graphs over time

    Args:
        config: Full configuration. If None, sensible defaults are used.

    What: The library's single-environment front end: it owns the 2-D frontier detector, the
    per-frame node sampler, the persistent global graph (`global_builder`, a `GlobalGraphGenerator`)
    and the registry of scoring layers, and runs them in order in `update()`. It also keeps the
    state that spans frames: the last 500 robot positions, the per-node-ID utility and visited flags
    of the utility frontier mode, and the last grid for the layers. Planners and tests reach the
    graph storage directly through `global_builder`.
    """

    def __init__(self, config: NavGraphConfig | None = None):
        """Why: Creates a builder that is ready for `update()`; every user of the single-environment
        library starts here.

        What: Stores `config` (a default `NavGraphConfig` when None) and calls `_setup`, which
        builds the three components and the layer registry and creates the CUDA context.

        Args:
            config: `NavGraphConfig` with the sampling, merge, frontier, exploration and elevation
                settings; None uses the defaults. The object is kept by reference as `self.config`.
        """
        self.config = config or NavGraphConfig()
        self._setup()

    def _setup(self):
        """Why: Builds all state from `self.config`; shared by `__init__` and `reset()` so that a reset
        builder equals a new one.

        What: Creates the `FrontierDetector` from `config.frontier`, the `WaypointGraphGeneratorGPU`
        from twelve sampler fields (`boundary_inflation_factor`, `boundary_sample_distance`,
        `free_space_sampling_threshold`, `merge_node_distance`, `safety_distance`,
        `occupancy_threshold`, `use_boundary_sampling`, `use_free_space_sampling`, `sampling_mode`,
        `structured_boundary_sampling`, `prune_graph`, `elevation_min_filter_radius`) and, after a
        one-tensor CUDA warm-up, the `GlobalGraphGenerator` from `retention_factor` and the eight
        `global_*` fields. It then empties the odom history (capacity 500), the frontier statistics,
        the utility-mode tables and trajectory and the frame counter, and installs a new layer
        registry that holds only `ExplorationLayer(config.exploration)` with weight 1. The sampler
        and merge values are copied into the components, so editing `config` afterwards does not
        reach them until the next `reset()`, whereas `config.frontier` and `config.exploration` are
        shared by reference.

        Outputs:
            builder state (in place): `frontier_detector`, `local_generator`, `global_builder`,
                `_layer_registry` and all per-run state, newly created.
        """
        cfg = self.config

        # Frontier detector (GPU kernels)
        logger.info("Initializing FrontierDetector (CUDA kernels)...")
        self.frontier_detector = FrontierDetector(cfg.frontier)
        logger.info("FrontierDetector ready.")

        # GPU-native local graph generator
        logger.info("Initializing WaypointGraphGeneratorGPU...")
        local_cfg = WaypointGraphGeneratorConfig(
            boundary_inflation_factor=cfg.boundary_inflation_factor,
            boundary_sample_distance=cfg.boundary_sample_distance,
            free_space_sampling_threshold=cfg.free_space_sampling_threshold,
            merge_node_distance=cfg.merge_node_distance,
            safety_distance=cfg.safety_distance,
            occupancy_threshold=cfg.occupancy_threshold,
            use_boundary_sampling=cfg.use_boundary_sampling,
            use_free_space_sampling=cfg.use_free_space_sampling,
            sampling_mode=getattr(cfg, "sampling_mode", "native"),
            structured_boundary_sampling=cfg.structured_boundary_sampling,
            prune_graph=cfg.prune_graph,
            elevation_min_filter_radius=cfg.elevation_min_filter_radius,
        )
        self.local_generator = WaypointGraphGeneratorGPU(config=local_cfg)
        logger.info("WaypointGraphGeneratorGPU ready.")

        # Global graph assembler (GPU tensors)
        logger.info("Initializing GlobalGraphGenerator (first CUDA context init — may take a while)...")
        t_gg = time.perf_counter()
        logger.info("  Checking torch.cuda.is_available()...")
        cuda_ok = torch.cuda.is_available()
        logger.info(f"  CUDA available: {cuda_ok} ({(time.perf_counter()-t_gg)*1000:.0f} ms)")
        if cuda_ok:
            logger.info("  Warming up CUDA context (first tensor allocation)...")
            t_warm = time.perf_counter()
            _ = torch.zeros(1, device="cuda")
            logger.info(f"  CUDA context ready ({(time.perf_counter()-t_warm)*1000:.0f} ms)")
        self.global_builder = GlobalGraphGenerator(
            merge_distance=cfg.global_merge_distance,
            retention_factor=cfg.retention_factor,
            boundary_increment=cfg.global_boundary_increment,
            boundary_decay=cfg.global_boundary_decay,
            boundary_cell_size=cfg.global_boundary_cell_size,
            max_connections=cfg.global_max_connections,
            pruning_frequency=cfg.global_pruning_frequency,
            max_candidate_edge_distance=cfg.global_max_candidate_edge_distance,
            max_candidate_edge_search_distance=cfg.global_max_candidate_edge_search_distance,
        )
        logger.info(f"GlobalGraphGenerator ready (total {(time.perf_counter()-t_gg)*1000:.0f} ms).")

        # Odometry history for frontier filtering
        self._odom_history: list[Tuple[float, float]] = []
        self._max_odom_history = 500
        self.last_frontier_stats: dict = {}      # counts of the last update's frontier step (see update())
        # utility mode: per node id (ids are never reused) the frontier utility and the sticky visited flag, and the
        # robot's trajectory as positions <= utility_visit_step apart (GPU)
        self._utility_by_id: Optional[torch.Tensor] = None
        self._visited_by_id: Optional[torch.Tensor] = None
        self._visit_xy: Optional[torch.Tensor] = None
        self._frame_count = 0

        # Graph layer registry — default exploration layer
        self._layer_registry = GraphLayerRegistry()
        self._layer_registry.add(ExplorationLayer(cfg.exploration), weight=1.0)

        # Per-frame state for layer computation
        self._last_robot_yaw: Optional[float] = None
        self._last_grid: Optional[np.ndarray] = None
        self._last_resolution: Optional[float] = None
        self._last_origin: Optional[Tuple[float, float]] = None

    # ══════════════════════════════════════════════════════════════════════
    #  PUBLIC API
    # ══════════════════════════════════════════════════════════════════════

    def update(
        self,
        grid: np.ndarray,
        resolution: float,
        origin_x: float,
        origin_y: float,
        robot_xy: Optional[Tuple[float, float]] = None,
        robot_yaw: Optional[float] = None,
        detect_frontiers: bool = True,
        input_type: str = "costmap",
        traversability: Optional[np.ndarray] = None,
        compute_layers: bool = True,
        frontiers_3d: Optional[torch.Tensor] = None,
        frontiers_3d_box: Optional[tuple] = None,
        occupancy_3d=None,
    ) -> NavGraphResult:
        """Process one frame and update the global graph.

        Args:
            grid: The input map array. All frames are right-handed with z up
                (`REP 103 <https://www.ros.org/reps/rep-0103.html>`_).
                Interpretation depends on ``input_type``:

                - ``"costmap"``: (H, W) int8 — -1=unknown, 0=free, 100=occupied.
                  `nav_msgs/OccupancyGrid <https://docs.ros2.org/latest/api/nav_msgs/msg/OccupancyGrid.html>`_
                  convention: row ↔ +y, col ↔ +x, so cell [0, 0] is the
                  min-x/min-y (bottom-left) corner of the map.
                - ``"elevation_map"``: (H, W) float32 — elevation in meters,
                  NaN = unknown.
                  `grid_map <https://github.com/ANYbotics/grid_map#conventions--definitions>`_
                  message layout, unpacked as ``reshape(dim[0].size, dim[1].size)``:
                  row ↔ -y, col ↔ -x (180° rotation of the costmap orientation),
                  so cell [0, 0] is the max-x/max-y corner — the upper-left
                  cell in grid_map's x-up/y-left convention figure.

                  This is the **transpose** of grid_map's native ``Index``
                  (row ↔ -x, col ↔ -y), because grid_map messages are
                  column-major (Eigen order): ``dim[0] = "column_index"`` and
                  the payload is the native matrix transposed, so unpacking in
                  dim order swaps the axes back. Hence the plain 180° rotation
                  below is right and no transpose is needed.

            resolution: Meters per cell.
            origin_x, origin_y: World-frame origin. Cell coords refer to cell centers.

                - Costmap mode: outer corner of cell [0, 0], i.e. the map's
                  bottom-left: ``x = origin_x + (col + 0.5) * resolution``,
                  same for y/row.
                - Elevation map mode: **center** of the map (grid_map ``position``).

            robot_xy: (x, y) robot position for odom-based frontier filtering.
            robot_yaw: Robot heading in radians (0 = +x, pi/2 = +y).
            detect_frontiers: Whether to run frontier detection (default True).
            input_type: ``"costmap"`` (default) or ``"elevation_map"``.

                - ``"costmap"``: standard 2D pipeline, all Z values are 0.
                - ``"elevation_map"``: computes traversability, converts it
                  to occupancy format, runs the same frontier kernel, and
                  assigns Z values from the elevation map — producing a 3D
                  graph.

            traversability: (H, W) float32 — pre-computed traversability
                (only used when ``input_type="elevation_map"``).
                NaN=unknown, 0=occupied, [0.5,1]=free.
                If None, traversability is computed from the elevation map.
            compute_layers: Whether to run layer score computation at the end
                of this frame (default True).  Set to False if you plan to
                ingest observations and call ``compute_layers()`` manually.
            frontiers_3d: (K, 3) or (K, 4) float tensor (x, y, z[, cluster id]),
                CUDA or CPU — TARE's frontier voxel centres
                (``nav_graph.mapping.frontier3d.extract_frontiers(...).points``).
                Used only when ``config.frontier.mode`` is ``"filter"`` or
                ``"tare"`` (ignored in ``"grid"``). ``None`` = no new TARE
                frontiers this update: frontier labels are left exactly as
                they were before the call (the merge's type override is
                undone). A (0, 3) tensor = TARE found none: labels inside the
                box are cleared.
            frontiers_3d_box: ``((cx, cy, cz), (hx, hy, hz))`` — the box TARE
                searched (robot ± ``extract_range``). Labels on nodes inside it
                are re-derived from ``frontiers_3d``; outside it they are kept
                (``tare_keep_outside_box``) or cleared. z is tested only for
                ``input_type="elevation_map"`` (costmap nodes have z = 0).
                ``None`` = every node counts as inside.
            occupancy_3d: the ``TareOccupancyGrid`` the frontiers came from
                (utility mode: its OCCUPIED voxels block line of sight; None =
                no occlusion test). Ignored in the other modes.

        Returns:
            NavGraphResult with the current global graph state and layer scores.
            Counts of this update's frontier step are in ``self.last_frontier_stats``.

        Why: The per-frame entry point of the library: the ROS nodes, the deployment scripts, the
        examples and the tests call it once per new map to grow the persistent global graph and
        refresh the frontier labels on its nodes.

        What: Stages run in a fixed order: (0) for `elevation_map` input, traversability
        (`config.elevation_map`) is converted to an int8 occupancy grid and rotated 180 degrees into
        the costmap layout; (1) the CUDA frontier kernel returns 2-D frontier cells and the
        free-cell cost map (`frontier.kernel_size`, `min_free_fraction`, `min_unknown_fraction`,
        `max_occupied_neighbours`); (2) the local generator samples this frame's nodes on the cost
        map (`sampling_mode`, `use_boundary_sampling`, `boundary_sample_distance`,
        `boundary_inflation_factor`, `safety_distance`, `use_free_space_sampling`,
        `free_space_sampling_threshold`, `merge_node_distance`, `prune_graph`,
        `structured_boundary_sampling`, `occupancy_threshold`, `elevation_min_filter_radius`); (3)
        `GlobalGraphGenerator.add_local_graph_gpu` merges them into the global graph and adds
        collision-checked edges (`global_merge_distance`, `global_max_candidate_edge_distance`,
        `global_max_candidate_edge_search_distance`, `global_max_connections`,
        `global_pruning_frequency`); (4) frontier labels are set as `frontier.mode` says; (5)
        `_get_result` packs the graph and, with `compute_layers`, the layer scores
        (`config.exploration`). Stage 4 in `grid` mode clusters the cells
        (`minimum_distance_between_frontiers`, `minimum_points_in_cluster`), marks the nearest nodes
        (`frontier_to_graph_distance_threshold`) and runs the node filters (`node_filters`,
        `odom_proximity_threshold`, `max_edge_connectivity`, `use_angular_gap_filter`,
        `angular_gap_radius`, `angular_gap_min_gap_deg`); `filter` and `tare` modes call
        `_update_frontiers_tare`, `utility` mode calls `_update_frontiers_utility`. The merge resets
        the type of every re-observed node to free space, so in `grid` mode a label lasts only until
        its node is seen again without being re-detected, and a frame with no raw frontier cell
        skips the mark and filter steps entirely. Side effects: the frame counter, the odom history
        (the last 500 `robot_xy`), the grid, resolution, origin and yaw kept for the layers,
        `last_frontier_stats`, and INFO log lines with the time of each stage.

        Args:
            grid: (H, W) NumPy array. `costmap`: int8, -1 unknown, 0 free, 100 occupied (only
                exactly 0 is free), row along +y, column along +x, cell [0, 0] at the min-x / min-y
                corner. `elevation_map`: float32 heights in metres, NaN unknown, grid_map layout:
                row along -y, column along -x, cell [0, 0] at the max-x / max-y corner.
            resolution: Cell size in metres.
            origin_x: World x in metres. `costmap` mode: the outer corner of cell [0, 0], so cell
                centres are at `origin_x + (col + 0.5) * resolution`. `elevation_map` mode: the
                centre of the map.
            origin_y: World y in metres, with the same convention as `origin_x` (rows in place of
                columns).
            robot_xy: (x, y) of the robot in the world frame, metres. Appended to the odom history
                that the odom frontier filter and the layers read, and to the visited trajectory in
                utility mode. None records nothing this frame.
            robot_yaw: Robot heading in radians (0 = +x, pi/2 = +y); only stored for the scoring
                layers (yaw alignment in `ExplorationLayer`). None = unknown.
            detect_frontiers: False skips the 2-D frontier kernel (the cost map is then `grid == 0`)
                and applies no new labels: `grid` mode marks and filters nothing, `filter` / `tare`
                restore the labels from before the merge, `utility` keeps its stored utilities.
            input_type: `costmap` (2-D pipeline, every node z = 0) or `elevation_map`
                (traversability is derived first and node z is read from the height map); any other
                string raises `ValueError`.
            traversability: `elevation_map` mode only: (H, W) float32 array in the layout of `grid`,
                NaN unknown, >= 0.5 free, anything else occupied. None = computed here with
                `_compute_traversability`.
            compute_layers: True runs the registered scoring layers and fills `node_scores`. Pass
                False when the scores are not needed, or when observations are ingested first and
                `compute_layers()` is called afterwards.
            frontiers_3d: (K, 3) or (K, 4) float tensor, CPU or CUDA: world xyz (and a cluster id,
                ignored) of TARE-style frontier voxel centres. Read in `filter`, `tare` and
                `utility` modes. None = no new voxels, labels and utilities stay as they were; an
                empty tensor = none found, labels inside the box are cleared.
            frontiers_3d_box: `((cx, cy, cz), (hx, hy, hz))`: centre and half sizes in metres of the
                box the 3-D frontier search covered. Labels are re-derived inside it and kept
                outside it (cleared when `tare_keep_outside_box` is False); z is tested only for
                `elevation_map` input. None = every node is inside.
            occupancy_3d: Utility mode only: the `TareOccupancyGrid` the voxels came from; its
                occupied voxels block the line of sight from a node to a frontier voxel. None = no
                occlusion test.

        Returns:
            result: `NavGraphResult` of the whole global graph after this frame. Node and edge
                tensors are the builder's own CUDA storage, not copies; `frontiers` is this frame's
                raw 2-D frontier cells as an (F, 2) float32 CPU tensor (None when there are none);
                `node_scores` is None when `compute_layers` is False.
            last_frontier_stats (attribute): Dict of counts from stage 4: `mode`, `cells_2d` (raw
                cells) and mode-specific keys such as `frontier_nodes`, `applied`, `voxels`,
                `cleared`.
        """
        if input_type not in ("costmap", "elevation_map"):
            raise ValueError(f"input_type must be 'costmap' or 'elevation_map', got '{input_type}'")

        self._frame_count += 1
        frame = self._frame_count

        # Store per-frame state
        self._last_robot_yaw = robot_yaw
        self._last_resolution = resolution
        self._last_origin = (origin_x, origin_y)

        # Record robot position
        if robot_xy is not None:
            if len(self._odom_history) >= self._max_odom_history:
                self._odom_history.pop(0)
            self._odom_history.append(robot_xy)

        t_total = time.perf_counter()

        # ── Elevation map preprocessing: convert to occupancy format ───
        elevation_for_local = None

        if input_type == "elevation_map":
            t0 = time.perf_counter()
            if traversability is None:
                traversability = self._compute_traversability(grid, self.config.elevation_map)

            # Convert traversability to occupancy grid format:
            # NaN -> -1 (unknown), [0.5,1] -> 0 (free), else -> 100 (occupied)
            occupancy_grid = np.full(traversability.shape, -1, dtype=np.int8)
            free_mask = traversability >= 0.5
            occupied_mask = (~np.isnan(traversability)) & (~free_mask)
            occupancy_grid[free_mask] = 0
            occupancy_grid[occupied_mask] = 100

            # Flip to match occupancy kernel orientation and convert
            # center-based origin to bottom-left origin
            occupancy_grid = np.fliplr(np.flipud(occupancy_grid))
            height, width = occupancy_grid.shape
            occ_origin_x = origin_x - (width * resolution) / 2.0
            occ_origin_y = origin_y - (height * resolution) / 2.0

            # Elevation in the SAME orientation as `cost_for_local` (which is
            # np.flipud(cost_map) == fliplr(grid)) so the local generator can
            # sample per-node Z directly at each node's pixel.
            elevation_for_local = np.fliplr(grid)

            logger.info(f"[frame {frame}] 0/5 traversability + convert: ({(time.perf_counter()-t0)*1000:.1f} ms)")
        else:
            occupancy_grid = grid
            height, width = occupancy_grid.shape
            occ_origin_x = origin_x
            occ_origin_y = origin_y

        self._last_grid = occupancy_grid

        center_x = occ_origin_x + (width * resolution) / 2.0
        center_y = occ_origin_y + (height * resolution) / 2.0

        # ── Shared pipeline from here ──────────────────────────────────

        # Detect frontiers on GPU (same kernel for both modes)
        raw_frontiers = None
        t0 = time.perf_counter()
        if detect_frontiers:
            raw_frontiers, cost_map = self.frontier_detector.detect_from_occupancy_grid(
                occupancy_grid, height, width, occ_origin_x, occ_origin_y, resolution
            )
        else:
            cost_map = np.zeros((height, width), dtype=np.int16)
            cost_map[occupancy_grid == 0] = 255
        n_raw = raw_frontiers.shape[0] if raw_frontiers is not None else 0
        logger.info(f"[frame {frame}] 1/5 frontier detection: {n_raw} raw ({(time.perf_counter()-t0)*1000:.1f} ms)")

        # Flip for local graph generator input format
        cost_for_local = np.flipud(cost_map)

        # Build local graph via GPU generator
        t0 = time.perf_counter()
        grid_tensor = torch.as_tensor(
            np.ascontiguousarray(cost_for_local, dtype=np.uint8), device="cuda"
        )
        local_pos, local_node_types = self.local_generator.build_graph_from_grid_map(
            image=grid_tensor,
            resolution=resolution,
            x_offset=center_x,
            y_offset=center_y,
            elevation=elevation_for_local,   # None for costmap mode → Z = 0
        )
        logger.info(f"[frame {frame}] 2/5 local graph (GPU): {local_pos.shape[0]} nodes ({(time.perf_counter()-t0)*1000:.1f} ms)")

        # Frontier labels before the merge (filter / tare modes only): the merge overwrites merged nodes' types with the
        # local type (free), which is how grid mode forgets labels; in filter / tare mode TARE's frontiers own them.
        fmode = self.config.frontier.mode
        frontier_ids_before = (self.global_builder._global_ids[self.global_builder._global_node_types == 2]
                               if fmode in ("filter", "tare") else None)

        # Merge into global graph (GPU)
        t0 = time.perf_counter()
        self.global_builder.add_local_graph_gpu(
            local_pos, local_node_types, center_x, center_y, cost_for_local, resolution,
            occ_grid_int8=np.flipud(occupancy_grid),   # same flipud as cost_for_local; rot90 applied inside
        )
        n_global = int(self.global_builder._global_ids.shape[0])
        logger.info(f"[frame {frame}] 3/5 global merge: {n_global} nodes ({(time.perf_counter()-t0)*1000:.1f} ms)")

        # Mark frontiers on the global graph
        t0 = time.perf_counter()
        self.last_frontier_stats = {"mode": fmode, "cells_2d": n_raw}
        if fmode == "utility":
            self._update_frontiers_utility(
                frontiers_3d, frontiers_3d_box, occupancy_3d, robot_xy, use_z=(input_type == "elevation_map"),
                apply=detect_frontiers and frontiers_3d is not None,
            )
            logger.info(f"[frame {frame}] frontier (utility): {self.last_frontier_stats}")
        elif fmode != "grid":
            window = (occ_origin_x, occ_origin_y, occ_origin_x + width * resolution, occ_origin_y + height * resolution)
            self._update_frontiers_tare(
                fmode, raw_frontiers if detect_frontiers else None, frontiers_3d, frontiers_3d_box,
                frontier_ids_before, window, use_z=(input_type == "elevation_map"),
                apply=detect_frontiers and frontiers_3d is not None,
            )
            logger.info(f"[frame {frame}] frontier ({fmode}): {self.last_frontier_stats}")
        elif detect_frontiers and raw_frontiers is not None and raw_frontiers.shape[0] > 0:
            clustered = self.frontier_detector.cluster_frontiers(raw_frontiers)
            n_clustered = clustered.shape[0]
            logger.info(f"[frame {frame}] frontier clustering: {n_raw} raw -> {n_clustered} clustered")

            if n_clustered > 0:
                self._mark_frontiers(clustered)
                n_marked = int((self.global_builder._global_node_types == 2).sum().item())
                logger.info(f"[frame {frame}] frontier marking: {n_marked} graph nodes marked as frontier")
            else:
                n_marked = 0
                logger.info(f"[frame {frame}] frontier marking: skipped (0 clusters)")

            self._filter_frontiers(self.config.frontier.node_filters)
            n_after_filter = int((self.global_builder._global_node_types == 2).sum().item())
            self.last_frontier_stats.update(clusters_2d=int(n_clustered), frontier_nodes=n_after_filter)
            # logger.info(f"[frame {frame}] frontier filtering: {n_marked} -> {n_after_filter} frontiers remain")
        else:
            logger.info(f"[frame {frame}] frontier pipeline: skipped (no raw frontiers)")
        # logger.info(f"[frame {frame}] frontier pipeline total: {(time.perf_counter()-t0)*1000:.1f} ms")

        t0 = time.perf_counter()
        result = self._get_result(
            frontiers_raw=torch.from_numpy(raw_frontiers).float() if raw_frontiers is not None and raw_frontiers.shape[0] > 0 else None,
            run_layers=compute_layers,
        )
        logger.info(f"[frame {frame}] 5/5 extract: {result.num_nodes} nodes, {result.num_edges} edges ({(time.perf_counter()-t0)*1000:.1f} ms)")
        logger.info(f"[frame {frame}] TOTAL: {(time.perf_counter()-t_total)*1000:.1f} ms")

        return result

    @staticmethod
    def _compute_traversability(
        elevation: np.ndarray,
        config: ElevationMapConfig,
    ) -> np.ndarray:
        """Compute traversability from an elevation map.

        Returns:
            (H, W) float32 — 1.0 = traversable, 0.0 = non-traversable,
            NaN = unknown.

        Why: Turns a raw elevation map into the traversable / blocked / unknown classes the pipeline
        needs when the caller of `update(input_type="elevation_map")` passes no traversability of
        its own; the batched port in `nav_graph/batch/elevation.py` is tested against it.

        What: Runs on the CPU with SciPy: it smooths the heights with a NaN-aware Gaussian
        (`gaussian_sigma`, in cells), then takes the max minus min of the smoothed heights in a
        `window_size` x `window_size` window and the gradient magnitude from `np.gradient`. A known
        cell is traversable (1.0) when the height range is below `max_height_diff` and the gradient
        is below `max_slope`, otherwise 0.0; cells that were NaN in the input stay NaN. Finally,
        traversable cells within `border_cells` of the map edge are set to NaN, while blocked cells
        there are left as they are. The gradient is taken per cell and not per metre, so `max_slope`
        is a height change in metres per cell and its meaning changes with the resolution.

        Args:
            elevation: (H, W) float NumPy array of heights in metres, NaN = unknown. The layout does
                not matter here.
            config: `ElevationMapConfig`: `gaussian_sigma`, `window_size`, `max_height_diff`,
                `max_slope`, `border_cells`.

        Returns:
            traversability: (H, W) float32 NumPy array in the layout of the input: 1.0 traversable,
                0.0 not traversable, NaN unknown.
        """
        from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter

        unknown_mask = np.isnan(elevation)
        valid = ~unknown_mask
        elev_zeroed = np.where(valid, elevation, 0.0).astype(np.float32)

        # Gaussian smoothing with NaN-aware normalization
        elev_smooth = gaussian_filter(elev_zeroed, sigma=config.gaussian_sigma)
        weight = gaussian_filter(valid.astype(np.float32), sigma=config.gaussian_sigma)

        eps = 1e-6
        elev_smooth = np.divide(
            elev_smooth, weight,
            out=np.full_like(elev_smooth, np.nan, dtype=np.float32),
            where=(weight > eps),
        )

        # Local height variation via min/max filters
        elev_for_max = np.where(np.isnan(elev_smooth), -np.inf, elev_smooth)
        elev_for_min = np.where(np.isnan(elev_smooth), np.inf, elev_smooth)

        local_max = maximum_filter(elev_for_max, size=config.window_size, mode="nearest")
        local_min = minimum_filter(elev_for_min, size=config.window_size, mode="nearest")
        height_diff = local_max - local_min
        height_ok = height_diff < config.max_height_diff

        # Gradient / slope
        gy, gx = np.gradient(elev_smooth)
        slope_mag = np.hypot(gx, gy)
        slope_ok = slope_mag < config.max_slope

        traversability = np.zeros_like(elevation, dtype=np.float32)
        ok = height_ok & slope_ok
        traversability[ok] = 1.0
        traversability[unknown_mask] = np.nan

        b = config.border_cells
        if b > 0:
            # Build a border mask and apply it only over free cells (not occupied)
            border = np.zeros(traversability.shape, dtype=bool)
            border[:b, :] = True
            border[-b:, :] = True
            border[:, :b] = True
            border[:, -b:] = True
            traversability[border & (traversability == 1.0)] = np.nan

        return traversability

    def build_from_occupancy_grid(
        self,
        occupancy_grid: np.ndarray,
        resolution: float,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
        detect_frontiers: bool = True,
    ) -> NavGraphResult:
        """One-shot graph from a single occupancy grid. Resets state first.

        Convenience wrapper around ``reset()`` + ``update()``.

        Args:
            occupancy_grid: (H, W) int8 — -1=unknown, 0=free, 100=occupied.
            resolution: Meters per cell.
            origin_x, origin_y: World origin of bottom-left cell.
            detect_frontiers: Run frontier detection.

        Returns:
            NavGraphResult.

        Why: One-call graph from a single static map, for the examples and tests that do not need
        the incremental behaviour.

        What: Calls `reset()`, which discards the existing graph, the odom history and any layer
        added with `add_layer`, then runs one `update()` in costmap mode without a robot pose.

        Args:
            occupancy_grid: (H, W) int8 NumPy array: -1 unknown, 0 free, 100 occupied; row index
                along +y, column index along +x.
            resolution: Cell size in metres.
            origin_x: World x in metres of the outer corner of cell [0, 0] (the min-x edge of the
                map).
            origin_y: World y in metres of the outer corner of cell [0, 0] (the min-y edge of the
                map).
            detect_frontiers: Whether to run the 2-D frontier detection and label frontier nodes.

        Returns:
            result: `NavGraphResult` of the graph built from this one grid, with layer scores.
        """
        self.reset()
        return self.update(occupancy_grid, resolution, origin_x, origin_y,
                           detect_frontiers=detect_frontiers, input_type="costmap")

    def build_from_image(
        self,
        image: np.ndarray,
        resolution: float,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
    ) -> NavGraphResult:
        """Build graph from a grayscale image (0=occupied, 255=free).

        No frontier detection (no unknown cells in a static image).
        Uses the local waypoint generator directly without the frontier pipeline.

        Why: One-call graph from a grayscale map image that has no unknown cells, so no frontier
        step is needed. Listed in the README; no code in the repository calls it.

        What: Calls `reset()`, sends the image as a uint8 CUDA tensor straight to the local
        generator (pixels above `occupancy_threshold` are free) and merges the sampled nodes into
        the empty global graph with `add_local_graph_gpu`, which also creates the edges. The
        frontier detector is skipped, so every node is free space. The image is used without a
        vertical flip: its first row is the +y edge of the map.

        Args:
            image: (H, W) NumPy array, converted to uint8: 0 = occupied, 255 = free.
            resolution: Pixel size in metres.
            origin_x: World x in metres of the image's left edge; the map centre is placed at
                `origin_x + W * resolution / 2`.
            origin_y: World y in metres of the image's bottom edge (its last row); the map centre is
                placed at `origin_y + H * resolution / 2`.

        Returns:
            result: `NavGraphResult` with free-space nodes only, `frontiers` None, and layer scores
                computed without a robot pose or grid.
        """
        self.reset()
        height, width = image.shape[:2]
        center_x = origin_x + (width * resolution) / 2.0
        center_y = origin_y + (height * resolution) / 2.0

        grid_tensor = torch.as_tensor(
            np.ascontiguousarray(image, dtype=np.uint8), device="cuda"
        )
        local_pos, local_node_types = self.local_generator.build_graph_from_grid_map(
            image=grid_tensor,
            resolution=resolution,
            x_offset=center_x,
            y_offset=center_y,
        )

        self.global_builder.add_local_graph_gpu(local_pos, local_node_types, center_x, center_y, image, resolution)
        return self._get_result()

    def get_graph(self, compute_layers: bool = True) -> NavGraphResult:
        """Return the current global graph without processing a new frame.

        Args:
            compute_layers: Run the registered scoring layers, as ``update`` does. Pass False when the
                caller does not read ``node_scores``.

        Why: Reads the current global graph without feeding a new map, for example after a planner
        added keypose nodes (nodes placed at the robot's own poses) or repaired edges through
        `global_builder`; `explore_node.py`, `graph_sources_node.py` and several scripts call it
        after their own graph edits.

        What: Returns `_get_result(run_layers=compute_layers)`: the live graph tensors, the keypose
        mask, the utility in utility mode and optionally the layer scores. `frontiers` is None in
        this result.

        Args:
            compute_layers: True runs the scoring layers as `update` does (this also consumes
                pending layer observations); False leaves `node_scores` None and saves that work.

        Returns:
            result: `NavGraphResult` of the current global graph; its tensors are the builder's own
                storage.
        """
        return self._get_result(run_layers=compute_layers)

    def get_frontiers(self) -> torch.Tensor:
        """Return positions of all frontier nodes in the current global graph.

        Returns:
            (F, 3) float32 tensor of frontier node positions, or empty tensor.

        Why: Convenience read of the positions of all nodes currently labelled frontier. Listed in
        the README; no code in the repository calls it.

        What: Selects the rows of the global position array whose node type is 2 and returns them as
        a new tensor.

        Returns:
            positions: (F, 3) float32 tensor of world xyz in metres on the graph's device; for an
                empty graph an empty (0, 3) tensor on the CPU.
        """
        builder = self.global_builder
        if builder._global_ids.shape[0] == 0:
            return torch.empty((0, 3), dtype=torch.float32)
        mask = builder._global_node_types == 2
        return builder._global_pos[mask]

    def get_free_space_nodes(self) -> torch.Tensor:
        """Return positions of all free-space nodes.

        Returns:
            (N, 3) float32 tensor.

        Why: Convenience read of the positions of all nodes of type free space. No code in the
        repository calls it.

        What: Selects the rows of the global position array whose node type is 1 and returns them as
        a new tensor; keypose nodes of type 1 are included.

        Returns:
            positions: (M, 3) float32 tensor of world xyz in metres on the graph's device; for an
                empty graph an empty (0, 3) tensor on the CPU.
        """
        builder = self.global_builder
        if builder._global_ids.shape[0] == 0:
            return torch.empty((0, 3), dtype=torch.float32)
        mask = builder._global_node_types == 1
        return builder._global_pos[mask]

    def add_layer(self, layer, weight: float = 1.0):
        """Register a scoring layer (ComputeLayer or ExternalLayer).

        - **ComputeLayer**: ``compute()`` runs each frame, producing an (N,)
          score tensor.  Can also receive transient observations via
          ``ingest_layer_scores()``.
        - **ExternalLayer**: holds persistent externally-ingested scores.
          No compute logic.

        Args:
            layer: A :class:`ComputeLayer` or :class:`ExternalLayer` instance.
            weight: Relative weight when computing the combined score column.

        Why: Lets a user attach an extra per-node score column to every result; the ROS wrapper node
        adds its proximity and visited-time layers this way and `examples/07_graph_layer_scoring.py`
        shows both layer kinds.

        What: Forwards to `GraphLayerRegistry.add`: the layer is stored under its `name`, replacing
        any layer of that name, with the given weight in the `combined` column. A later `reset()`
        drops it again.

        Args:
            layer: A `ComputeLayer` subclass instance (computes scores at every evaluation) or an
                `ExternalLayer` (holds ingested scores). Anything else raises `TypeError`; an empty
                `name` raises `ValueError`.
            weight: Factor of this layer's normalised score in the weighted sum behind the
                `combined` column.
        """
        self._layer_registry.add(layer, weight=weight)

    def remove_layer(self, name: str):
        """Remove a registered layer by name.

        Why: Removes a scoring layer, for example the default `exploration` layer when only custom
        scores are wanted (README usage); no code in the repository calls it.

        What: Forwards to `GraphLayerRegistry.remove`, which deletes the layer, its weight and any
        pending observations. An unknown name is ignored.

        Args:
            name: Name of the layer to remove.
        """
        self._layer_registry.remove(name)

    def set_layer_weight(self, name: str, weight: float):
        """Change the combination weight for an existing layer.

        Why: Changes how much a layer counts in the `combined` score without registering it again;
        shown in the README, not called by any code in the repository.

        What: Forwards to `GraphLayerRegistry.set_weight`, which raises `KeyError` for a name that
        is not registered.

        Args:
            name: Name of a registered layer.
            weight: New factor of the layer's normalised score in the weighted sum.
        """
        self._layer_registry.set_weight(name, weight)

    def ingest_layer_scores(
        self,
        layer_name: str,
        node_ids: torch.Tensor,
        values: torch.Tensor,
        policy: Optional[MergePolicy] = None,
        alpha: float = 0.9,
        custom_fn: Optional[MergeFn] = None,
    ):
        """Inject external per-node scores for a registered layer.

        Can be called between frames or during any callback.

        For **ComputeLayer**: writes transient observations that get blended
        with ``compute()`` output on the next ``compute_layers()`` call and
        then consumed (zeroed).

        For **ExternalLayer**: writes persistent scores using the layer's
        configured merge policy (or override with ``policy``).

        Typical workflow::

            positions = ...  # (K, 3) world positions from external module
            ids = builder.global_builder.return_closest_node_ids(positions)
            builder.ingest_layer_scores("vlm_frontier", ids, scores)

        Args:
            layer_name: Name of the registered layer.
            node_ids: (K,) long — node IDs. Values of -1 are silently ignored.
            values: (K,) float32 — per-node scores.
            policy: Override merge policy (ExternalLayer only).
            alpha: EMA alpha (only used with EMA policy).
            custom_fn: Custom merge function (only used with CUSTOM policy).

        Why: Entry point for per-node scores that come from outside the graph code, such as a VLM or
        a visit counter; `navigation_graph_node.py` and `examples/07_graph_layer_scoring.py` use it.

        What: Forwards to `GraphLayerRegistry.ingest` with the device of the graph tensors. For a
        `ComputeLayer` the values become one-shot observations that are blended into the next score
        computation and then zeroed; for an `ExternalLayer` they are merged into its persistent
        scores, which are stored per node ID. An unknown layer name raises `KeyError`, unless no
        valid ID was passed, in which case the call returns before the name is checked.

        Args:
            layer_name: Name of a registered layer.
            node_ids: (K,) long tensor of node IDs (not row indices), CPU or CUDA. Entries of -1,
                which `return_closest_node_ids` returns for a miss, are dropped.
            values: (K,) float32 tensor with one score per ID.
            policy: `MergePolicy` that replaces the `ExternalLayer`'s own policy for this call only;
                None keeps the layer's policy. Ignored for a `ComputeLayer`.
            alpha: EMA weight of the new value. It takes effect only when `policy` is passed as
                `MergePolicy.EMA` and then replaces the layer's `ema_alpha`, also at its default;
                without `policy` the layer's own value applies.
            custom_fn: `(old, new) -> merged` function on tensors; read only when `policy` is passed
                as `MergePolicy.CUSTOM`.

        Outputs:
            layer storage (in place): The observation buffer (compute layer) or the persistent
                scores (external layer) of the named layer.
        """
        device = self.global_builder._global_pos.device
        self._layer_registry.ingest(
            layer_name, node_ids, values, device,
            policy=policy, alpha=alpha, custom_fn=custom_fn,
        )

    def compute_layers(self) -> Tuple[Optional[torch.Tensor], list]:
        """Manually trigger layer score computation.

        Builds a :class:`GraphContext` from the current graph state, runs all
        registered layers (compute + external), and returns scores.

        This is called automatically at the end of ``update()`` unless
        ``compute_layers=False`` is passed.  Call it explicitly when you want
        to recompute scores after ingesting new observations between frames.

        Returns:
            (node_scores, score_layer_names):
                - node_scores: (N, L+1) float32 tensor or None if empty.
                - score_layer_names: list of L+1 column names.

        Why: Recomputes the layer scores without processing a new map, after observations were
        ingested between frames; `navigation_graph_node.py` calls `update(compute_layers=False)`,
        ingests, then calls this.

        What: Builds the same `GraphContext` as `_get_result` from the current graph and the robot
        pose and grid stored by the last `update`, and runs `GraphLayerRegistry.compute_all`, which
        also consumes the pending observations of compute layers. Returns `(None, [])` when no layer
        is registered or the graph is empty.

        Returns:
            node_scores: (N, L + 1) float32 tensor on the graph's device: one column per layer, each
                min-max normalised to [0, 1], and a last `combined` column; None when there are no
                layers or no nodes.
            score_layer_names: List of the L + 1 column names with `combined` last; empty in the
                None case.
        """
        builder = self.global_builder
        pos, ids, types, edge_ids, edge_weights = builder.get_global_graph()

        if len(self._layer_registry) == 0 or pos.shape[0] == 0:
            return None, []

        robot_xy = self._odom_history[-1] if self._odom_history else None
        ctx = GraphContext(
            node_positions=pos,
            node_types=types,
            node_ids=ids,
            edge_index=edge_ids,
            edge_weights=edge_weights,
            robot_position=robot_xy,
            robot_yaw=self._last_robot_yaw,
            occupancy_grid=self._last_grid,
            grid_resolution=self._last_resolution,
            grid_origin=self._last_origin,
            device=pos.device,
        )
        return self._layer_registry.compute_all(ctx)

    def clear_layer_observations(self, layer_name: str):
        """Clear transient observations for a compute layer.

        Why: Discards observations ingested for a compute layer before they are used. No code in the
        repository calls it.

        What: Forwards to `GraphLayerRegistry.clear_observations`, which drops the layer's
        observation buffer; an unknown name is ignored.

        Args:
            layer_name: Name of a `ComputeLayer` whose pending observations are dropped.
        """
        self._layer_registry.clear_observations(layer_name)

    def clear_layer_scores(self, layer_name: str):
        """Clear persistent scores for an external layer.

        Why: Wipes the persistent scores of an external layer. No code in the repository calls it.

        What: Forwards to `GraphLayerRegistry.clear_ingested`, which resets the named
        `ExternalLayer` so that every node reads 0; a name that is not an external layer is ignored.

        Args:
            layer_name: Name of the `ExternalLayer` to clear.
        """
        self._layer_registry.clear_ingested(layer_name)

    def record_robot_position(self, x: float, y: float):
        """Manually record a robot position for odom-based frontier filtering.

        Why: Lets a caller add robot positions between map updates so that the odom frontier filter
        knows about them. No code in the repository calls it, because `update` records `robot_xy`
        itself.

        What: Appends `(x, y)` to the odom history and drops the oldest entry once 500 are stored.
        It does not extend the visited trajectory of the utility mode.

        Args:
            x: Robot x in the world frame, metres.
            y: Robot y in the world frame, metres.
        """
        if len(self._odom_history) >= self._max_odom_history:
            self._odom_history.pop(0)
        self._odom_history.append((x, y))

    # ══════════════════════════════════════════════════════════════════════
    #  NODE / EDGE MANIPULATION
    # ══════════════════════════════════════════════════════════════════════

    def add_node(self, position: torch.Tensor, node_type: int = 1) -> int:
        """Add a single node to the global graph.

        Args:
            position: (3,) float32 tensor (CPU or GPU).
            node_type: 0=unknown, 1=free_space, 2=frontier.

        Returns:
            The assigned node ID.

        Why: Manual graph editing through the builder; used by `tests/test_node_edge_stress.py`.

        What: Forwards to `GlobalGraphGenerator.add_node`, which appends one node to the parallel
        node arrays and gives it the next unused ID. No merging with nearby nodes and no edges; the
        keypose flag of the underlying method is not exposed here.

        Args:
            position: (3,) float32 tensor, world xyz in metres, CPU or CUDA.
            node_type: 0 unknown, 1 free space, 2 frontier.

        Returns:
            node_id: The new node's ID as a Python int; IDs only grow and are never reused.
        """
        return self.global_builder.add_node(position, node_type)

    def add_nodes(
        self,
        positions: torch.Tensor,
        node_types: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Add multiple nodes to the global graph.

        Args:
            positions: (K, 3) float32 tensor (CPU or GPU).
            node_types: (K,) int32 tensor. Defaults to free_space (1).

        Returns:
            (K,) long tensor of assigned node IDs.

        Why: Batch version of `add_node`; the node and edge stress tests (single and batched) drive
        it, while library code such as the trajectory linker calls `global_builder.add_nodes`
        directly.

        What: Forwards to `GlobalGraphGenerator.add_nodes`: appends K nodes to the parallel node
        arrays with consecutive new IDs. No merging with nearby nodes and no edges.

        Args:
            positions: (K, 3) float32 tensor, world xyz in metres, CPU or CUDA.
            node_types: (K,) int32 tensor of node types (0 unknown, 1 free space, 2 frontier); None
                makes every node free space.

        Returns:
            ids: (K,) long tensor on the graph's device with the new node IDs.
        """
        return self.global_builder.add_nodes(positions, node_types)

    def remove_node(self, node_id: int) -> None:
        """Remove a node and all its incident edges.

        Why: Removes one node by ID; used by the node and edge stress test.

        What: Forwards to `GlobalGraphGenerator.remove_node`, which drops the node from the parallel
        arrays together with every active and candidate edge that touches it. An unknown ID does
        nothing, and a keypose node is left in place because the `force` option is not exposed here.

        Args:
            node_id: ID of the node (not its row index).
        """
        self.global_builder.remove_node(node_id)

    def remove_nodes(self, node_ids: torch.Tensor) -> None:
        """Remove multiple nodes and all their incident edges.

        Args:
            node_ids: (K,) long tensor of node IDs to remove (CPU or GPU).

        Why: Batch removal of nodes by ID; used by the stress tests.

        What: Forwards to `GlobalGraphGenerator.remove_nodes`: the listed nodes leave the parallel
        arrays and every active or candidate edge touching them is deleted. Unknown IDs are ignored
        and keypose nodes are skipped silently. The removed IDs are never issued again.

        Args:
            node_ids: (K,) long tensor of node IDs, CPU or CUDA.
        """
        self.global_builder.remove_nodes(node_ids)

    def add_edge(self, src_id: int, tgt_id: int, weight: float) -> None:
        """Add a single edge between two existing nodes.

        Silently drops the edge if either endpoint doesn't exist,
        the edge is a duplicate, or it would exceed max_connections.

        Why: Adds one edge by node IDs; used by the node and edge stress test.

        What: Forwards to `GlobalGraphGenerator.add_edge`. The edge is dropped without an error when
        an endpoint does not exist, when the pair already has an edge or was banned, or when both
        endpoints are sampled (non-keypose) nodes and the edge would push one of them past
        `global_max_connections`.

        Args:
            src_id: Node ID of one endpoint; edges are undirected.
            tgt_id: Node ID of the other endpoint.
            weight: Edge weight; the library's own edges use the Euclidean length in metres.
        """
        self.global_builder.add_edge(src_id, tgt_id, weight)

    def add_edges(self, edge_pairs: torch.Tensor, weights: torch.Tensor) -> None:
        """Add multiple edges, dropping invalid, duplicate, or over-degree ones.

        Args:
            edge_pairs: (K, 2) long tensor of [src_id, tgt_id] rows (CPU or GPU).
            weights: (K,) float32 tensor (CPU or GPU).

        Why: Batch version of `add_edge`; used by the stress tests.

        What: Forwards to `GlobalGraphGenerator.add_edges`, which drops pairs with a missing
        endpoint, pairs that already exist or are banned, and pairs that would exceed the degree
        cap, the degree being counted with all new edges of the batch added at once. Accepted edges
        between sampled nodes also enter the candidate pool used by the periodic degree-capped
        reselection.

        Args:
            edge_pairs: (K, 2) long tensor of node-ID pairs `[src_id, tgt_id]`, CPU or CUDA.
            weights: (K,) float32 tensor with one weight per pair.
        """
        self.global_builder.add_edges(edge_pairs, weights)

    def remove_edges(self, edge_pairs: torch.Tensor) -> None:
        """Remove edges matching the given (src, tgt) pairs (direction-independent).

        Args:
            edge_pairs: (K, 2) long tensor of edges to remove (CPU or GPU).

        Why: Removes edges by node-ID pairs; used by the stress tests.

        What: Forwards to `GlobalGraphGenerator.remove_edges`: every listed pair is removed from the
        active edges and from the candidate pool, in either direction. Edges between two keypose
        nodes are skipped, and the pairs are not banned, so a later merge can propose them again.

        Args:
            edge_pairs: (K, 2) long tensor of node-ID pairs, CPU or CUDA; `(a, b)` also matches `(b,
                a)`.
        """
        self.global_builder.remove_edges(edge_pairs)

    def get_node_ids(self) -> torch.Tensor:
        """Return all current node IDs as a (N,) long tensor.

        Why: Read access to the current node IDs for tests and manual graph editing.

        What: Returns `global_builder._global_ids` itself, not a copy; entry i belongs to the same
        node as row i of the position and type arrays.

        Returns:
            ids: (N,) long tensor on the graph's device. The ID space is sparse because removed IDs
                are never reused.
        """
        return self.global_builder._global_ids

    def get_node_positions(self) -> torch.Tensor:
        """Return all node positions as a (N, 3) float32 tensor.

        Why: Read access to the current node positions for tests and manual graph editing.

        What: Returns `global_builder._global_pos` itself, not a copy.

        Returns:
            positions: (N, 3) float32 tensor on the graph's device: world xyz in metres, aligned
                with `get_node_ids()`.
        """
        return self.global_builder._global_pos

    def get_node_types(self) -> torch.Tensor:
        """Return all node types as a (N,) int32 tensor.

        Why: Read access to the current node types for tests and manual graph editing.

        What: Returns `global_builder._global_node_types` itself, not a copy; writing into it
        changes the graph.

        Returns:
            types: (N,) int32 tensor on the graph's device: 0 unknown, 1 free space, 2 frontier,
                aligned with `get_node_ids()`.
        """
        return self.global_builder._global_node_types

    def reset(self):
        """Clear the global graph and odom history. Re-initialize all state.

        Why: Starts a new map or episode with the same configuration; called by
        `examples/04_rl_observation.py`, `examples/05_incremental_global_graph_generation.py`, a
        test and the two one-shot `build_from_*` methods.

        What: Calls `_setup()`, which replaces the frontier detector, the sampler and the global
        graph with new empty ones and clears the odom history, the utility-mode state and the frame
        counter. The layer registry is rebuilt too, so only the default exploration layer remains
        and ingested scores are lost. Node IDs start again at 0.

        Outputs:
            builder state (in place): All components and per-run state are recreated from
                `self.config`.
        """
        self._setup()

    # ══════════════════════════════════════════════════════════════════════
    #  INTERNAL
    # ══════════════════════════════════════════════════════════════════════

    def _mark_frontiers(self, clustered_frontiers: np.ndarray):
        """Mark nearest global nodes as frontier type.

        Why: The labelling step of `grid` mode: it turns clustered 2-D frontier positions into
        frontier labels on graph nodes. Called by `update` and by the two ROS benchmark nodes, which
        time the stages one by one.

        What: Sets the node type to 2 (frontier) for the nodes returned by `_snap_to_nodes`, in
        place. It does nothing when the graph or the cluster list is empty, and a cluster farther
        than `frontier.frontier_to_graph_distance_threshold` from every node is dropped without a
        message.

        Args:
            clustered_frontiers: (C, 2) NumPy array of cluster centroids, world xy in metres, from
                `FrontierDetector.cluster_frontiers`.

        Outputs:
            node types (in place): `global_builder._global_node_types` gets 2 at the snapped nodes.
        """
        builder = self.global_builder
        if builder._global_ids.shape[0] == 0 or len(clustered_frontiers) == 0:
            return
        builder._global_node_types[self._snap_to_nodes(clustered_frontiers)] = 2

    def _snap_to_nodes(self, points_xy) -> torch.Tensor:
        """Indices of the nearest node (xy) of every point within ``frontier_to_graph_distance_threshold``.
        Keypose nodes are never frontier targets: they lie on the trajectory, so the odom filter would demote them
        and the frontier would be lost instead of going to the nearest sampled node.

        Why: Frontier cells do not coincide with graph nodes, so `_mark_frontiers` and the filter
        mode of `_update_frontiers_tare` need the node nearest to each frontier point.

        What: Computes the full xy distance matrix between the points and all nodes on the GPU, sets
        the columns of keypose nodes (nodes placed at the robot's own poses) to infinity, and keeps
        for each point its nearest node when that node lies within
        `frontier.frontier_to_graph_distance_threshold`. Keyposes are excluded because they lie on
        the driven path, where the odom filter would demote them and the frontier would be lost. The
        result holds row indices, not node IDs, and can name the same node several times.

        Args:
            points_xy: (P, 2) array-like (NumPy array or tensor) of world xy in metres.

        Returns:
            indices: (M,) long tensor on the graph's device, M <= P: row indices into the global
                node arrays of the nodes snapped to. Points with no node in range contribute
                nothing.
        """
        builder = self.global_builder
        device = builder._global_pos.device
        frontier_pos = torch.as_tensor(points_xy, dtype=torch.float32, device=device)
        dists = torch.cdist(frontier_pos, builder._global_pos[:, :2])
        kp = builder.get_keypose_mask()
        if kp.any():
            dists = dists.masked_fill(kp[None, :], float("inf"))
        min_dists, min_idx = dists.min(dim=1)
        return min_idx[min_dists <= self.config.frontier.frontier_to_graph_distance_threshold]

    # ── filter / tare frontier modes (FrontierConfig.mode) ──────────────────

    # Largest number of elements (query points x reference points) in one pairwise-distance block of
    # `_near_xy` and `_tare_votes`; larger problems are split into chunks of rows to bound GPU
    # memory (one block is about 64 MB of float32).
    _CDIST_CHUNK = 1 << 24        # max elements of one (points x nodes) distance block: 64 MB of float32

    def _update_frontiers_tare(
        self,
        mode: str,
        cells_2d: Optional[np.ndarray],
        frontiers_3d: Optional[torch.Tensor],
        box: Optional[tuple],
        ids_before: torch.Tensor,
        window: Tuple[float, float, float, float],
        use_z: bool,
        apply: bool,
    ) -> None:
        """Frontier labels from TARE's 3-D frontier voxels (``mode`` "filter" or "tare").

        ``apply`` False (no new TARE frontiers, or ``detect_frontiers=False``): the labels from before this update's
        merge are restored and nothing else changes. Otherwise, with ``P`` = labels before the merge:

        * tare: frontier = nodes voted for by the voxels (``_tare_votes``) | (P & outside box, if kept);
        * filter: frontier = nodes snapped from the 2-D cells that have a voxel within ``tare_match_xy``
          (clustered as in grid mode) | (P & inside box & outside this update's 2-D window & a voxel within
          ``tare_match_xy + frontier_to_graph_distance_threshold``) | (P & outside box, if kept);

        then the node filters (``node_filters``, per-mode default) run on all frontier nodes.

        Why: Stage 4 of `update` in `filter` and `tare` modes, where the 3-D frontier voxels of the
        TARE-style extractor (`nav_graph.mapping.frontier3d`) and not the 2-D map alone decide which
        nodes are frontiers.

        What: With `apply` False it only restores the labels recorded before the merge and returns.
        Otherwise the new frontier set is the union of three groups: fresh labels (tare: the nodes
        from `_tare_votes`; filter: the 2-D cells within `tare_match_xy` of a voxel, clustered and
        snapped as in grid mode), earlier labels outside the box when `tare_keep_outside_box` is
        set, and, in filter mode only, earlier labels inside the box but outside this frame's 2-D
        window that still have a voxel within `tare_match_xy +
        frontier_to_graph_distance_threshold`. Every other frontier node becomes free space, then
        `_filter_frontiers` runs with the filters chosen by `_node_filters`. The size of each group
        is written to `last_frontier_stats`.

        Args:
            mode: `filter` or `tare`, the value of `FrontierConfig.mode`.
            cells_2d: (F, 2) float64 NumPy array of this frame's raw 2-D frontier cells, world xy in
                metres, or None when `detect_frontiers` is False. Read in filter mode only.
            frontiers_3d: (K, 3) or (K, 4) tensor of frontier voxel centres (world xyz; a fourth
                column is ignored), CPU or CUDA; other shapes raise `ValueError`. Not read when
                `apply` is False.
            box: `((cx, cy, cz), (hx, hy, hz))`: centre and half sizes in metres of the 3-D frontier
                search, or None, which makes every node count as inside.
            ids_before: (M,) long tensor with the IDs of the nodes that were frontiers before this
                update's merge; None or empty means there were none.
            window: (x0, y0, x1, y1): world bounds in metres of this update's 2-D map. Filter mode
                uses it to find earlier labels that the 2-D detector could not have re-detected.
            use_z: True for `elevation_map` input: the box test includes z and `tare_z_band` applies
                to the votes. False ignores z, since costmap nodes have z = 0.
            apply: False when there are no new 3-D frontiers or `detect_frontiers` is off: the
                labels return to their state before the merge and nothing else happens (no node
                filter either).

        Outputs:
            node types (in place): `global_builder._global_node_types`: 2 on the final frontier set,
                1 on nodes that lost the label.
            last_frontier_stats (in place): Keys `applied`, `voxels`, `nodes_in_box`, `voted`,
                `kept_outside`, `remembered`, `labelled`, `set`, `cleared`, `filtered`,
                `frontier_nodes`, plus `cells_2d_kept` in filter mode and `voxels_snapped` in tare
                mode.
            last_frontier_stats: Keys `applied`, `voxels`, `nodes_in_box`, `voted`, `kept_outside`,
                `remembered`, `labelled`, `set`, `cleared`, `filtered`, `frontier_nodes`, plus
                `cells_2d_kept` (filter) or `voxels_snapped` (tare, when voxels and candidates
                exist); with `apply` False or no nodes only `applied` = False and `frontier_nodes`.
        """
        cfg = self.config.frontier
        b = self.global_builder
        st = self.last_frontier_stats
        N = b._global_ids.shape[0]
        if N == 0:
            st.update(applied=False, frontier_nodes=0)
            return
        types = b._global_node_types
        dev = b._global_pos.device
        before = (b._id_to_mask(ids_before) if ids_before is not None and ids_before.numel()
                  else torch.zeros(N, dtype=torch.bool, device=dev))
        if not apply:
            types[before] = 2                       # undo the merge's override; nothing new
            st.update(applied=False, frontier_nodes=int(before.sum()))
            return

        pos = b._global_pos
        f3 = torch.as_tensor(frontiers_3d)
        if f3.numel() == 0:
            vox = torch.zeros((0, 3), dtype=torch.float32, device=dev)
        elif f3.dim() == 2 and f3.shape[1] in (3, 4):
            vox = f3[:, :3].to(device=dev, dtype=torch.float32)
        else:
            raise ValueError(f"frontiers_3d must be (K, 3) or (K, 4), got {tuple(f3.shape)}")
        in_box = self._in_box(pos, box, use_z)
        kept_outside = before & ~in_box if cfg.tare_keep_outside_box else torch.zeros_like(before)

        if mode == "tare":
            new = self._tare_votes(pos, vox, box, use_z)
            remembered = torch.zeros_like(before)
        else:  # filter
            new = torch.zeros_like(before)
            n_kept = 0
            if cells_2d is not None and cells_2d.shape[0] and vox.shape[0]:
                cells = torch.as_tensor(cells_2d, dtype=torch.float32, device=dev)
                keep = self._near_xy(cells, vox[:, :2], cfg.tare_match_xy)
                n_kept = int(keep.sum())
                if n_kept:
                    clustered = self.frontier_detector.cluster_frontiers(cells_2d[keep.cpu().numpy()])
                    if clustered.shape[0]:
                        new[self._snap_to_nodes(clustered)] = True
            st["cells_2d_kept"] = n_kept
            x0, y0, x1, y1 = window
            in_window = (pos[:, 0] >= x0) & (pos[:, 0] <= x1) & (pos[:, 1] >= y0) & (pos[:, 1] <= y1)
            # a remembered label survives if this update could have produced it: voxel -> cell (tare_match_xy) ->
            # node (frontier_to_graph_distance_threshold)
            remembered = before & in_box & ~in_window
            if remembered.any():
                if vox.shape[0]:
                    r_mem = cfg.tare_match_xy + cfg.frontier_to_graph_distance_threshold
                    remembered[remembered.clone()] = self._near_xy(pos[remembered, :2], vox[:, :2], r_mem)
                else:
                    remembered[:] = False

        final = new | kept_outside | remembered
        types[(types == 2) & ~final] = 1
        types[final] = 2
        n_label = int(final.sum())
        self._filter_frontiers(self._node_filters())
        after = types == 2
        st.update(applied=True, voxels=int(vox.shape[0]), nodes_in_box=int(in_box.sum()),
                  voted=int(new.sum()), kept_outside=int(kept_outside.sum()), remembered=int(remembered.sum()),
                  labelled=n_label, set=int((after & ~before).sum()), cleared=int((before & ~after).sum()),
                  filtered=n_label - int(after.sum()), frontier_nodes=int(after.sum()))

    # ── utility mode (FrontierConfig.mode == "utility") ─────────────────────

    def _id_table(self, t: Optional[torch.Tensor], n: int, dtype, dev) -> torch.Tensor:
        """``t`` grown (zero-filled, doubling) to hold node ids < n.

        Why: The utility mode stores one value per node ID and IDs keep growing; this grows such a
        table without reallocating it on every update.

        What: Returns `t` unchanged when it already has `n` entries. Otherwise it allocates a
        zero-filled table of length max(`n`, twice the old length, 1024) and copies the old values
        to its start.

        Args:
            t: Existing 1-D tensor indexed by node ID, or None when no table exists yet.
            n: Required minimum length: the largest node ID plus 1.
            dtype: Torch dtype of a new table (float32 for utilities, bool for visited flags).
            dev: Torch device of a new table.

        Returns:
            table: 1-D tensor of length >= `n`; the same object as `t` when no growth was needed.
        """
        if t is not None and t.shape[0] >= n:
            return t
        new = torch.zeros(max(n, 2 * (t.shape[0] if t is not None else 0), 1024), dtype=dtype, device=dev)
        if t is not None:
            new[:t.shape[0]] = t
        return new

    def _utility_of(self, ids: torch.Tensor) -> torch.Tensor:
        """(N,) float32 utility of node ``ids`` (0 for ids never scored, e.g. a keypose added after the update).

        Why: `_get_result` needs the utility in node order for `NavGraphResult.frontier_utility`,
        while the builder stores it by node ID.

        What: Looks the IDs up in `_utility_by_id`. IDs beyond the table, such as a keypose added
        after the last update, give 0, and so does every ID when no table exists yet.

        Args:
            ids: (N,) integer tensor of node IDs.

        Returns:
            utility: (N,) float32 tensor on the device of `ids`: the number of frontier voxels each
                node can see, 0 for visited or never-scored nodes.
        """
        out = torch.zeros(ids.shape[0], dtype=torch.float32, device=ids.device)
        u = self._utility_by_id
        if u is None or ids.numel() == 0:
            return out
        ids = ids.long()
        ok = ids < u.shape[0]
        out[ok] = u[ids[ok]]
        return out

    def _record_visit(self, robot_xy) -> None:
        """Append the robot position to the trajectory, interpolated so stored points are <= utility_visit_step apart.
        Every position that moved at least a tenth of the step is stored, not only those a full step on: where the robot
        stops or turns back short of a step is part of the path too.

        Why: The utility mode zeroes nodes the robot has driven past; between two updates the robot
        can pass a node without stopping near it, so the path between the poses has to be stored
        too.

        What: Appends the new position to `_visit_xy`, a (T, 2) tensor on the graph's device,
        together with points interpolated on the straight line from the last stored point so that
        consecutive points are at most `frontier.utility_visit_step` apart. A move shorter than a
        tenth of that step is ignored, and the first call only stores the position. The trajectory
        is never trimmed; only `reset()` clears it.

        Args:
            robot_xy: (x, y) of the robot in the world frame, metres; any indexable pair.

        Outputs:
            _visit_xy (in place): The stored trajectory grows by the interpolated points, the last
                of which is the new position.
        """
        cfg = self.config.frontier
        dev = self.global_builder._global_pos.device
        p = torch.tensor([[float(robot_xy[0]), float(robot_xy[1])]], dtype=torch.float32, device=dev)
        if self._visit_xy is None:
            self._visit_xy = p
            return
        last = self._visit_xy[-1:]
        d = float((p - last).norm())
        if d < 0.1 * cfg.utility_visit_step:
            return
        n = int(math.ceil(d / cfg.utility_visit_step))
        t = torch.arange(1, n + 1, dtype=torch.float32, device=dev)[:, None] / n
        self._visit_xy = torch.cat([self._visit_xy, last + (p - last) * t])

    def _update_frontiers_utility(self, frontiers_3d, box, occ, robot_xy, use_z: bool, apply: bool) -> None:
        """Per-node frontier utility from TARE's frontier voxels (``FrontierConfig.mode`` "utility").

        Every update: the robot's position joins the trajectory; nodes within ``utility_visit_radius`` of it become
        visited for good (utility 0). With new frontiers (``apply``): nodes inside the box get utility = visible
        voxels (``nav_graph.mapping.visibility.visible_counts``), nodes outside keep theirs (or 0 if not
        ``tare_keep_outside_box``). Then node_type = frontier where utility >= ``utility_min``, free otherwise
        (re-derived every update, so the merge's type override never sticks).

        Why: Stage 4 of `update` in `utility` mode: instead of a label snapped from single cells,
        every node gets the number of 3-D frontier voxels it can see, and nodes the robot has passed
        stay at zero. `scripts/deploy/graph_sources_node.py` and `scripts/isaac/frontier_server.py`
        display the result.

        What: On every call the robot position extends the trajectory (`_record_visit`) and every
        node within `utility_visit_radius` of any trajectory point is marked visited for good, by
        node ID. When `apply` is True, the unvisited nodes inside the box are rescored with
        `visible_counts`: voxels within `utility_range` in xy, inside `tare_z_band` of the node's z
        for elevation input, and with a clear line of sight from `utility_eye_height` above the
        node; nodes outside the box keep their utility, or lose it when `tare_keep_outside_box` is
        False. Visited nodes are then set to 0 and the node types are re-derived for all nodes:
        frontier where the utility is at least `utility_min`, free space where a frontier fell below
        it. The node filters do not run in this mode.

        Args:
            frontiers_3d: (K, 3) or (K, 4) tensor of frontier voxel centres (world xyz; a fourth
                column is ignored), CPU or CUDA; other shapes raise `ValueError`. Not read when
                `apply` is False.
            box: `((cx, cy, cz), (hx, hy, hz))`: centre and half sizes in metres of the 3-D frontier
                search; None makes every node count as inside.
            occ: The `TareOccupancyGrid` whose occupied voxels block the line of sight, passed on to
                `visible_counts`; None = no occlusion test.
            robot_xy: (x, y) of the robot in the world frame, metres, or None to leave the
                trajectory unchanged.
            use_z: True for `elevation_map` input: the box test includes z and the `tare_z_band`
                test is applied. False ignores both.
            apply: True rescores the nodes inside the box from `frontiers_3d`. False keeps the
                stored utilities; the visited update and the type re-derivation still run.

        Outputs:
            node types (in place): `global_builder._global_node_types`: 2 where the utility reaches
                `utility_min`, 1 where a frontier dropped below it.
            _utility_by_id, _visited_by_id (in place): Per-node-ID tables on the graph's device:
                float32 visible-voxel count and bool sticky visited flag.
            last_frontier_stats (in place): Keys `applied`, `visited`, `frontier_nodes`,
                `utility_sum`, `trajectory_points`, and with `apply` also `voxels`, `nodes_in_box`,
                `scored`.
        """
        from nav_graph.mapping.visibility import visible_counts
        cfg = self.config.frontier
        b = self.global_builder
        st = self.last_frontier_stats
        if robot_xy is not None:
            self._record_visit(robot_xy)
        N = b._global_ids.shape[0]
        if N == 0:
            st.update(applied=False, frontier_nodes=0)
            return
        dev = b._global_pos.device
        ids = b._global_ids.long()
        n_id = int(ids.max()) + 1
        self._utility_by_id = self._id_table(self._utility_by_id, n_id, torch.float32, dev)
        self._visited_by_id = self._id_table(self._visited_by_id, n_id, torch.bool, dev)
        pos = b._global_pos
        if self._visit_xy is not None:
            self._visited_by_id[ids[self._near_xy(pos[:, :2], self._visit_xy, cfg.utility_visit_radius)]] = True
        visited = self._visited_by_id[ids]
        if apply:
            f3 = torch.as_tensor(frontiers_3d)
            if f3.numel() == 0:
                vox = torch.zeros((0, 3), dtype=torch.float32, device=dev)
            elif f3.dim() == 2 and f3.shape[1] in (3, 4):
                vox = f3[:, :3].to(device=dev, dtype=torch.float32)
            else:
                raise ValueError(f"frontiers_3d must be (K, 3) or (K, 4), got {tuple(f3.shape)}")
            in_box = self._in_box(pos, box, use_z)
            cand = in_box & ~visited
            util = torch.zeros(N, dtype=torch.float32, device=dev)
            if bool(cand.any()) and vox.shape[0]:
                p = pos[cand]
                eyes = p + torch.tensor([0.0, 0.0, cfg.utility_eye_height], device=dev)
                util[cand] = visible_counts(eyes, vox, cfg.utility_range, occ, ground_z=p[:, 2],
                                            z_band=cfg.tare_z_band if use_z else None).float()
            self._utility_by_id[ids[in_box]] = util[in_box]
            if not cfg.tare_keep_outside_box:
                self._utility_by_id[ids[~in_box]] = 0.0
            st.update(voxels=int(vox.shape[0]), nodes_in_box=int(in_box.sum()), scored=int(cand.sum()))
        self._utility_by_id[ids[visited]] = 0.0
        u = self._utility_by_id[ids]
        types = b._global_node_types
        front = u >= cfg.utility_min
        types[(types == 2) & ~front] = 1
        types[front] = 2
        st.update(applied=apply, visited=int(visited.sum()), frontier_nodes=int(front.sum()),
                  utility_sum=float(u.sum()), trajectory_points=int(self._visit_xy.shape[0]) if self._visit_xy is not None else 0)

    def _node_filters(self) -> Optional[tuple]:
        """Node filters for the current mode (``FrontierConfig.node_filters``; None = grid's set).

        Why: The frontier modes have different default node filters and
        `FrontierConfig.node_filters` can override them; `_update_frontiers_tare` asks here which
        filters to run. Grid mode passes `node_filters` straight to `_filter_frontiers` instead.

        What: Returns `frontier.node_filters` as a tuple when it is set. Otherwise it returns
        `("odom",)` in tare mode and None in every other mode, which `_filter_frontiers` reads as
        its default set.

        Returns:
            filters: Tuple of filter names, or None for the default set of `_filter_frontiers`
                (odom, degree and, when enabled, angular gap).
        """
        cfg = self.config.frontier
        if cfg.node_filters is not None:
            return tuple(cfg.node_filters)
        return ("odom",) if cfg.mode == "tare" else None

    @staticmethod
    def _in_box(pos: torch.Tensor, box: Optional[tuple], use_z: bool, pad_xy: float = 0.0) -> torch.Tensor:
        """(N,) bool: node inside TARE's box ``((cx, cy, cz), (hx, hy, hz))`` (z only if ``use_z``; None = all).

        Why: Labels and utilities are re-derived only where the 3-D frontier search looked;
        `_update_frontiers_tare`, `_update_frontiers_utility` and `_tare_votes` use this test to
        split the nodes.

        What: Axis-aligned box test on node positions: |x - cx| <= hx + `pad_xy` and |y - cy| <= hy
        + `pad_xy`, and with `use_z` also |z - cz| <= hz. With `box` None every node counts as
        inside.

        Args:
            pos: (N, 3) float tensor of node positions, world xyz in metres.
            box: `((cx, cy, cz), (hx, hy, hz))`: centre and half sizes in metres, or None.
            use_z: Whether z is tested as well (True for `elevation_map` input).
            pad_xy: Extra margin in metres added to the x and y half sizes only.

        Returns:
            mask: (N,) bool tensor on the device of `pos`: True for nodes inside the box.
        """
        if box is None:
            return torch.ones(pos.shape[0], dtype=torch.bool, device=pos.device)
        c, h = box
        m = ((pos[:, 0] - float(c[0])).abs() <= float(h[0]) + pad_xy) & \
            ((pos[:, 1] - float(c[1])).abs() <= float(h[1]) + pad_xy)
        if use_z:
            m &= (pos[:, 2] - float(c[2])).abs() <= float(h[2])
        return m

    def _near_xy(self, q_xy: torch.Tensor, ref_xy: torch.Tensor, radius: float) -> torch.Tensor:
        """(Q,) bool: some reference point lies within ``radius`` of the query point in xy.

        Why: Several rules ask whether a point has any reference point within a radius (a 2-D cell
        near a voxel, a remembered node near a voxel, a node near the trajectory); this answers it
        without building an unbounded distance matrix.

        What: Computes xy distances with `torch.cdist` in chunks of query rows, sized so that one
        block has at most `_CDIST_CHUNK` elements, and compares each row's minimum with `radius`. It
        returns all False when either set is empty.

        Args:
            q_xy: (Q, 2) float tensor of query points, world xy in metres.
            ref_xy: (R, 2) float tensor of reference points on the same device.
            radius: Distance threshold in metres, inclusive.

        Returns:
            near: (Q,) bool tensor on the device of `q_xy`: True where some reference point lies
                within `radius`.
        """
        out = torch.zeros(q_xy.shape[0], dtype=torch.bool, device=q_xy.device)
        if q_xy.shape[0] == 0 or ref_xy.shape[0] == 0:
            return out
        step = max(1, self._CDIST_CHUNK // ref_xy.shape[0])
        for s in range(0, q_xy.shape[0], step):            # memory chunks, normally one
            out[s:s + step] = torch.cdist(q_xy[s:s + step], ref_xy).min(dim=1).values <= radius
        return out

    def _tare_votes(self, pos: torch.Tensor, vox: torch.Tensor, box: Optional[tuple], use_z: bool) -> torch.Tensor:
        """(N,) bool: nodes chosen by at least ``tare_min_votes`` TARE frontier voxels.

        Every voxel votes for its nearest node in xy within ``frontier_to_graph_distance_threshold`` among the nodes
        whose z satisfies ``tare_z_band`` (``voxel_z - node_z``; elevation_map input only). Candidates are the nodes
        inside the box grown by the snap distance in xy (no z test: the band does it).

        Why: The labelling rule of `tare` mode: each 3-D frontier voxel picks the graph node that
        stands for it, so a node becomes a frontier only where frontier voxels are.

        What: Candidates are the nodes inside the box grown by the snap distance in xy (no z test),
        with keypose nodes excluded. Each voxel votes for its nearest candidate in xy when the
        distance is at most `frontier_to_graph_distance_threshold`; with `use_z`, candidates whose
        `voxel_z - node_z` lies outside `tare_z_band` are not eligible for that voxel. Nodes with at
        least `tare_min_votes` votes are returned, and the number of voxels that found a node is
        written to `last_frontier_stats["voxels_snapped"]` (not written when there is no voxel or no
        candidate). The distance matrix is processed in chunks of at most `_CDIST_CHUNK` elements.

        Args:
            pos: (N, 3) float32 tensor of all node positions on the graph's device, world xyz in
                metres.
            vox: (V, 3) float32 tensor of frontier voxel centres on the same device, world xyz in
                metres.
            box: `((cx, cy, cz), (hx, hy, hz))` of the frontier search in metres, or None for no box
                limit.
            use_z: True applies the `tare_z_band` test (elevation input); False ignores z.

        Returns:
            voted: (N,) bool tensor: True for nodes that received at least `tare_min_votes` votes.
        """
        cfg = self.config.frontier
        N = pos.shape[0]
        out = torch.zeros(N, dtype=torch.bool, device=pos.device)
        snap = cfg.frontier_to_graph_distance_threshold
        cand = torch.nonzero(self._in_box(pos, box, False, pad_xy=snap) & ~self.global_builder.get_keypose_mask(),
                             as_tuple=True)[0]                  # keyposes are never frontier targets (_snap_to_nodes)
        if vox.shape[0] == 0 or cand.numel() == 0:
            return out
        p = pos[cand]
        lo, hi = (float(v) for v in cfg.tare_z_band)
        best_d = torch.empty(vox.shape[0], device=pos.device)
        best_j = torch.empty(vox.shape[0], dtype=torch.long, device=pos.device)
        step = max(1, self._CDIST_CHUNK // p.shape[0])
        for s in range(0, vox.shape[0], step):              # memory chunks, normally one
            v = vox[s:s + step]
            d = torch.cdist(v[:, :2], p[:, :2])              # (V, M)
            if use_z:
                dz = v[:, 2:3] - p[None, :, 2]
                d = d.masked_fill((dz < lo) | (dz > hi), float("inf"))
            best_d[s:s + step], best_j[s:s + step] = d.min(dim=1)
        valid = best_d <= snap
        votes = torch.zeros(p.shape[0], dtype=torch.long, device=pos.device)
        votes.scatter_add_(0, best_j[valid], torch.ones_like(best_j[valid]))
        out[cand[votes >= cfg.tare_min_votes]] = True
        self.last_frontier_stats["voxels_snapped"] = int(valid.sum())
        return out

    def _filter_frontiers(self, filters: Optional[tuple] = None):
        """Remove frontiers too close to odom history or with too many edges.

        ``filters``: which of ``"odom"``, ``"degree"``, ``"angular_gap"`` run; None = odom + degree + angular gap
        (if ``use_angular_gap_filter``), the grid-mode default.

        Why: A node labelled from a frontier is not a useful exploration target when the robot has
        already been there or when it lies in the interior of the graph; this demotes such nodes to
        free space. Called by `update` in grid mode, by `_update_frontiers_tare` and by the two ROS
        benchmark nodes.

        What: Takes all nodes of type frontier and applies up to three tests: `odom` (the nearest
        recorded robot position is closer than `odom_proximity_threshold`; a SciPy KD-tree on the
        CPU over the odom history of at most 500 positions), `degree` (more than
        `max_edge_connectivity` incident edges, counted with one `bincount` over all edge endpoints)
        and `angular_gap` (`_angular_gap_filter`). A node that fails any selected test gets type 1
        in place; no node is removed. It also stores wall-clock sub-timings in `_filter_subtimings`
        and calls `torch.cuda.synchronize()` four times for them.

        Args:
            filters: Tuple naming the tests to run, any of `odom`, `degree`, `angular_gap`; an empty
                tuple runs none. None = `odom` and `degree`, plus `angular_gap` when
                `frontier.use_angular_gap_filter` is set.

        Outputs:
            node types (in place): `global_builder._global_node_types`: failing frontier nodes
                change from 2 to 1.
        """
        import time as _time
        _use_cuda = torch.cuda.is_available()
        self._filter_subtimings = {}
        if filters is None:
            filters = ("odom", "degree") + (("angular_gap",) if self.config.frontier.use_angular_gap_filter else ())

        builder = self.global_builder
        if builder._global_ids.shape[0] == 0:
            return

        frontier_mask = builder._global_node_types == 2
        # frontier mask[i] -> is the Node ID: builder._global_ids[i] a frontier or not.
        if not frontier_mask.any():
            return

        # -- setup: extract frontier indices & positions --
        t0 = _time.perf_counter()
        frontier_indices = torch.nonzero(frontier_mask, as_tuple=True)[0]
        frontier_positions = builder._global_pos[frontier_indices, :2].cpu().numpy()
        n_before = len(frontier_positions)
        if _use_cuda:
            torch.cuda.synchronize()
        self._filter_subtimings["setup"] = _time.perf_counter() - t0

        # Odom proximity filter
        # TODO: odom_history filtering is being done on the CPU. 
        t0 = _time.perf_counter()
        valid_mask = np.ones(len(frontier_positions), dtype=bool)
        if "odom" in filters and self._odom_history:
            odom_arr = np.array(self._odom_history)
            from scipy.spatial import KDTree
            tree = KDTree(odom_arr)
            dists, _ = tree.query(frontier_positions, k=1)
            valid_mask = dists >= self.config.frontier.odom_proximity_threshold
        n_after_odom = int(valid_mask.sum())
        self._filter_subtimings["odom_proximity"] = _time.perf_counter() - t0

        # Edge connectivity filter
        t0 = _time.perf_counter()
        max_conn = self.config.frontier.max_edge_connectivity
        if "degree" in filters and builder._global_edge_ids.shape[0] > 0:
            frontier_ids = builder._global_ids[frontier_indices]
            all_endpoints = builder._global_edge_ids.flatten()
            # one count per node ID, read at the frontier IDs. (A dense (2E, F) comparison here cost up to
            # ~500 MiB per call and left the torch allocator holding it for the rest of the run.)
            degrees = torch.bincount(all_endpoints, minlength=int(builder._next_node_id))[frontier_ids]

            valid_mask = valid_mask & (degrees <= max_conn).cpu().numpy()
        n_after_conn = int(valid_mask.sum())
        if _use_cuda:
            torch.cuda.synchronize()
        self._filter_subtimings["edge_connectivity"] = _time.perf_counter() - t0

        # Angular gap filter: demote frontiers whose neighbors surround them
        t0 = _time.perf_counter()
        if "angular_gap" in filters:
            n_before_gap = int(valid_mask.sum())
            valid_mask = valid_mask & self._angular_gap_filter(
                frontier_indices, frontier_positions, builder
            )
            n_after_gap = int(valid_mask.sum())
        if _use_cuda:
            torch.cuda.synchronize()
        self._filter_subtimings["angular_gap"] = _time.perf_counter() - t0

        # Demote invalid
        t0 = _time.perf_counter()
        if not np.all(valid_mask):
            invalid_local = torch.from_numpy(np.where(~valid_mask)[0]).to(frontier_indices.device)
            builder._global_node_types[frontier_indices[invalid_local]] = 1
        if _use_cuda:
            torch.cuda.synchronize()
        self._filter_subtimings["demote"] = _time.perf_counter() - t0

## TODO: fix _angular_gap_filter, frontier_positions is not needed here.   
    def _angular_gap_filter(
        self,
        frontier_indices: torch.Tensor,
        frontier_positions: np.ndarray,
        builder,
    ) -> np.ndarray:
        """Return a boolean mask (len = num frontiers) using angular gap analysis.

        Fully GPU-parallel implementation using grid-based spatial hashing to
        avoid the O(F×N) pairwise distance matrix.  Scales as O(N + F×k) where
        k is the average number of nodes within ``angular_gap_radius``.

        Algorithm:
          1. Hash all N nodes into grid cells of size ``radius``.
          2. For each frontier, look up nodes in the 3×3 cell neighbourhood
             via ``searchsorted`` on the sorted hash array  →  sparse
             (frontier, neighbour) pair list.
          3. Compute angles for those pairs only.
          4. Lexicographic sort by (frontier, angle), then vectorised
             segment-max gap computation using ``scatter_reduce``.

        Why: A frontier node with neighbours all around it lies inside explored space, not at its
        edge; this test finds those nodes for `_filter_frontiers`.

        What: For every frontier node it collects all other graph nodes within `angular_gap_radius`
        in xy, using a hash grid with cells of that size and a 3 x 3 cell lookup, so no full
        frontier-by-node distance matrix is built. It computes the bearing to each neighbour, sorts
        the bearings per frontier and takes the largest gap between consecutive ones, the
        wrap-around gap included. A frontier is rejected when that largest gap is below
        `angular_gap_min_gap_deg`; a frontier with no neighbour in range is kept. All steps run on
        the GPU; only the returned mask is NumPy.

        Args:
            frontier_indices: (F,) long tensor on the graph's device: row indices (not node IDs) of
                the frontier nodes in the global arrays.
            frontier_positions: (F, 2) NumPy xy of the same nodes. Not used: the positions are read
                again from `builder`.
            builder: The `GlobalGraphGenerator` whose `_global_pos` supplies the positions of all
                nodes.

        Returns:
            keep: (F,) NumPy bool array aligned with `frontier_indices`: False where the node should
                be demoted.
        """
        cfg = self.config.frontier
        device = builder._global_pos.device
        F = frontier_indices.shape[0]
        radius = cfg.angular_gap_radius
        min_gap_rad = cfg.angular_gap_min_gap_deg * (torch.pi / 180.0)

        all_xy = builder._global_pos[:, :2]          # (N, 2) — GPU
        N = all_xy.shape[0]
        f_xy = all_xy[frontier_indices]               # (F, 2) — GPU

        # ── 1. Grid hash ────────────────────────────────────────────────
        cell = radius  # cell size = search radius ⇒ 3×3 neighbourhood suffices
        cx = torch.floor(all_xy[:, 0] / cell).long()
        cy = torch.floor(all_xy[:, 1] / cell).long()
        cx_min, cy_min = cx.min(), cy.min()
        cx = cx - cx_min
        cy = cy - cy_min
        W = int(cx.max().item()) + 1
        node_hash = cy * W + cx                       # (N,)

        sorted_hash, sort_perm = node_hash.sort()     # O(N log N)

        # Frontier cell coords (same offset)
        fcx = torch.floor(f_xy[:, 0] / cell).long() - cx_min
        fcy = torch.floor(f_xy[:, 1] / cell).long() - cy_min

        # ── 2. Candidate cells (3×3 neighbourhood) ─────────────────────
        off = torch.tensor([-1, 0, 1], device=device)
        ox, oy = torch.meshgrid(off, off, indexing="ij")      # each (3,3)
        ox, oy = ox.reshape(-1), oy.reshape(-1)               # (9,)

        cand_hash = (fcy.unsqueeze(1) + oy) * W + (fcx.unsqueeze(1) + ox)  # (F, 9)
        flat_cand = cand_hash.reshape(-1)                      # (F*9,)

        starts = torch.searchsorted(sorted_hash, flat_cand)
        ends   = torch.searchsorted(sorted_hash, flat_cand, right=True)
        counts = (ends - starts).clamp(min=0)                  # (F*9,)

        total_pairs = int(counts.sum().item())
        if total_pairs == 0:
            return np.ones(F, dtype=bool)

        # ── 3. Expand to (frontier, node) pairs ────────────────────────
        # Frontier index for each pair
        cell_f_idx = torch.arange(F, device=device).unsqueeze(1).expand(F, 9).reshape(-1)
        pair_f = torch.repeat_interleave(cell_f_idx, counts)  # (P,)

        # Node index for each pair
        cum = torch.zeros_like(counts)
        cum[1:] = counts[:-1].cumsum(0)
        local_off = torch.arange(total_pairs, device=device) - torch.repeat_interleave(cum, counts)
        sorted_pos = (torch.repeat_interleave(starts, counts) + local_off).clamp(max=N - 1)
        pair_n = sort_perm[sorted_pos]                         # (P,)

        # ── 4. Prune: remove self-links and out-of-radius ──────────────
        pf_xy = f_xy[pair_f]
        pn_xy = all_xy[pair_n]
        dist_sq = ((pn_xy - pf_xy) ** 2).sum(dim=1)
        valid = (dist_sq <= radius * radius) & (pair_n != frontier_indices[pair_f])

        pair_f = pair_f[valid]
        pf_xy = pf_xy[valid]
        pn_xy = pn_xy[valid]
        P = pair_f.shape[0]

        if P == 0:
            return np.ones(F, dtype=bool)

        # ── 5. Angles ──────────────────────────────────────────────────
        dx = pn_xy[:, 0] - pf_xy[:, 0]
        dy = pn_xy[:, 1] - pf_xy[:, 1]
        angles = torch.atan2(dy, dx)                           # [-π, π]

        # ── 6. Lexicographic sort (frontier, angle) ────────────────────
        #   Two-pass stable sort: first by angle, then by frontier index.
        order = angles.argsort()
        angles = angles[order];  pair_f = pair_f[order]
        order = pair_f.argsort(stable=True)
        angles = angles[order];  pair_f = pair_f[order]

        # ── 7. Segment-max gap computation ─────────────────────────────
        # Group boundaries
        boundary = torch.ones(P, dtype=torch.bool, device=device)
        if P > 1:
            boundary[1:] = pair_f[1:] != pair_f[:-1]
        grp_starts = torch.nonzero(boundary, as_tuple=True)[0]
        G = grp_starts.shape[0]
        grp_ends = torch.cat([grp_starts[1:], torch.tensor([P], device=device)])
        grp_sizes = grp_ends - grp_starts
        grp_frontier = pair_f[grp_starts]                      # which frontier

        # Consecutive gaps (ignore cross-group)
        consec = angles[1:] - angles[:-1]                      # (P-1,)
        if P > 1:
            consec[boundary[1:]] = -1.0                        # sentinel

        # Max consecutive gap per group via scatter_reduce
        grp_id = torch.repeat_interleave(
            torch.arange(G, device=device), grp_sizes
        )
        # There are P-1 gaps; use group id of the left element of each gap
        gap_gid = grp_id[:-1]                                  # (P-1,)
        max_consec = torch.full((G,), -1.0, device=device)
        if consec.shape[0] > 0:
            max_consec.scatter_reduce_(0, gap_gid, consec, reduce="amax",
                                       include_self=False)
        max_consec = max_consec.clamp(min=0.0)

        # Wrap-around gap per group
        first_a = angles[grp_starts]
        last_a  = angles[grp_ends - 1]
        wrap_gap = 2.0 * torch.pi - (last_a - first_a)

        max_gap = torch.maximum(max_consec, wrap_gap)

        # ── 8. Apply threshold ─────────────────────────────────────────
        keep = np.ones(F, dtype=bool)
        demote = (max_gap < min_gap_rad)
        if demote.any():
            keep[grp_frontier[demote].cpu().numpy()] = False

        return keep

    def _get_result(
        self,
        frontiers_raw: Optional[torch.Tensor] = None,
        run_layers: bool = True,
    ) -> NavGraphResult:
        """Why: The one place where the live graph is packed into a `NavGraphResult`; `update`,
        `get_graph`, `build_from_image`, the ROS benchmark nodes and
        `benchmarks/speedups/bench_builder.py` call it.

        What: Reads the five graph tensors from `GlobalGraphGenerator.get_global_graph()` without
        copying them. With `run_layers`, at least one registered layer and at least one node, it
        builds a `GraphContext` (robot position = the last odom-history entry, plus the yaw, grid,
        resolution and origin stored by `update`) and runs `GraphLayerRegistry.compute_all`. It adds
        the keypose mask and, when `frontier.mode` is `utility`, the per-node utility from
        `_utility_of`.

        Args:
            frontiers_raw: (F, 2) float32 tensor of this frame's raw 2-D frontier cells, world xy in
                metres, stored unchanged as the result's `frontiers`; None when there are none.
            run_layers: False skips the scoring layers: `node_scores` stays None and
                `score_layer_names` empty.

        Returns:
            result: `NavGraphResult`. Its node and edge tensors are the builder's own storage, so a
                result kept across frames can see its `node_types` change in place until nodes are
                added or removed.
        """
        pos, ids, types, edge_ids, edge_weights = self.global_builder.get_global_graph()

        # Compute graph layer scores on the finalized graph
        node_scores = None
        score_names = []
        if run_layers and len(self._layer_registry) > 0 and pos.shape[0] > 0:
            robot_xy = self._odom_history[-1] if self._odom_history else None
            ctx = GraphContext(
                node_positions=pos,
                node_types=types,
                node_ids=ids,
                edge_index=edge_ids,
                edge_weights=edge_weights,
                robot_position=robot_xy,
                robot_yaw=self._last_robot_yaw,
                occupancy_grid=self._last_grid,
                grid_resolution=self._last_resolution,
                grid_origin=self._last_origin,
                device=pos.device,
            )
            node_scores, score_names = self._layer_registry.compute_all(ctx)

        return NavGraphResult(
            node_positions=pos,
            node_ids=ids,
            node_types=types,
            edge_index=edge_ids,
            edge_weights=edge_weights,
            frontiers=frontiers_raw,
            node_scores=node_scores,
            score_layer_names=score_names,
            keypose_mask=self.global_builder.get_keypose_mask(),
            frontier_utility=self._utility_of(ids) if self.config.frontier.mode == "utility" else None,
        )