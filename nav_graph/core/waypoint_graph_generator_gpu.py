from __future__ import annotations

import math
from dataclasses import dataclass

import cupy as cp
import cupyx.scipy.ndimage as cp_ndi
import numpy as np
import torch

@dataclass
class WaypointGraphGeneratorConfig:
    """Configuration for GPU waypoint graph generation.

    All distance parameters are in meters; pixel conversions happen internally.

    What: Settings of the GPU sampler; distances are in metres and are converted to pixels with the
    map resolution at build time. `NavigationGraphBuilder._setup` fills every field from the field
    of the same name in `NavGraphConfig`.
    """
    # Unitless multiplier on `safety_distance`: free pixels closer than factor x safety distance to
    # an occupied or unknown pixel or to the image border form the inflated zone, where no node is
    # kept; boundary nodes sit on its outer edge. Must be greater than 1.
    boundary_inflation_factor: float = 1.1      # multiplier on safety_distance for obstacle dilation
    # Target spacing d of boundary nodes in metres. Random mode keeps one ring pixel in `int(d / (2
    # * resolution))` and then enforces a spacing of at least max(d, `merge_node_distance`);
    # structured mode takes every `int(d / resolution)`-th pixel along each traced ring component.
    boundary_sample_distance: float = 0.4       # stride between boundary samples (m)
    # Free-space sampling adds nodes until no safe free pixel is farther than this many metres from
    # a node or from the inflated zone (at most 12 rounds). Also the pitch of the lattice in
    # `uniform` mode and of the grid used for a fully free image.
    free_space_sampling_threshold: float = 0.4  # max allowed dist-to-node for any free pixel (m)

    # Prune radius in metres: a node closer than this to a node earlier in the list is dropped. Also
    # the lower bound on the spacing enforced inside boundary and free-space sampling.
    merge_node_distance: float = 0.25           # merge nodes closer than this (m)

    # Robot radius / clearance in metres, used when `build_graph_from_grid_map` is not given one;
    # times `boundary_inflation_factor` it is the inflation radius. Not validated.
    safety_distance: float = 0.2              # robot radius / clearance (m)
    # For images that are not int8: pixel values strictly above this are free. Ignored for int8
    # images, where only 0 is free. The build argument of the same name overrides it.
    occupancy_threshold: int = 127            # uint8 maps: values > threshold = free

    # `native` mode: run the boundary-ring stage. Ignored in `uniform` mode.
    use_boundary_sampling: bool = True
    # `native` mode: run the free-space stage. Ignored in `uniform` mode.
    use_free_space_sampling: bool = True
    # "native": boundary + free-space stages; "uniform": a WORLD-anchored lattice of
    # `free_space_sampling_threshold` pitch over safe-free cells replaces them (the
    # ARiADNE-style condition; same rule as batch/waypoint_generator._uniform_lattice)
    # `native`: boundary and free-space stages. `uniform`: a world-anchored lattice of pitch
    # `free_space_sampling_threshold` over the safe free pixels replaces both (the ARiADNE-style
    # condition). Not validated: any other string behaves as `native`.
    sampling_mode: str = "native"
    # Run the close-node prune (`merge_node_distance`) after sampling.
    prune_graph: bool = True

    # Radius (cells) of a NaN-aware min-filter applied to the elevation map
    # before per-node Z is sampled. Counters grazing-angle LiDAR bias that
    # puffs up boundary-node Z. Kernel is 2*r + 1; 0 disables.
    # Radius r in cells of a NaN-aware minimum filter applied to the elevation map before node z is
    # read from it (window 2r + 1). It lowers node z to the lowest nearby surface, against heights
    # raised by grazing LiDAR returns. 0 disables it; negative values are rejected.
    elevation_min_filter_radius: int = 0

    # When True, boundary nodes are placed by tracing each wall contour on CPU
    # (via connected-component labelling + greedy nearest-neighbour walk) and
    # sampling every boundary_sample_distance metres along the arc.
    # When False (default), a faster pure-GPU random subsample is used instead.
    # True: boundary nodes are placed by tracing each ring component on the CPU and taking evenly
    # spaced pixels along it (repeatable, slower). False: a random subsample on the GPU drawn from
    # CuPy's global generator, so the nodes differ from call to call unless `cp.random.seed` is set.
    structured_boundary_sampling: bool = False

    def __post_init__(self):
        """Why: Reports an invalid setting when the config is created instead of during a build.

        What: Raises `ValueError` if `boundary_sample_distance`, `free_space_sampling_threshold` or
        `merge_node_distance` is not positive, if `boundary_inflation_factor` is not greater than
        1.0, or if `elevation_min_filter_radius` is negative. `safety_distance` and `sampling_mode`
        are not checked.
        """
        for name in (
            "boundary_sample_distance",
            "free_space_sampling_threshold",
            "merge_node_distance",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"'{name}' must be > 0, got {getattr(self, name)}")
        if self.boundary_inflation_factor <= 1.0:
            raise ValueError("'boundary_inflation_factor' must be > 1.0")
        if self.elevation_min_filter_radius < 0:
            raise ValueError("'elevation_min_filter_radius' must be >= 0")


class WaypointGraphGeneratorGPU:
    """GPU-native waypoint graph generator.

    Takes an occupancy grid as a CUDA tensor and returns node positions
    in the same tensor layout used by GlobalGraphGenerator:

        pos        (N, 3)  float32  world XYZ (z=0)
        node_types (N,)    int32    1 = free_space (all nodes here are free_space)

    No edges are produced here — edge construction is handled upstream by
    GlobalGraphGenerator.add_local_graph, exactly as with the CPU version.

    Occupancy convention (matches the rest of this repo's input side):
        int8  -1 = unknown,  0 = free,  100 = occupied
    OR
        uint8  values > occupancy_threshold = free
    Both are accepted; pass occupancy_threshold=127 for the uint8 form.

    What: Samples the candidate nodes of one local occupancy image on the GPU and returns them as an
    (N, 3) world-position tensor plus an (N,) type tensor that is all 1 (free space); it builds no
    edges. The distance transform, inflation mask, elevation and transform of the last build stay on
    the instance, where the deployment nodes and `KeyposeGraph.ground_z` read them. With
    `record_debug = True` every build also fills `last_debug` with the stage that produced each node
    and the candidates that were dropped.
    """

    def __init__(self, config: WaypointGraphGeneratorConfig | None = None):
        """Why: Creates an idle generator; `NavigationGraphBuilder._setup` builds one and keeps it as
        `local_generator` for the life of the builder.

        What: Stores the config (a default one when None) and resets the per-build state:
        resolution, safety distance, transform, image size, the CuPy distance transform and
        inflation mask, and the elevation tensor. It also sets `record_debug` to False and
        `last_debug` to None.

        Args:
            config: Sampler settings; None creates `WaypointGraphGeneratorConfig()` with its
                defaults.
        """
        self._config = config or WaypointGraphGeneratorConfig()

        # set during build_graph_from_grid_map
        self._resolution: float | None = None
        self._safety_distance: float | None = None
        self._x_offset: float = 0.0
        self._y_offset: float = 0.0
        self._cos_rot: float = 1.0
        self._sin_rot: float = 0.0
        self._H: int = 0
        self._W: int = 0

        # intermediate maps (cupy arrays, reused across calls)
        self._dist_transform: cp.ndarray | None = None   # (H, W) float32, dist-to-obstacle per pixel
        self._inflated_map: cp.ndarray | None = None     # (H, W) uint8, 1 = inside inflation radius

        # optinal per node Z-source - (H,W) float32 CUDA Tensor, set per call
        self._elevation: torch.Tensor | None = None

        # Opt-in record of the last build for visualisation / tuning (off: no extra work). When True, every build sets
        # ``last_debug``: ``stage`` (N,) int8 per output node, aligned with the returned ``pos`` (STAGE_* below);
        # ``cand_rows`` / ``cand_cols`` / ``cand_stage`` = every candidate before the inflation removal and the
        # close-node prune; ``cand_kept`` (bool, same order) = it survived both; ``counts`` per stage and step;
        # ``inflation_px``; ``full_free`` (the fully-free shortcut ran, no inflation map). Pixels are in the input
        # image's (row, col); ``_pixels_to_world_tensor`` converts them with the last build's offsets.
        self.record_debug: bool = False
        self.last_debug: dict | None = None

    # STAGE_BOUNDARY: Stage id 0 in `last_debug`: the node came from boundary sampling. The four
    #   constants are assigned together from the tuple 0, 1, 2, 3, so each has one value, not the
    #   whole tuple.
    # STAGE_FREE_SPACE: Stage id 1 in `last_debug`: the node came from free-space sampling.
    # STAGE_LATTICE: Stage id 2 in `last_debug`: the node is a site of the uniform lattice
    #   (`sampling_mode = "uniform"`).
    # STAGE_FULL_GRID: Stage id 3 in `last_debug`: the node belongs to the regular grid used for a
    #   fully free image.
    STAGE_BOUNDARY, STAGE_FREE_SPACE, STAGE_LATTICE, STAGE_FULL_GRID = 0, 1, 2, 3

    def build_graph_from_grid_map(
        self,
        image: torch.Tensor | np.ndarray,                    # (H, W) on CUDA, int8 or uint8
        resolution: float,
        safety_distance: float | None = None,   # overrides config.safety_distance if given
        occupancy_threshold: int | None = None, # overrides config.occupancy_threshold if given
        x_offset: float = 0.0,
        y_offset: float = 0.0,
        rotation: float = 0.0,
        elevation: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build waypoint graph nodes from an occupancy grid.

        Args:
            image:              CUDA tensor or np.ndarray (H, W). int8 (-1/0/100) or uint8 (0-255).
            resolution:         Meters per pixel.
            safety_distance:    Robot radius in meters. If None, uses config value.
            occupancy_threshold:Threshold for uint8 maps; ignored for int8 maps.
                                If None, uses config value.
            x_offset, y_offset: World-frame translation of the map origin.
            rotation:           Map-to-world rotation in radians.
            elevation:          Optional (H, W) elevation map — SAME shape and
                                orientation as ``image``. When given, each node's
                                Z is sampled from this map at the node's own pixel
                                (NaN cells fall back to 0.0). When None, Z = 0.

        Returns:
            pos        (N, 3) float32 CUDA tensor — world XYZ of each waypoint (z=0).
            node_types (N,)   int32   CUDA tensor — all 1 (free_space).

        Why: Entry point, called once per frame by `NavigationGraphBuilder.update` (and by
        `build_from_image`): it turns the local occupancy image into the node positions that
        `GlobalGraphGenerator.add_local_graph_gpu` then merges into the global graph.

        What: Moves the image to CUDA and marks its free pixels; a fully free image returns a
        regular grid at once. Otherwise it computes the distance transform and inflation mask and
        samples candidates: the world-anchored lattice in `uniform` mode, or the boundary ring
        followed by free-space sampling in `native` mode. Candidates inside the inflated zone are
        dropped, nodes closer than `merge_node_distance` to an earlier one are pruned, and the
        surviving pixels become world cell centres with z read from the elevation map (0 without
        one). Every node gets type 1; with both native stages switched off the result is empty. The
        transform, the maps and the elevation are kept on the instance.

        Args:
            image: (H, W) occupancy image, torch tensor or NumPy array (moved to CUDA when needed).
                int8: only 0 is free, so -1 unknown and 100 occupied are both obstacles; any other
                dtype: values above `occupancy_threshold` are free. Row 0 is the top of the map
                (largest y) and columns run along +x.
            resolution: Cell size in metres per pixel.
            safety_distance: Robot radius in metres for this build; None uses
                `config.safety_distance`, which is what the builder does.
            occupancy_threshold: Free threshold for non-int8 images for this build; None uses
                `config.occupancy_threshold`.
            x_offset: World x of the image centre, in metres (the builder passes the centre of the
                local window).
            y_offset: World y of the image centre, in metres.
            rotation: Rotation of the image about z relative to the world, in radians; the builder
                leaves it at 0.
            elevation: Optional (H, W) height map in metres, NaN where unknown, in the same
                orientation as `image` (tensor or NumPy array); a different shape raises
                `ValueError`. Each node's z is read at its own pixel after the optional minimum
                filter. None gives z = 0.

        Returns:
            pos: (N, 3) float32 tensor on the image's device (CUDA): world x, y, z in metres of each
                node, at the centre of its cell; shape (0, 3) when nothing was sampled.
            node_types: (N,) int32 tensor on the same device, all 1 (free space).
        """
        # image tensor check
        if isinstance(image, np.ndarray):
            # np.flipud / np.rot90 / negative-step slicing produce views with
            # negative strides that torch.from_numpy refuses. Force a contiguous copy.
            image = torch.from_numpy(np.ascontiguousarray(image)).to("cuda")
        elif isinstance(image, torch.Tensor):
            if image.device.type == "cpu":
                image = image.to("cuda")

        if safety_distance is None:
            safety_distance = self._config.safety_distance
        if occupancy_threshold is None:
            occupancy_threshold = self._config.occupancy_threshold

        self._resolution = resolution
        self._safety_distance = safety_distance
        self._x_offset = x_offset
        self._y_offset = y_offset
        self._cos_rot = math.cos(rotation)
        self._sin_rot = math.sin(rotation)
        self._H, self._W = image.shape[:2]
        device = image.device

        # optional elevation map → per-node Z. Must match `image` shape/orientation.
        if elevation is not None:
            if isinstance(elevation, np.ndarray):
                elevation = torch.from_numpy(
                    np.ascontiguousarray(elevation, dtype=np.float32)
                ).to(device)
            else:
                elevation = elevation.to(device=device, dtype=torch.float32).contiguous()
            if tuple(elevation.shape[:2]) != (self._H, self._W):
                raise ValueError(
                    f"elevation shape {tuple(elevation.shape[:2])} "
                    f"!= image shape {(self._H, self._W)}"
                )
            elevation = self._min_filter_elevation(elevation)
        self._elevation = elevation

        # ----------------------------------------------------------------
        # Step 1: binarize → free_map  (1=free, 0=obstacle/unknown)
        # ----------------------------------------------------------------
        free_map = self._binarize(image, occupancy_threshold)  # cupy uint8

        # ----------------------------------------------------------------
        # Trivial case: completely free map → uniform grid
        # ----------------------------------------------------------------
        if bool(free_map.all()):
            pos, node_types = self._create_grid_graph(device)
            if self.record_debug:
                n = pos.shape[0]
                self.last_debug = dict(stage=torch.full((n,), self.STAGE_FULL_GRID, dtype=torch.int8, device=device),
                                       cand_rows=None, cand_cols=None, cand_stage=None, cand_kept=None,
                                       counts={"full_grid": n}, inflation_px=0.0, full_free=True)
            return pos, node_types

        # ----------------------------------------------------------------
        # Step 2: distance transform + inflate obstacles
        # ----------------------------------------------------------------
        self._compute_distance_and_inflation(free_map)

        # ----------------------------------------------------------------
        # Step 3 + 4: sample boundary waypoints
        # ----------------------------------------------------------------
        # pixel coordinates of the free space
        pixel_rows = []
        pixel_cols = []
        stages = []                         # stage id per entry of pixel_rows (debug record only)

        if self._config.sampling_mode == "uniform":
            u_rows, u_cols = self._sample_uniform_lattice()
            pixel_rows.append(u_rows)
            pixel_cols.append(u_cols)
            stages.append(self.STAGE_LATTICE)
        else:
            if self._config.use_boundary_sampling:
                b_rows, b_cols = self._sample_boundary_nodes()
                pixel_rows.append(b_rows)
                pixel_cols.append(b_cols)
                stages.append(self.STAGE_BOUNDARY)

            # ----------------------------------------------------------------
            # Step 5: sample free-space interior waypoints
            # ----------------------------------------------------------------
            if self._config.use_free_space_sampling:
                f_rows, f_cols = self._sample_free_space_nodes(pixel_rows, pixel_cols)
                pixel_rows.append(f_rows)
                pixel_cols.append(f_cols)
                stages.append(self.STAGE_FREE_SPACE)

        if not pixel_rows:
            empty = torch.empty((0, 3), dtype=torch.float32, device=device)
            if self.record_debug:
                self.last_debug = dict(stage=torch.empty((0,), dtype=torch.int8, device=device), cand_rows=None,
                                       cand_cols=None, cand_stage=None, cand_kept=None, counts={},
                                       inflation_px=self._inflation_px(), full_free=False)
            return empty, torch.empty((0,), dtype=torch.int32, device=device)

        rows = cp.concatenate(pixel_rows)  # (N,)
        cols = cp.concatenate(pixel_cols)  # (N,)
        if self.record_debug:
            cand_rows, cand_cols = rows.copy(), cols.copy()
            cand_stage = cp.concatenate([cp.full(r.shape[0], s, dtype=cp.int8) for r, s in zip(pixel_rows, stages)])

        # ----------------------------------------------------------------
        # Step 6: remove nodes that landed inside the inflated zone
        # ----------------------------------------------------------------
        rows, cols = self._remove_inflated_nodes(rows, cols)
        n_after_inflation = int(rows.shape[0]) if self.record_debug else 0

        # ----------------------------------------------------------------
        # Step 7: prune nodes that are too close together
        # ----------------------------------------------------------------
        if self._config.prune_graph and rows.shape[0] > 1:
            rows, cols = self._prune_close_nodes(rows, cols)

        if self.record_debug:
            self._record_debug(cand_rows, cand_cols, cand_stage, rows, cols, n_after_inflation, device)

        # ----------------------------------------------------------------
        # Convert pixel coords → world XYZ tensor
        # ----------------------------------------------------------------
        pos = self._pixels_to_world_tensor(rows, cols, device)
        node_types = torch.ones(pos.shape[0], dtype=torch.int32, device=device)

        return pos, node_types

    # ------------------------------------------------------------------
    # Trivial case — uniform grid for fully free maps
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Debug record (record_debug = True)
    # ------------------------------------------------------------------

    def _inflation_px(self) -> float:
        """Why: Gives the debug record the inflation radius of the last build in pixels.

        What: Returns `boundary_inflation_factor * safety_distance / resolution`, taking an unset
        safety distance as 0 and an unset resolution as 1. The sampling stages compute the same
        expression inline instead of calling this.

        Returns:
            inflation_px: Inflation radius in pixels (float).
        """
        return float(self._config.boundary_inflation_factor * (self._safety_distance or 0.0) / (self._resolution or 1.0))

    def _record_debug(self, cand_rows, cand_cols, cand_stage, rows, cols, n_after_inflation: int, device) -> None:
        """Fill ``last_debug`` (see ``__init__``). The two filters keep a subset of the candidates in order, so a kept
        node is found among the candidates by its pixel.

        Why: Fills `last_debug` at the end of a build when `record_debug` is on, so that
        `scripts/deploy/graph_sources_node.py` can draw which stage produced each node and which
        candidates were dropped.

        What: Finds each surviving node among the candidates by its pixel key (`row * W + col`, with
        a sort and a binary search) and copies that candidate's stage id; it also marks every
        candidate as kept or dropped. It counts candidates and survivors per stage and stores
        everything, with the inflation radius, in `self.last_debug`.

        Args:
            cand_rows: (C,) CuPy integer array: pixel rows of every candidate before the inflation
                removal and the prune.
            cand_cols: (C,) CuPy integer array: pixel columns of the same candidates.
            cand_stage: (C,) CuPy int8 array: the `STAGE_*` id of each candidate.
            rows: (N,) CuPy integer array: pixel rows of the nodes that survived both filters.
            cols: (N,) CuPy integer array: pixel columns of the surviving nodes.
            n_after_inflation: Number of candidates left after the inflation removal and before the
                prune; stored in `counts`.
            device: Torch device on which the record's `stage` tensor is created.

        Outputs:
            self.last_debug (in place): Dict: `stage` (N,) int8 tensor aligned with the returned
                positions; `cand_rows`, `cand_cols`, `cand_stage`, `cand_kept` (CuPy, one entry per
                candidate); `counts` (per stage and per step); `inflation_px`; `full_free` = False.
        """
        W = self._W
        ck = cand_rows.astype(cp.int64) * W + cand_cols.astype(cp.int64)
        fk = rows.astype(cp.int64) * W + cols.astype(cp.int64)
        if ck.size and fk.size:
            order = cp.argsort(ck)
            idx = order[cp.clip(cp.searchsorted(ck[order], fk), 0, ck.size - 1)]
            stage = cand_stage[idx]
        else:
            stage = cp.empty(0, dtype=cp.int8)
        kept = cp.isin(ck, fk)
        counts = {}
        for name, s in (("boundary", self.STAGE_BOUNDARY), ("free_space", self.STAGE_FREE_SPACE),
                        ("lattice", self.STAGE_LATTICE)):
            n = int((cand_stage == s).sum())
            if n:
                counts[name] = n
                counts[f"{name}_kept"] = int((stage == s).sum())
        counts.update(candidates=int(ck.size), after_inflation=int(n_after_inflation), kept=int(fk.size))
        self.last_debug = dict(stage=torch.as_tensor(stage, device=device), cand_rows=cand_rows, cand_cols=cand_cols,
                               cand_stage=cand_stage, cand_kept=kept, counts=counts, inflation_px=self._inflation_px(),
                               full_free=False)

    def _create_grid_graph(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a regular grid of waypoints with a safety-distance margin from the border.

        Why: Shortcut of `build_graph_from_grid_map` for an image in which every pixel is free: a
        regular grid of nodes replaces the distance-transform stages.

        What: Places a node every `max(1, int(free_space_sampling_threshold / resolution))` pixels
        along rows and columns, starting `int(safety_distance / resolution)` pixels inside the
        border, and converts the pixels to world positions. The grid is anchored to the image's
        pixel origin, not to the world, so its phase moves with the window. A safety distance below
        one cell gives a margin of 0 and puts nodes on the first row and column; unlike the CPU
        version it does not check that the image is larger than twice the margin.

        Args:
            device: Torch device for the returned tensors.

        Returns:
            pos: (N, 3) float32 tensor on `device`: world x, y, z in metres of the grid nodes.
            node_types: (N,) int32 tensor on `device`, all 1 (free space).
        """
        H, W = self._H, self._W
        margin = int(self._safety_distance / self._resolution)
        step = max(1, int(self._config.free_space_sampling_threshold / self._resolution))

        rows = torch.arange(margin, H - margin, step, dtype=torch.float32)
        cols = torch.arange(margin, W - margin, step, dtype=torch.float32)
        grid_rows, grid_cols = torch.meshgrid(rows, cols, indexing="ij")
        r = grid_rows.reshape(-1)
        c = grid_cols.reshape(-1)

        pos = self._pixels_to_world_tensor(cp.asarray(r), cp.asarray(c), device)
        node_types = torch.ones(pos.shape[0], dtype=torch.int32, device=device)
        return pos, node_types

    # ------------------------------------------------------------------
    # Uniform lattice (sampling_mode == "uniform")
    # ------------------------------------------------------------------

    def _sample_uniform_lattice(self) -> tuple[cp.ndarray, cp.ndarray]:
        """World-anchored lattice of `free_space_sampling_threshold` pitch over safe-free
        pixels: a pixel is a site iff its world cell index (pixel + window offset in cells)
        is a multiple of the pitch on both axes, so every window samples the same world
        locations and the global merge sees the same nodes again (2026-09-06; the batched
        builder's `_uniform_lattice` is the reference, world y runs against the row index).

        Why: The `uniform` sampling mode (the papers' ARiADNE-style condition): nodes on a lattice
        fixed in the world, so that successive windows sample the same places and the global merge
        sees the same nodes again instead of shifted near-duplicates.

        What: A pixel is a lattice site when its world cell index, the pixel index plus the window
        offset rounded to whole cells, is a multiple of the pitch on both axes; the row index enters
        with a minus sign because world y runs against the rows. The pitch is
        `free_space_sampling_threshold / resolution` rounded, at least 1 pixel. Only sites outside
        the inflated zone are returned.

        Returns:
            rows: (K,) CuPy integer array: pixel rows of the lattice sites that are safe free
                pixels.
            cols: (K,) CuPy integer array: pixel columns of the same sites.
        """
        H, W = self._H, self._W
        step = max(1, int(round(self._config.free_space_sampling_threshold / self._resolution)))
        cx = int(round(self._x_offset / self._resolution)); cy = int(round(self._y_offset / self._resolution))
        cols = cp.arange(W); rows = cp.arange(H)
        col_ok = ((cols + cx) % step) == 0
        row_ok = ((cy - rows) % step) == 0
        sites = row_ok[:, None] & col_ok[None, :] & (self._inflated_map == 0)
        r, c = cp.nonzero(sites)
        return r, c

    # ------------------------------------------------------------------
    # Step 1 — binarize
    # ------------------------------------------------------------------

    def _binarize(self, image: torch.Tensor, threshold: int) -> cp.ndarray:
        """Return cupy uint8 array: 1=free, 0=obstacle/unknown.

        Why: First step of a build: it reduces either occupancy convention to one free mask.
        `examples/08_waypoint_graph_gpu_debug.py` also calls it to draw that mask.

        What: Views the CUDA tensor as a CuPy array without copying. For an int8 image a pixel is
        free only when it equals 0; for any other dtype it is free when its value exceeds
        `threshold`.

        Args:
            image: (H, W) torch tensor on CUDA: int8 with -1 unknown, 0 free, 100 occupied, or
                another dtype (uint8 in the builder, 255 = free) compared against `threshold`.
            threshold: Free threshold for non-int8 images: values strictly above it are free.
                Ignored for int8.

        Returns:
            free: (H, W) CuPy uint8 array: 1 = free, 0 = occupied or unknown.
        """
        img_cp = cp.asarray(image)
        if image.dtype == torch.int8:
            # -1=unknown, 0=free, 100=occupied  →  only 0 is free
            free = (img_cp == 0).astype(cp.uint8)
        else:
            free = (img_cp > threshold).astype(cp.uint8)
        return free

    # ------------------------------------------------------------------
    # Step 2 — distance transform + inflation
    # ------------------------------------------------------------------

    def _compute_distance_and_inflation(self, free_map: cp.ndarray):
        """Compute per-pixel L2 distance to nearest obstacle and the inflated mask.

        Why: Every sampling stage needs the distance from each free pixel to the nearest obstacle:
        the inflated zone keeps nodes away from walls and from unknown space, and its outer edge is
        where boundary nodes go.

        What: Pads the free mask with a one-pixel ring of zeros so that the image border counts as
        an obstacle, runs CuPy's exact Euclidean distance transform and removes the padding. It
        stores the distances in `self._dist_transform` and sets `self._inflated_map` to 1 where the
        distance is below `boundary_inflation_factor * safety_distance / resolution` pixels.

        Args:
            free_map: (H, W) CuPy uint8 array: 1 = free pixel, 0 = occupied or unknown.

        Outputs:
            self._dist_transform (in place): (H, W) CuPy float32: distance in pixels from each pixel
                to the nearest non-free pixel or to the image border; 0 on non-free pixels.
            self._inflated_map (in place): (H, W) CuPy uint8: 1 = obstacle or closer to one than the
                inflation radius (no node allowed), 0 = safe free pixel.
        """
        # pad border with zeros (obstacle) so the EDT reflects map boundary as obstacle
        padded = cp.pad(free_map, 1, mode="constant", constant_values=0)        # (H+2. W+2)
        dist = cp_ndi.distance_transform_edt(padded).astype(cp.float32)         # (H+2, W+2)
        self._dist_transform = dist[1:-1, 1:-1]  # strip pad
        # self._dist_transform has the distance to each obstacle

        inflation_px = (
            self._config.boundary_inflation_factor * self._safety_distance / self._resolution
        )
        self._inflated_map = (self._dist_transform < inflation_px).astype(cp.uint8)

    # ------------------------------------------------------------------
    # Step 3+4 — boundary sampling
    # ------------------------------------------------------------------

    def _sample_boundary_nodes(self) -> tuple[cp.ndarray, cp.ndarray]:
        """Sample waypoints along the boundary of the inflation zone.

        The boundary is the one-pixel ring of safe-free pixels that directly
        border the inflated obstacle zone, found via morphological erosion.

        Dispatches to one of two strategies based on config.structured_boundary_sampling:
          False (default) — pure GPU: random subsample at the requested stride.
          True            — CPU-assisted: label connected components, trace each
                            contour in arc-length order, sample every
                            boundary_sample_distance metres along the path.

        Why: The `native` stage that places nodes where a robot skirts walls: on the one-pixel ring
        of safe free pixels that touch the inflated zone. `build_graph_from_grid_map` calls it when
        `use_boundary_sampling` is set, and `examples/08_waypoint_graph_gpu_debug.py` calls it again
        to replay the stage.

        What: Thresholds the distance transform at the inflation radius to get the safe free pixels,
        erodes that mask with a 3 x 3 square and subtracts, which leaves the safe pixels that have a
        non-safe 8-neighbour. An empty ring returns empty arrays; otherwise the ring goes to
        `_sample_boundary_structured` or `_sample_boundary_random`, according to
        `structured_boundary_sampling`.

        Returns:
            rows: (K,) CuPy int32 array: pixel rows of the sampled boundary nodes.
            cols: (K,) CuPy int32 array: pixel columns of the same nodes.
        """
        inflation_px = (
            self._config.boundary_inflation_factor * self._safety_distance / self._resolution
        )
        safe_free = (self._dist_transform >= inflation_px).astype(cp.uint8)

        struct = cp.ones((3, 3), dtype=cp.uint8)
        eroded = cp_ndi.binary_erosion(safe_free, structure=struct).astype(cp.uint8)
        boundary_mask = safe_free - eroded  # 1 only on boundary pixels

        if int(boundary_mask.sum()) == 0:
            return cp.empty(0, dtype=cp.int32), cp.empty(0, dtype=cp.int32)

        if self._config.structured_boundary_sampling:
            return self._sample_boundary_structured(boundary_mask)
        return self._sample_boundary_random(boundary_mask)

    def _sample_boundary_random(
        self, boundary_mask: cp.ndarray
    ) -> tuple[cp.ndarray, cp.ndarray]:
        """Pure-GPU path: random subsample of boundary pixels, then greedy spacing filter.

        Random choice provides variety across calls; the greedy post-filter ensures
        no two kept nodes are closer than max(boundary_sample_distance, merge_node_distance)
        so the prune step won't discard any boundary nodes.

        Why: The default boundary strategy: it thins the ring to spaced nodes entirely on the GPU,
        without tracing contours.

        What: Draws `M // stride` (at least one) of the M ring pixels at random without replacement,
        where `stride = max(1, int(boundary_sample_distance / (2 * resolution)))`. It then runs
        them, in that random order, through `_greedy_subsample` with a minimum spacing of
        max(`boundary_sample_distance`, `merge_node_distance`) in pixels, so that the later prune
        does not discard them. The draw uses CuPy's global random generator, which the library does
        not seed: the same map gives different nodes on every call.

        Args:
            boundary_mask: (H, W) CuPy uint8 array: 1 on the ring pixels, 0 elsewhere.

        Returns:
            rows: (K,) CuPy int32 array: pixel rows of the kept boundary nodes.
            cols: (K,) CuPy int32 array: pixel columns of the same nodes.
        """
        boundary_coords = cp.argwhere(boundary_mask)  # (M, 2)
        stride = max(1, int(self._config.boundary_sample_distance / (self._resolution * 2)))
        indices = cp.random.choice(
            boundary_coords.shape[0],
            size=max(1, boundary_coords.shape[0] // stride),
            replace=False,
        )
        sampled = boundary_coords[indices]
        rows, cols = sampled[:, 0].astype(cp.int32), sampled[:, 1].astype(cp.int32)

        # Post-filter: drop nodes closer than max(bsd, merge) so nothing is wasted by pruning.
        min_spacing_px = max(
            self._config.boundary_sample_distance / self._resolution,
            self._config.merge_node_distance / self._resolution,
        )
        return self._greedy_subsample(rows, cols, min_spacing_px)

    def _sample_boundary_structured(
        self, boundary_mask: cp.ndarray
    ) -> tuple[cp.ndarray, cp.ndarray]:
        """CPU-assisted path: label contours, trace each in arc-length order, then sample.

        Each 8-connected component of the boundary (one per wall segment or obstacle
        outline) is traced independently.  This guarantees that samples are evenly
        spaced along the actual curve rather than randomly distributed.

        Why: The opt-in boundary strategy (`structured_boundary_sampling`): it spaces nodes evenly
        along each wall outline and gives the same nodes on every call.
        `tests/test_cpu_vs_gpu_waypoint_generator.py` turns it on to make its comparison repeatable.

        What: Labels the 8-connected components of the ring on the GPU and copies the label image to
        the CPU. For each component it orders the pixels with `_trace_boundary_walk` and keeps every
        `step_px`-th pixel of that order, starting with the first, where `step_px = max(1,
        int(boundary_sample_distance / resolution))`. The spacing is counted in pixels along the
        walk, not in Euclidean length, and the work is Python loops over components and pixels.

        Args:
            boundary_mask: (H, W) CuPy uint8 array: 1 on the ring pixels, 0 elsewhere.

        Returns:
            rows: (K,) CuPy int32 array: pixel rows of the sampled boundary nodes; length 0 when
                there are none.
            cols: (K,) CuPy int32 array: pixel columns of the same nodes.
        """
        labeled_cp, num_features = cp_ndi.label(
            boundary_mask, structure=cp.ones((3, 3), dtype=cp.int32)
        )
        labeled_np = cp.asnumpy(labeled_cp).astype(np.int32)

        step_px = max(1, int(self._config.boundary_sample_distance / self._resolution))

        sampled_rows: list[int] = []
        sampled_cols: list[int] = []

        for comp_id in range(1, num_features + 1):
            coords = np.argwhere(labeled_np == comp_id)  # (K, 2) row/col
            if coords.shape[0] == 0:
                continue
            ordered = self._trace_boundary_walk(coords)
            for i in range(0, ordered.shape[0], step_px):
                sampled_rows.append(int(ordered[i, 0]))
                sampled_cols.append(int(ordered[i, 1]))

        if not sampled_rows:
            return cp.empty(0, dtype=cp.int32), cp.empty(0, dtype=cp.int32)

        return (
            cp.array(sampled_rows, dtype=cp.int32),
            cp.array(sampled_cols, dtype=cp.int32),
        )

    @staticmethod
    def _trace_boundary_walk(coords: np.ndarray) -> np.ndarray:
        """Order boundary pixels by arc-length via a greedy nearest-neighbour walk.

        Builds a cKDTree over the component's pixels and repeatedly moves to the
        nearest unvisited neighbour.  For a thin (1-px wide) contour this is
        identical to walking the curve; for thick regions it still produces a
        compact, low-backtrack path.

        Args:
            coords: (K, 2) int array of (row, col) pixel positions.

        Returns:
            (K, 2) int array of the same pixels reordered by arc-length.

        Why: `_sample_boundary_structured` needs the pixels of one ring component in the order in
        which they follow each other along the curve, so that taking every n-th pixel gives an even
        spacing.

        What: Starts at the topmost (then leftmost) pixel and repeatedly moves to the nearest
        unvisited pixel among the 12 nearest neighbours found by a KD-tree; when all of those are
        visited it jumps to the nearest unvisited pixel of the whole component. Components of one or
        two pixels are returned unchanged. It is a Python loop with one KD-tree query per pixel.

        Args:
            coords: (K, 2) NumPy integer array: the (row, col) pixels of one 8-connected ring
                component, in any order.

        Returns:
            ordered: (K, 2) integer array: the same pixels, reordered along the walk.
        """
        from scipy.spatial import cKDTree

        if coords.shape[0] <= 2:
            return coords

        n = coords.shape[0]
        tree = cKDTree(coords)
        visited = np.zeros(n, dtype=bool)

        # Topmost-then-leftmost pixel — deterministic start regardless of argwhere order.
        start_idx = int(np.lexsort((coords[:, 1], coords[:, 0]))[0])
        order = [start_idx]
        visited[start_idx] = True
        curr = coords[start_idx]

        k = min(12, n)  # query k neighbours; handles thick boundaries with visited neighbours

        for _ in range(n - 1):
            _, idxs = tree.query(curr, k=k)
            moved = False
            for i in idxs:
                if not visited[i]:
                    order.append(int(i))
                    visited[i] = True
                    curr = coords[i]
                    moved = True
                    break
            if not moved:
                # All k-NN are visited — jump to global nearest unvisited pixel.
                # This handles disconnected islands within a component (rare but possible).
                dists = np.sum((coords - curr) ** 2, axis=1).astype(np.float64)
                dists[visited] = np.inf
                next_i = int(np.argmin(dists))
                order.append(next_i)
                visited[next_i] = True
                curr = coords[next_i]

        return coords[np.array(order, dtype=np.int32)]

    # ------------------------------------------------------------------
    # Step 5 — free-space sampling
    # ------------------------------------------------------------------

    def _sample_free_space_nodes(
        self,
        existing_rows: list[cp.ndarray],
        existing_cols: list[cp.ndarray],
    ) -> tuple[cp.ndarray, cp.ndarray]:
        """Iteratively place interior waypoints so every free pixel is covered.

        Mirrors the CPU version exactly:
          1. EDT on blocked mask where 0 = obstacle/covered, 1 = uncovered free.
          2. Local maxima with dist > threshold_px are the best candidate sites.
          3. Greedily accept candidates spaced ≥ half_t apart.
          4. Mark accepted node PIXELS (not disks) as covered — so EDT in the
             next iteration measures true distance-to-nearest-node.
          5. Repeat until max(EDT) ≤ threshold_px, meaning every free pixel is
             within threshold_px of a node.

        Why: The `native` stage that fills open areas, so that no safe free pixel is left farther
        than `free_space_sampling_threshold` from a node or from the inflated zone.
        `build_graph_from_grid_map` calls it after boundary sampling, and
        `examples/08_waypoint_graph_gpu_debug.py` calls it again to replay the stage.

        What: Starts from the safe free pixels with the existing nodes stamped out as single pixels,
        and repeats up to 12 times: Euclidean distance transform to the nearest stamped or inflated
        pixel, take the 3 x 3 local maxima that are farther than the threshold, thin them with
        `_greedy_subsample` at a spacing of max(threshold / 2, `merge_node_distance`), and stamp the
        accepted pixels out. It stops when the largest distance is within the threshold or after two
        rounds that yield nothing. At the 12-round cap the coverage is best effort.

        Args:
            existing_rows: List of CuPy integer arrays: pixel rows of the nodes already placed (the
                boundary nodes); may be an empty list.
            existing_cols: List of CuPy integer arrays: pixel columns of the same nodes.

        Returns:
            rows: (K,) CuPy int32 array: pixel rows of the new free-space nodes; length 0 when none
                were needed.
            cols: (K,) CuPy int32 array: pixel columns of the same nodes.
        """
        threshold_px = self._config.free_space_sampling_threshold / self._resolution
        half_t = threshold_px / 2.0
        # Ensure placed nodes are never closer than merge_node_distance so the
        # prune step doesn't immediately discard free-space nodes.
        merge_px  = self._config.merge_node_distance / self._resolution
        min_spacing = max(half_t, merge_px)

        # blocked_mask: 1=free and uncovered, 0=covered or obstacle
        blocked = (self._inflated_map == 0).astype(cp.uint8)

        # mark existing nodes as single pixels so EDT = distance-to-nearest-node
        if existing_rows:
            all_rows = cp.concatenate(existing_rows).astype(cp.int32)
            all_cols = cp.concatenate(existing_cols).astype(cp.int32)
            blocked[all_rows, all_cols] = 0

        max_iters = 12
        stall_limit = 2
        stall_iters = 0

        new_rows_list: list[cp.ndarray] = []
        new_cols_list: list[cp.ndarray] = []

        for _ in range(max_iters):
            dist = cp_ndi.distance_transform_edt(blocked).astype(cp.float32)
            max_dist = float(dist.max())

            if max_dist <= threshold_px:
                break

            # local maxima: pixel == max of 3×3 neighborhood AND dist > threshold
            neighborhood_max = cp_ndi.maximum_filter(dist, size=3)
            local_max_mask = (dist == neighborhood_max) & (dist > threshold_px)
            coords = cp.argwhere(local_max_mask)  # (K, 2)

            if coords.shape[0] == 0:
                stall_iters += 1
                if stall_iters >= stall_limit:
                    break
                continue

            accepted_rows, accepted_cols = self._greedy_subsample(
                coords[:, 0], coords[:, 1], min_spacing
            )

            if accepted_rows.shape[0] == 0:
                stall_iters += 1
                if stall_iters >= stall_limit:
                    break
                continue

            stall_iters = 0
            new_rows_list.append(accepted_rows)
            new_cols_list.append(accepted_cols)
            # mark only the node pixels — keeps EDT = true distance-to-nearest-node
            blocked[accepted_rows, accepted_cols] = 0

        if not new_rows_list:
            return cp.empty(0, dtype=cp.int32), cp.empty(0, dtype=cp.int32)

        return (
            cp.concatenate(new_rows_list).astype(cp.int32),
            cp.concatenate(new_cols_list).astype(cp.int32),
        )

    @staticmethod
    def _greedy_subsample(
        rows: cp.ndarray,
        cols: cp.ndarray,
        min_spacing: float,
    ) -> tuple[cp.ndarray, cp.ndarray]:
        """Accept candidates in order, rejecting any within min_spacing of an accepted node.

        Matches the CPU version's R-tree half_threshold radius check, and stays on the GPU.

        Accepting in index order while rejecting anything within min_spacing of an accepted node is
        a maximal independent set under index priority, which parallelises exactly: in each round,
        every still-active candidate whose lower-indexed conflicting neighbours have all been
        rejected can be accepted at once. The result is identical to the sequential scan, and the
        round count is the depth of the conflict chain (a handful), not K.

        The conflict test is a dense (K, K) comparison. K is the local-maxima set after the EDT --
        a few hundred -- so this is kilobytes; it would need a spatial hash above ~10k candidates.

        Why: Boundary and free-space sampling both produce more candidates than wanted and need them
        thinned to a minimum spacing without a Python loop over candidates.

        What: Returns exactly the subset that a scan in index order would accept, where a candidate
        is accepted unless it lies closer than `min_spacing` pixels (Euclidean, strictly less) to an
        already accepted one. It builds the dense K x K conflict matrix on the GPU and resolves it
        in rounds: each round accepts every active candidate that has no active conflicting
        candidate of lower index, then deactivates everything in conflict with the newly accepted
        ones. Memory grows with K squared.

        Args:
            rows: (K,) CuPy integer array: candidate pixel rows, in priority order (an earlier
                candidate wins over a later one).
            cols: (K,) CuPy integer array: candidate pixel columns, same order.
            min_spacing: Smallest allowed distance between two kept candidates, in pixels.

        Returns:
            rows: CuPy int32 array: pixel rows of the kept candidates, in input order.
            cols: CuPy int32 array: pixel columns of the kept candidates.
        """
        if rows.size == 0:
            return cp.empty(0, dtype=cp.int32), cp.empty(0, dtype=cp.int32)

        r = rows.astype(cp.int64)
        c = cols.astype(cp.int64)
        dr = r[:, None] - r[None, :]
        dc = c[:, None] - c[None, :]
        conflict = (dr * dr + dc * dc) < (min_spacing * min_spacing)
        cp.fill_diagonal(conflict, False)
        lower = cp.tril(conflict, -1)              # conflicts with a strictly lower index

        active = cp.ones(r.size, dtype=cp.bool_)
        accepted = cp.zeros(r.size, dtype=cp.bool_)
        while bool(active.any()):
            blocked = (lower & active[None, :]).any(axis=1)
            now = active & ~blocked                # nothing lower-indexed is still contending
            accepted |= now
            active &= ~now
            active &= ~(conflict & now[None, :]).any(axis=1)

        keep = cp.nonzero(accepted)[0]
        return rows[keep].astype(cp.int32), cols[keep].astype(cp.int32)

    # ------------------------------------------------------------------
    # Step 6 — remove inflated nodes
    # ------------------------------------------------------------------

    def _remove_inflated_nodes(
        self, rows: cp.ndarray, cols: cp.ndarray
    ) -> tuple[cp.ndarray, cp.ndarray]:
        """Drop any node whose pixel falls inside the inflated obstacle zone.

        Why: Guarantees the clearance whatever the sampling stages produced: no returned node lies
        closer to an occupied or unknown pixel or to the image border than the inflation radius.

        What: Keeps only the candidates whose pixel has `_inflated_map == 0`.

        Args:
            rows: (N,) CuPy integer array: candidate pixel rows.
            cols: (N,) CuPy integer array: candidate pixel columns.

        Returns:
            rows: CuPy array: rows of the candidates outside the inflated zone, order kept.
            cols: CuPy array: columns of the same candidates.
        """
        valid = self._inflated_map[rows, cols] == 0
        return rows[valid], cols[valid]

    # ------------------------------------------------------------------
    # Step 7 — prune close nodes
    # ------------------------------------------------------------------

    def _prune_close_nodes(
        self, rows: cp.ndarray, cols: cp.ndarray
    ) -> tuple[cp.ndarray, cp.ndarray]:
        """Merge nodes closer than merge_node_distance using torch.cdist.

        Why: Candidates of different stages can land almost on top of each other; this thins them so
        that no two returned nodes are closer than `merge_node_distance`.
        `build_graph_from_grid_map` runs it when `prune_graph` is set and more than one candidate is
        left.

        What: Computes all pairwise pixel distances with `torch.cdist` and drops every node that has
        an earlier node in the list closer than `merge_node_distance / resolution` pixels. Earlier
        nodes win, so boundary nodes take precedence over free-space nodes. A dropped node still
        suppresses later ones, so a chain of close nodes collapses onto its first member. The N x N
        distance and mask tensors make memory quadratic in the number of candidates.

        Args:
            rows: (N,) CuPy integer array: candidate pixel rows, boundary nodes first.
            cols: (N,) CuPy integer array: candidate pixel columns.

        Returns:
            rows: CuPy array: rows of the kept nodes, order kept.
            cols: CuPy array: columns of the kept nodes.
        """
        threshold_px = self._config.merge_node_distance / self._resolution

        coords = torch.stack([
            torch.as_tensor(rows, dtype=torch.float32),
            torch.as_tensor(cols, dtype=torch.float32),
        ], dim=1)  # (N, 2) on CUDA via DLPack

        # pairwise distances
        dist_mat = torch.cdist(coords, coords)  # (N, N)
        # upper-triangle mask to avoid double-counting
        triu = torch.triu(torch.ones(dist_mat.shape, dtype=torch.bool, device=coords.device), diagonal=1)
        close = (dist_mat < threshold_px) & triu  # (N, N)

        # greedily keep nodes: remove j whenever (i, j) is a close pair with i < j
        remove = close.any(dim=0)  # (N,) — remove if any earlier node is close to it
        keep = ~remove

        keep_cp = cp.asarray(keep)
        return rows[keep_cp], cols[keep_cp]

    # ------------------------------------------------------------------
    # Coordinate conversion
    # ------------------------------------------------------------------

    def _pixels_to_world_tensor(
        self, rows: cp.ndarray, cols: cp.ndarray, device: torch.device
    ) -> torch.Tensor:
        """Convert pixel (row, col) arrays to world-frame XYZ tensor on `device`.

        Why: Converts sampled pixels into the world positions the global graph stores. Besides the
        build, `scripts/deploy/graph_sources_node.py` calls it to place the dropped debug
        candidates, and `tests/test_waypoint_graph_generator_gpu.py` tests it directly.

        What: Takes the centre of each cell relative to the image centre, x = (col + 0.5 - W / 2) *
        resolution and y = (H / 2 - row - 0.5) * resolution, rotates it by the stored angle and adds
        the stored offsets. z is read from the stored elevation map at the node's own pixel, with
        NaN replaced by 0, and is 0 when there is no elevation map. It uses the transform, image
        size and elevation of the last build.

        Args:
            rows: (N,) CuPy array of pixel rows (integer or float); row 0 is the top of the image.
            cols: (N,) CuPy array of pixel columns; column 0 is the left of the image.
            device: Torch device for the returned tensor.

        Returns:
            pos: (N, 3) float32 tensor on `device`: world x, y, z in metres of each pixel's cell
                centre.
        """
        rows_t = torch.as_tensor(rows, dtype=torch.float32)
        cols_t = torch.as_tensor(cols, dtype=torch.float32)

        H, W = self._H, self._W

        # pixel centre → map-frame coordinates (origin at image centre)
        # row increases downward, so y_map = (H/2 - row - 0.5) * resolution.
        # The +0.5/-0.5 make these true CELL CENTERS; the old corner-anchored
        # form put every node half a cell off and misregistered world→pixel
        # lookups against the extended map by one row+col (batch pipeline has
        # the matching fix in waypoint_generator._to_world).
        x_map = (cols_t + 0.5 - W / 2.0) * self._resolution
        y_map = (H / 2.0 - rows_t - 0.5) * self._resolution

        # apply rotation then translation
        cos_r = self._cos_rot
        sin_r = self._sin_rot
        x_world = cos_r * x_map - sin_r * y_map + self._x_offset
        y_world = sin_r * x_map + cos_r * y_map + self._y_offset

        # Z: sampled per-node from the elevation map at the node's own pixel
        # (exact index — no world→pixel round-trip). NaN cells fall back to 0.
        if self._elevation is not None:
            ri = rows_t.long().clamp_(0, H - 1)
            ci = cols_t.long().clamp_(0, W - 1)
            z_world = torch.nan_to_num(self._elevation[ri, ci], nan=0.0)
        else:
            z_world = torch.zeros_like(x_world)

        pos = torch.stack([x_world, y_world, z_world], dim=1)  # (N, 3)
        return pos.to(device)

    def _min_filter_elevation(self, elevation: torch.Tensor) -> torch.Tensor:
        """NaN-aware min-filter of the elevation map.

        Snaps each cell to the lowest plausible surface in a (2r+1)² window,
        countering grazing-angle / far-range LiDAR bias that puffs up the
        per-cell height near boundaries. NaN (unobserved) cells are excluded
        from the min and stay NaN if their whole window is unobserved.
        Returns the input unchanged when ``elevation_min_filter_radius == 0``.

        Why: LiDAR returns at grazing angles raise the per-cell height near boundaries, which would
        lift the z of boundary nodes; with `elevation_min_filter_radius` set, each cell is lowered
        to the lowest surface nearby before z is sampled.

        What: For a radius r > 0 it replaces every cell by the smallest finite height in its (2r +
        1) x (2r + 1) window, computed with CuPy. Non-finite cells are left out of the minimum, so
        an unknown cell with a known cell in its window takes that height and stays NaN only when
        the whole window is unknown. For r = 0 the input is returned unchanged.

        Args:
            elevation: (H, W) float32 torch tensor on CUDA: heights in metres, NaN where unknown.

        Returns:
            filtered: (H, W) float32 torch tensor on the same device, a new tensor that owns its
                memory; the input itself when the radius is 0.
        """
        r = int(self._config.elevation_min_filter_radius)
        if r <= 0:
            return elevation
        el = cp.asarray(elevation)                              # torch CUDA → cupy
        finite = cp.isfinite(el)
        filled = cp.where(finite, el, cp.inf).astype(cp.float32)
        filled = cp_ndi.minimum_filter(filled, size=2 * r + 1, mode="nearest")
        out = cp.where(cp.isfinite(filled), filled, cp.nan).astype(cp.float32)
        # .clone() so the torch tensor owns its memory (the cupy view may be freed).
        return torch.as_tensor(out, device=elevation.device).clone()
