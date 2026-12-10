# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass
from typing import Tuple

import numpy as np

import cv2

import networkx as nx
import numba
from scipy.spatial import Delaunay, cKDTree
from rtree import index


@dataclass
class Point:
    """Lightweight 3D point used by the coordinate-transform helpers below.

    What: A world-frame point: x, y and an optional z in metres. `world_to_pixel` accepts it (or a
    plain (x, y) pair), and `build_graph_from_grid_map` creates one when it converts a node's world
    position back to a pixel.
    """
    # World x in metres.
    x: float
    # World y in metres.
    y: float
    # World z in metres; 0 unless given, and ignored by the coordinate transforms.
    z: float = 0.0


def pixel_to_world(
    row: float,
    col: float,
    resolution: float,
    x_offset: float,
    y_offset: float,
    cos_rot: float,
    sin_rot: float,
    image_shape: Tuple[int, int] = None,
) -> Tuple[float, float]:
    """Convert pixel (row, col) to world (x, y) under the given rigid transform.

    Image frame: origin top-left, row down, col right.
    World frame: origin bottom-left, x right, y up.

    Why: Nodes are found in pixel coordinates and must be reported in the world frame;
    `WaypointGraphGenerator._pixel_to_world` calls this with the build's transform.

    What: Measures the pixel from the image centre (x to the right along columns, y upwards against
    rows), scales by the resolution, rotates by the given angle and adds the offsets. No half-cell
    shift is applied, so (row, col) maps to the top-left corner of that cell, half a cell away from
    the cell centre that the GPU generator returns.

    Args:
        row: Pixel row, 0 at the top of the image and increasing downwards; may be fractional.
        col: Pixel column, 0 at the left and increasing to the right; may be fractional.
        resolution: Cell size in metres per pixel.
        x_offset: World x of the image centre, in metres.
        y_offset: World y of the image centre, in metres.
        cos_rot: Cosine of the rotation of the image about z relative to the world.
        sin_rot: Sine of the same rotation.
        image_shape: (H, W) of the image in pixels. Required despite the `None` default: unpacking
            `None` raises `TypeError`.

    Returns:
        x: World x in metres (float).
        y: World y in metres (float).
    """
    H, W = image_shape
    cx_m = W / 2.0
    cy_m = H / 2.0

    x_local = (col - cx_m) * resolution
    y_local = -(row - cy_m) * resolution

    x_rot = cos_rot * x_local - sin_rot * y_local
    y_rot = sin_rot * x_local + cos_rot * y_local

    return (x_rot + x_offset, y_rot + y_offset)


def world_to_pixel(
    point: Point,
    resolution: float,
    x_offset: float,
    y_offset: float,
    cos_rot: float,
    sin_rot: float,
    image_shape: Tuple[int, int] = None,
) -> Tuple[int, int]:
    """Inverse of pixel_to_world: world (x, y) → pixel (row, col).

    Why: Inverse of `pixel_to_world`; `WaypointGraphGenerator._world_to_pixel` uses it to give a
    node that has only a world position its pixel.

    What: Subtracts the offsets, undoes the rotation, divides by the resolution, shifts by half the
    image size and rounds to the nearest integer. The result is not clamped, so a point outside the
    map gives an index outside the image.

    Args:
        point: World position in metres: an object with `.x` and `.y` (such as `Point`) or an (x, y)
            pair; z is ignored.
        resolution: Cell size in metres per pixel.
        x_offset: World x of the image centre, in metres.
        y_offset: World y of the image centre, in metres.
        cos_rot: Cosine of the rotation of the image about z relative to the world.
        sin_rot: Sine of the same rotation.
        image_shape: (H, W) of the image in pixels. Required despite the `None` default.

    Returns:
        row: Pixel row (int), 0 at the top; not clamped to the image.
        col: Pixel column (int), 0 at the left; not clamped to the image.
    """
    if hasattr(point, "x") and hasattr(point, "y"):
        x_world, y_world = point.x, point.y
    else:
        x_world, y_world = point

    H, W = image_shape
    cx_m = W / 2.0
    cy_m = H / 2.0

    x_local = x_world - x_offset
    y_local = y_world - y_offset

    x_unrot = cos_rot * x_local + sin_rot * y_local
    y_unrot = -sin_rot * x_local + cos_rot * y_local

    col = (x_unrot / resolution) + cx_m
    row = -(y_unrot / resolution) + cy_m

    return int(round(row)), int(round(col))


@dataclass
class WaypointGraphGeneratorConfig:
    """Configuration for waypoint graph generation algorithm.

    All distance parameters are specified in meters and are converted
    to pixel units internally based on the resolution.

    What: Settings of the CPU sampler: sampling distances in metres (converted to pixels with the
    map resolution at build time) and switches for its stages. Five fields are stored or validated
    but read by nothing in this file: `min_subgraph_length`, `skeleton_sample_distance`,
    `use_skeleton_graph` and `use_delaunay_shortcuts`, which are kept from the NVIDIA version, and
    `debug`.
    """
    # Graph generation parameters (in meters)
    # Unitless multiplier on the build's `safety_distance`. No node is kept closer than factor x
    # safety distance to an occupied or unknown cell or to the image border, and boundary nodes are
    # sampled on the contour at exactly that distance. Must be greater than 1.
    boundary_inflation_factor: float = 1.5      # Factor to inflate boundaries by safety distance (unitless)
    # Spacing in metres of the extra nodes interpolated along each straight contour segment; the
    # contour's vertices are always nodes. Truncated to whole pixels.
    boundary_sample_distance: float = 2.5       # Distance between samples along contour
    # Free-space sampling adds nodes until no safe free pixel is farther than this many metres from
    # a node or from the inflated obstacles; also the grid pitch used for a fully free map.
    # Truncated to whole pixels.
    free_space_sampling_threshold: float = 1.5  # Maximum distance from obstacles

    # Graph pruning parameters (in meters)
    # Prune radius in metres: of two nodes within this distance of each other in world xy, one is
    # deleted.
    merge_node_distance: float = 0.25   # Maximum distance to merge nodes
    # Not read by this generator, which builds no edges; only checked to be positive. In the NVIDIA
    # version it is the smallest total edge length a connected component needs to survive pruning.
    min_subgraph_length: float = 0.25   # Minimum total edge length to keep

    # Function flags
    # Turns the boundary (contour) sampling stage on or off.
    use_boundary_sampling: bool = True
    # Turns the free-space sampling stage on or off.
    use_free_space_sampling: bool = True
    # Not read by this generator, which creates no edges; kept from the NVIDIA version.
    use_delaunay_shortcuts: bool = True
    # Turns the close-node prune (`merge_node_distance`) on or off.
    prune_graph: bool = True

    # Not read anywhere in this file.
    debug: bool = False
    # Not read by this generator, which has no skeleton stage; only checked to be positive.
    skeleton_sample_distance: float = 1.5
    # Not read by this generator, which has no skeleton stage; kept from the NVIDIA version.
    use_skeleton_graph: bool = True

    def __post_init__(self):
        """Validate configuration parameters after initialization.

        Why: Reports an invalid setting when the config is created instead of during a build.

        What: Raises `ValueError` if any of `boundary_sample_distance`,
        `free_space_sampling_threshold`, `merge_node_distance`, `min_subgraph_length` or
        `skeleton_sample_distance` is not positive, or if `boundary_inflation_factor` is not greater
        than 1.0.
        """
        # List of float parameters that must be positive
        distance_params = [
            "boundary_sample_distance",
            "free_space_sampling_threshold",
            "merge_node_distance",
            "min_subgraph_length",
            "skeleton_sample_distance",
        ]

        # Check each parameter
        for name in distance_params:
            value = getattr(self, name)
            if value <= 0:
                raise ValueError(f"Parameter '{name}' must be greater than 0, got {value}")

        if self.boundary_inflation_factor <= 1.0:
            raise ValueError("Parameter 'boundary_inflation_factor' must be greater than 1.0")

class WaypointGraphGenerator:
    """Generates a waypoint graph from an occupancy grid map.

    What: Samples the candidate nodes of one local map on the CPU: nodes on the contour of the
    inflated obstacles, nodes at distance-transform maxima in open space, then removal of nodes
    inside the inflation and of near-duplicates. The result is a NetworkX graph with nodes only
    (attributes `pixel` = (row, col), `world` = (x, y, 0.0) in metres, `node_type` = `free_space`)
    and no edges. The last build's map, distance transform, transform parameters and graph stay on
    the instance.
    """
    def __init__(
        self,
        config: WaypointGraphGeneratorConfig | None = None,
        logger_level: int = logging.INFO
    ):
        """Why: Creates an idle generator; everything that depends on a map is filled in by
        `build_graph_from_grid_map`.

        What: Stores the config (a default one when None), resets the map and transform fields and
        sets the level of the module's logger. `_rotation`, `_node_map` and `_known_points` are
        initialised here but never read afterwards (a build only resets `_node_map` to None).

        Args:
            config: Sampler settings; None creates `WaypointGraphGeneratorConfig()` with its
                defaults.
            logger_level: Logging level set on this module's logger (`logging.getLogger(__name__)`),
                which all instances share.
        """
        self._graph: nx.Graph | None = None             # Store the current graph
        self._original_map: np.ndarray | None = None    # Store original map for visualization
        self._inflated_map: np.ndarray | None = None    # Store inflated occupancy map for obstacle avoidance

        self._config = config if config is not None else WaypointGraphGeneratorConfig()

        self._resolution: float | None = None       # Store resolution for coordinate conversion
        self._safety_distance: float | None = None  # Store robot radius for visualization
        self._occupancy_threshold: int = 127        # Store occupancy threshold

        # Store transform parameters (in meters)
        self._x_offset: float = 0.0
        self._y_offset: float = 0.0
        self._rotation: float = 0.0  # Rotation in radians
        self._cos_rot: float = 1.0
        self._sin_rot: float = 0.0

        self._logger = logging.getLogger(__name__)
        self._logger.setLevel(logger_level)

        self._node_map: np.ndarray | None = None
        self._known_points: list[tuple[float, float]] = []

    @property
    def graph(self) -> nx.Graph:
        """Why: Read access to the last built graph without building again.

        What: Returns the graph stored by the last `build_graph_from_grid_map` call, or None before
        the first build.

        Returns:
            graph: The `networkx.Graph` of the last build (nodes only), or None.
        """
        return self._graph

    # ==========================================================
    # API
    # ==========================================================

    def build_graph_from_grid_map(
        self,
        image: np.ndarray,
        resolution: float,
        safety_distance: float,
        occupancy_threshold: int = 127,
        x_offset: float = 0.0,
        y_offset: float = 0.0,
        rotation: float = 0.0,
        known_points: list = None,
    ) -> nx.Graph:
        """Build a waypoint graph from an occupancy grid map.

        Args:
            image: Occupancy grid (0-255, where values <= threshold are considered occupied)
            resolution: Meters per pixel in the map
            safety_distance: Radius of the robot in meters
            occupancy_threshold: Threshold to determine occupied cells (0-255)
            x_offset: Translation in the x direction (meters)
            y_offset: Translation in the y direction (meters)
            rotation: Rotation about the z axis (radians)

        Returns:
            NetworkX.Graph object containing the waypoint graph

        Why: The generator's entry point: it turns one occupancy image into candidate waypoint
        nodes. In the repository only `tests/test_cpu_vs_gpu_waypoint_generator.py` calls it
        (`run_cpu`), to compare its nodes with the GPU generator's.

        What: Thresholds the image into free and not-free pixels; a fully free image returns a
        regular grid of nodes at once. Otherwise it computes the distance transform and the
        inflated-obstacle mask, samples nodes on the inflation contour and then in open free space,
        and deletes the nodes that lie inside the inflation. It then labels every node `free_space`
        and, when `prune_graph` is set, deletes one of every two nodes within `merge_node_distance`.
        The map, the transform and the resulting graph are stored on the instance.

        Args:
            image: (H, W) NumPy array with values 0-255: pixels above `occupancy_threshold` are
                free, all others (occupied and unknown alike) are obstacles. Row 0 is the top of the
                map (largest y). The int8 -1 / 0 / 100 grid is not understood here and must be
                converted first.
            resolution: Cell size in metres per pixel.
            safety_distance: Robot radius in metres; multiplied by `boundary_inflation_factor` it is
                the clearance every node keeps from obstacles and from the image border.
            occupancy_threshold: Pixel values strictly above this are free.
            x_offset: World x of the image centre, in metres.
            y_offset: World y of the image centre, in metres.
            rotation: Rotation of the image about z relative to the world, in radians.
            known_points: Not used by the function.

        Returns:
            graph: `networkx.Graph` with one node per waypoint, keyed by its (row, col) pixel, with
                attributes `pixel` (row, col), `world` (x, y, 0.0) in metres and `node_type` =
                `free_space`; it has no edges. Also kept as `self.graph`.
        """
        # --------------------------------------------------------
        # Initialize map and transform parameters
        # --------------------------------------------------------

        self._image_shape = image.shape[:2]

        self._logger.info("Building graph from grid map...")
        self._resolution = resolution
        self._safety_distance = safety_distance
        self._original_map = copy.deepcopy(image)
        self._occupancy_threshold = occupancy_threshold
        self._x_offset = x_offset
        self._y_offset = y_offset

        self._cos_rot = np.cos(rotation)
        self._sin_rot = np.sin(rotation)
        self._node_map = None

        # --------------------------------------------------------
        # Check for trivial case: completely free map
        # --------------------------------------------------------

        free_map = (self._original_map > self._occupancy_threshold).astype(np.uint8)

        if np.all(free_map):
            self._graph = self._create_grid_graph(
                image.shape,
                grid_sample_distance=self._to_pixels_int(self._config.free_space_sampling_threshold)
            )
            return self._graph

        # --------------------------------------------------------
        # Inflate obstacles using distance transform
        # --------------------------------------------------------

        self._distance_transform(free_map)

        # --------------------------------------------------------
        # Build initial graph from boundary (contour) sampling
        # --------------------------------------------------------

        graph = nx.Graph()

        if self._config.use_boundary_sampling:
            self._sample_obstacle_boundaries(
                graph,
                sample_distance=self._to_pixels_int(self._config.boundary_sample_distance)
            )

        # --------------------------------------------------------
        # Sample free space for additional waypoints
        # --------------------------------------------------------

        if self._config.use_free_space_sampling:
            self._sample_free_space(
                graph,
                distance_threshold=self._to_pixels_int(self._config.free_space_sampling_threshold)
            )

        # --------------------------------------------------------
        # Remove free-space samples on inflated obstacles/edges
        # --------------------------------------------------------

        self._remove_invalid_free_nodes(graph)

        # ------------------------------------------------------------
        # Enforce world/pixel consistency for all nodes
        # ------------------------------------------------------------

        remove_nodes = []

        for node, data in graph.nodes(data=True):
            data['node_type'] = 'free_space'
            if "pixel" not in data and "world" not in data:
                remove_nodes.append(node)
                continue
            if "pixel" not in data and "world" in data:
                world_tuple = self._point_to_tuple(data["world"])
                x_w, y_w = world_tuple[0], world_tuple[1]
                y_p, x_p = self._world_to_pixel(Point(x=x_w, y=y_w, z=0.0))
                data["pixel"] = (y_p, x_p)
                data["world"] = (float(x_w), float(y_w), float(world_tuple[2]))
            elif "world" not in data and "pixel" in data:
                y_p, x_p = data["pixel"]
                x_w, y_w = self._pixel_to_world(y_p, x_p)
                data["world"] = (float(x_w), float(y_w), 0.0)

        if remove_nodes:
            graph.remove_nodes_from(remove_nodes)

        if len(graph.nodes) == 0:
            self._logger.warning("[WARN] Graph has no nodes after world/pixel consistency check.")
        else:
            self._logger.info(f"[INFO] Graph consistency OK: {len(graph.nodes)} nodes.")

        # --------------------------------------------------------
        # Prune nodes and save graph topology
        # --------------------------------------------------------

        if self._config.prune_graph:
            self._prune_graph(graph, threshold=self._config.merge_node_distance)

        self._graph = graph
        self._logger.info(f"Final graph has {len(graph.nodes)} nodes and {len(graph.edges)} unique edges")

        return self._graph

    # ==========================================================
    # Coordinate transforms & unit conversions
    # ==========================================================

    def _pixel_to_world(self, row: float, col: float) -> Point:
        """Convert pixel coordinates to world coordinates with the current transform.

        Why: Shorthand that applies the current build's transform; every sampling stage uses it to
        fill a node's `world` attribute.

        What: Calls the module-level `pixel_to_world` with the stored resolution, offsets, rotation
        and image shape.

        Args:
            row: Pixel row, 0 at the top of the image.
            col: Pixel column, 0 at the left of the image.

        Returns:
            x: World x in metres.
            y: World y in metres.
        """
        return pixel_to_world(row, col, self._resolution, self._x_offset, self._y_offset, self._cos_rot, self._sin_rot, self._image_shape)

    def _world_to_pixel(self, point: Point) -> tuple[int, int]:
        """Convert world coordinates to pixel coordinates with the inverse transform.

        Why: Shorthand for the inverse transform; `build_graph_from_grid_map` would use it for a
        node that has a world position but no pixel.

        What: Calls the module-level `world_to_pixel` with the stored resolution, offsets, rotation
        and image shape.

        Args:
            point: World position in metres: a `Point` or an (x, y) pair.

        Returns:
            row: Pixel row (int), not clamped to the image.
            col: Pixel column (int), not clamped to the image.
        """
        return world_to_pixel(point, self._resolution, self._x_offset, self._y_offset, self._cos_rot, self._sin_rot, self._image_shape)

    def _point_to_tuple(self, value) -> tuple[float, float, float]:
        """Normalize Point-like inputs to an (x, y, z) tuple.

        Why: A node's `world` attribute may be a `Point`-like object or a sequence; `_prune_graph`
        and the consistency loop of `build_graph_from_grid_map` need plain numbers.

        What: Reads `.x`, `.y` and an optional `.z` from an object, or the first two or three
        entries of a tuple, list or array, as floats, with z defaulting to 0. Any other value
        silently becomes (0.0, 0.0, 0.0).

        Args:
            value: A `Point`-like object with `.x` and `.y`, or a tuple, list or NumPy array of at
                least two numbers, in metres.

        Returns:
            xyz: (x, y, z) tuple of floats in metres.
        """
        if hasattr(value, "x") and hasattr(value, "y"):
            x = float(value.x)
            y = float(value.y)
            z = float(getattr(value, "z", 0.0))
            return (x, y, z)
        if isinstance(value, (tuple, list, np.ndarray)) and len(value) >= 2:
            x = float(value[0])
            y = float(value[1])
            z = float(value[2]) if len(value) >= 3 else 0.0
            return (x, y, z)
        return (0.0, 0.0, 0.0)

    def _to_pixels(self, meters: float) -> float:
        """Convert a distance from meters to pixels.

        Why: The config's distances are in metres while the image operations work in pixels.

        What: Divides by the current resolution; raises `ValueError` when no build has set the
        resolution yet.

        Args:
            meters: A distance in metres.

        Returns:
            pixels: The same distance in pixels (float).
        """
        if self._resolution is None:
            raise ValueError("Resolution not set. Call build_graph_from_grid_map first.")
        return meters / self._resolution

    def _to_pixels_int(self, meters: float) -> int:
        """Convert a distance from meters to pixels and round to integer.

        Why: The sampling stages take their spacing and threshold as whole pixels.

        What: Truncates the result of `_to_pixels` towards zero, so a distance shorter than one cell
        becomes 0. The NVIDIA version rounds up and never returns less than 1.

        Args:
            meters: A distance in metres.

        Returns:
            pixels: The distance in whole pixels (int), rounded down; can be 0.
        """
        return int(self._to_pixels(meters))

    # ==========================================================
    # Map preprocessing
    # ==========================================================

    def _distance_transform(self, free_map: np.ndarray):
        """Why: All later stages need the distance from each free pixel to the nearest obstacle: the
        inflation mask keeps nodes away from walls, and the contour of the same distance field is
        where boundary nodes go.

        What: Pads the free mask with a one-pixel ring of zeros so that the image border counts as
        an obstacle, runs OpenCV's exact Euclidean distance transform and removes the padding. It
        stores the distances (in pixels) in `self._dist_transform` and sets `self._inflated_map` to
        1 where the distance is below `boundary_inflation_factor * safety_distance / resolution`
        pixels.

        Args:
            free_map: (H, W) uint8 NumPy array: 1 = free pixel, 0 = occupied or unknown.

        Outputs:
            self._dist_transform (in place): (H, W) float32: distance in pixels from each pixel to
                the nearest non-free pixel or to the image border; 0 on non-free pixels.
            self._inflated_map (in place): (H, W) uint8: 1 = obstacle or closer to one than the
                inflation radius (no node allowed), 0 = safe free pixel.
        """
        free_map = np.pad(free_map, ((1, 1), (1, 1)), mode="constant", constant_values=0)
        dist = cv2.distanceTransform(free_map, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        dist = dist[1:-1, 1:-1]
        self._dist_transform = dist

        inflation_px = self._config.boundary_inflation_factor * (self._safety_distance / self._resolution)
        self._inflated_map = (dist < inflation_px).astype(np.uint8)


    def _free_mask_from_map(self, occupancy: np.ndarray) -> np.ndarray:
        """Return binary mask of free space (1 = free).

        Why: `_sample_free_space` needs a mask with 1 = free from whichever map it starts from: the
        binary inflation mask or the raw occupancy image.

        What: If the array's largest value is at most 1 it is taken as a blocked mask and the free
        pixels are those equal to 0; otherwise pixels above the occupancy threshold are free. Raises
        `RuntimeError` when given None.

        Args:
            occupancy: (H, W) NumPy array: either a 0/1 mask with 1 = blocked (such as
                `_inflated_map`) or a 0-255 occupancy image.

        Returns:
            mask: (H, W) uint8: 1 = free, 0 = not free.
        """
        if occupancy is None:
            raise RuntimeError("Occupancy map is not initialized.")
        if occupancy.max() <= 1:
            return (occupancy == 0).astype(np.uint8)
        return (occupancy > self._occupancy_threshold).astype(np.uint8)

    def _is_free_pixel(self, row: int, col: int) -> bool:
        """Check whether a pixel lies within map bounds and is free of inflated obstacles.

        Why: Tests whether one pixel is inside the map and outside the inflated obstacles. Not
        called anywhere in the repository.

        What: Returns True when no inflation mask exists yet, False for a pixel outside the image,
        and otherwise whether `_inflated_map` is 0 at that pixel.

        Args:
            row: Pixel row to test.
            col: Pixel column to test.

        Returns:
            free: True if a node may be placed on that pixel (bool).
        """
        if self._inflated_map is None:
            return True
        h, w = self._inflated_map.shape
        if not (0 <= row < h and 0 <= col < w):
            return False
        return self._inflated_map[row, col] == 0

    # ==========================================================
    # Graph construction primitives
    # ==========================================================

    def _create_grid_graph(self, shape: tuple[int, int], grid_sample_distance: int) -> nx.Graph:
        """Create a grid graph for completely free maps with a margin from the borders.

        Why: Shortcut of `build_graph_from_grid_map` for an image without a single obstacle: a
        regular grid of nodes replaces the contour and distance-transform stages.

        What: Places a node every `step` pixels along rows and columns, starting `margin =
        int(safety_distance / resolution)` pixels inside the border; `step` is the requested pitch,
        capped at half the smaller inner dimension and at least 1. Each node is keyed by (row, col)
        and gets `pixel` and `world` attributes; no edges and no `node_type` are set. Raises
        `ValueError` when the height or the width is at most twice the margin.

        Args:
            shape: (height, width) of the image in pixels; must have exactly two entries.
            grid_sample_distance: Requested grid pitch in pixels.

        Returns:
            graph: `networkx.Graph` with the grid nodes (attributes `pixel` (row, col) and `world`
                (x, y, 0.0) in metres) and no edges.
        """
        self._logger.info("Creating grid for completely free map with margin...")
        height, width = shape
        margin = int(self._safety_distance / self._resolution)

        if height <= 2 * margin or width <= 2 * margin:
            raise ValueError(
                f"Map is too small to create a grid graph (height: {height}, width: {width}, safety_distance:"
                f" {self._safety_distance}, resolution: {self._resolution})"
            )

        step = max(1, min(grid_sample_distance, min(height - 2 * margin, width - 2 * margin) // 2))
        graph = nx.Graph()

        # Create grid nodes starting from corners with a margin
        for y in range(margin, height - margin, step):
            for x in range(margin, width - margin, step):
                graph.add_node((y, x))

        self._logger.info(f"Created grid graph with {len(graph.nodes)} nodes")

        # Assign world/pixel attributes
        for node, data in graph.nodes(data=True):
            if isinstance(node, tuple):
                row, col = node
            else:
                pix = data.get("pixel")
                if pix is None:
                    continue
                row, col = pix

            x_w, y_w = self._pixel_to_world(row, col)

            data["pixel"] = (int(row), int(col))
            data["world"] = (float(x_w), float(y_w), 0.0)

        return graph

    def _find_obstacle_contours(self, boundary_inflation: float) -> list[np.ndarray]:
        """Find contours of inflated obstacles using the distance map.

        Why: Boundary nodes follow the walls at a safe distance; this finds the curves they are
        placed on.

        What: Thresholds the distance transform at `boundary_inflation` pixels to get the safe
        region and returns that region's outlines from `cv2.findContours`: every contour, outer ones
        and holes, reduced by the TC89-KCOS approximation to a list of dominant vertices instead of
        every pixel.

        Args:
            boundary_inflation: Clearance in pixels: pixels at least this far from every obstacle,
                unknown cell and image border form the safe region.

        Returns:
            contours: List of OpenCV contours, each a (K, 1, 2) int32 array of (col, row) vertices
                on the edge pixels of the safe region.
        """
        filtered_obstacles = (self._dist_transform >= boundary_inflation).astype(np.uint8)              # regions of space which are safe from obstacles
        contours, _ = cv2.findContours(filtered_obstacles, cv2.RETR_LIST, cv2.CHAIN_APPROX_TC89_KCOS)
        return contours

    def _sample_obstacle_boundaries(self, graph: nx.Graph, sample_distance: float = 50) -> None:
        """Sample nodes along obstacle boundaries.

        Why: Places nodes that hug the walls at the inflation distance, where a robot skirts
        obstacles; called by `build_graph_from_grid_map` when `use_boundary_sampling` is set.

        What: Takes the contours of the safe region at `boundary_inflation_factor * safety_distance
        / resolution` pixels and adds every contour vertex as a node. On each straight segment
        between consecutive vertices (the last joins the first) it adds interpolated nodes spaced at
        least `sample_distance` pixels apart. Nodes get `pixel` and `world` attributes; no edges are
        added, unlike the NVIDIA version, which links consecutive contour nodes.

        Args:
            graph: `networkx.Graph` to add the nodes to, changed in place.
            sample_distance: Minimum spacing in pixels of the interpolated nodes along a contour
                segment; the caller passes `boundary_sample_distance` truncated to whole pixels.

        Outputs:
            graph (in place): The boundary nodes are added to `graph`; nothing is returned.
        """
        contours = self._find_obstacle_contours(
            self._config.boundary_inflation_factor * self._safety_distance / self._resolution
        )

        initial_num_nodes = len(graph.nodes())

        for contour in contours:
            for i in range(len(contour)):
                p1 = contour[i][0]
                p2 = contour[(i + 1) % len(contour)][0]

                row_1, col_1 = int(p1[1]), int(p1[0])
                graph.add_node(
                    (row_1, col_1),
                    pixel=(row_1, col_1),
                    world=(*self._pixel_to_world(row_1, col_1), 0.0),
                )

                segment_length = np.linalg.norm(p2 - p1)
                num_intermediate = int(segment_length / sample_distance)
                intermediate_points = np.linspace(p1, p2, num=num_intermediate, endpoint=False).astype(int).tolist()[1:]
                for point in intermediate_points:
                    col, row = point
                    graph.add_node(
                        (row, col),
                        pixel=(row, col),
                        world=(*self._pixel_to_world(row, col), 0.0),
                    )

        num_nodes_added = len(graph.nodes()) - initial_num_nodes
        self._logger.info(f"Added {num_nodes_added} nodes along obstacle boundaries")

    def _sample_free_space(self, graph, distance_threshold: float) -> None:
        """Iteratively sample free space in a map by identifying and adding nodes at local maxima
        of large distance areas until no such areas remain.

        Why: Fills open areas, where no contour runs, so that no safe free pixel is left farther
        than the threshold from a node; called by `build_graph_from_grid_map` when
        `use_free_space_sampling` is set.

        What: Starts from the safe free pixels with the existing nodes stamped out, and repeats:
        distance transform to the nearest stamped pixel or inflated obstacle, take the local maxima
        (3 x 3) whose distance exceeds the threshold, and add each as a node unless an R-tree finds
        an existing node inside the square of half-width `distance_threshold / 2` around it. New
        nodes are stamped out for the next round. It stops when no distance exceeds the threshold,
        at 12 iterations, when the largest distance stops changing, or after two rounds that add
        nothing.

        Args:
            graph: `networkx.Graph` holding the nodes found so far; the new nodes are added to it in
                place.
            distance_threshold: Coverage distance in pixels: sampling continues while some safe free
                pixel is farther than this from every node and from the inflated obstacles.

        Outputs:
            graph (in place): The free-space nodes are added to `graph` with `pixel` and `world`
                attributes; nothing is returned.
        """
        base_map = self._inflated_map if self._inflated_map is not None else self._original_map
        free_mask = self._free_mask_from_map(base_map)

        H, W = free_mask.shape
        blocked_mask = free_mask.copy()
        kernel = np.ones((3, 3), np.uint8)

        max_iters = 12      # Hard stop to avoid runaway loops
        stall_limit = 2     # Stop if we fail to add nodes for these many iterations

        idx = index.Index()
        idx_counter = 0

        # marks existing nodes as occupied in blocked_mask
        for node, data in graph.nodes(data=True):
            pixel = data.get("pixel")
            if pixel is None and isinstance(node, tuple) and len(node) == 2:
                pixel = node
            if pixel is None:
                continue
            row, col = int(pixel[0]), int(pixel[1])
            if not (0 <= row < H and 0 <= col < W):
                continue
            blocked_mask[row, col] = 0
            idx.insert(idx_counter, (col, row, col, row))
            idx_counter += 1

        iterations = 0
        stall_iters = 0
        prev_max_distance: float | None = None

        while True:
            iterations += 1

            # Distance transform + maxima detection
            distance_map = cv2.distanceTransform(blocked_mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            max_distance = float(distance_map.max())
            large_distance_areas = distance_map > distance_threshold
            if not np.any(large_distance_areas):
                break
            dilated = cv2.dilate(distance_map, kernel)
            local_maxima_mask = (distance_map == dilated) & large_distance_areas
            local_maxima_coords = np.column_stack(np.where(local_maxima_mask))

            # Early convergence checks
            if max_distance <= distance_threshold:
                break
            if iterations >= max_iters:
                self._logger.warning(f"[WARN] Reached max iters ({max_iters}) in free-space sampler; stopping early.")
                break
            if prev_max_distance is not None and abs(max_distance - prev_max_distance) < 1e-3:
                self._logger.info("[INFO] Free-space sampler stalled (max distance plateau); stopping early.")
                break

            added = False
            half_threshold = distance_threshold / 2.0

            # Apply spacing constraints to maxima
            for row, col in local_maxima_coords:
                if blocked_mask[row, col] == 0:
                    continue

                # Reject if too close to an existing sample
                bounding_box = (
                    max(0, col - half_threshold),
                    max(0, row - half_threshold),
                    min(W - 1, col + half_threshold),
                    min(H - 1, row + half_threshold),
                )
                if list(idx.intersection(bounding_box)):
                    continue

                graph.add_node(
                    (row, col),
                    pixel=(row, col),
                    world=(*self._pixel_to_world(row, col), 0.0),
                )
                blocked_mask[row, col] = 0  # mark as occupied for next iteration
                idx.insert(idx_counter, (col, row, col, row))
                idx_counter += 1
                added = True

            # Convergence/stall guard
            if not added:
                stall_iters += 1
            else:
                stall_iters = 0
            if stall_iters >= stall_limit:
                break

            prev_max_distance = max_distance

    # ==========================================================
    # Graph topology refinement
    # ==========================================================

    def _remove_invalid_free_nodes(self, graph: nx.Graph) -> None:
        """Safety feature to remove free-space nodes that are invalid under the inflated obstacle map.

        Why: Safety pass of `build_graph_from_grid_map`: a node placed by the earlier stages, for
        example a point interpolated between two contour vertices, may lie inside the inflated
        obstacles, and this removes it.

        What: Deletes every node whose `pixel` is outside the image or on a pixel where
        `_inflated_map` is not 0. Despite its name it checks all nodes, boundary samples included;
        nodes without a `pixel` attribute are left alone, and it does nothing when no inflation mask
        exists.

        Args:
            graph: `networkx.Graph` of sampled nodes, changed in place.

        Outputs:
            graph (in place): The invalid nodes are removed from `graph`; nothing is returned.
        """
        if self._inflated_map is None:
            return

        height, width = self._inflated_map.shape
        to_remove: list = []
        for node, data in graph.nodes(data=True):
            pix = data.get("pixel")
            if pix is None:
                continue
            row, col = int(pix[0]), int(pix[1])
            if not (0 <= row < height and 0 <= col < width):
                to_remove.append(node)
                continue
            if self._inflated_map[row, col] != 0:
                to_remove.append(node)
        if to_remove:
            graph.remove_nodes_from(to_remove)

    def _prune_graph(self, graph: nx.Graph, threshold: float) -> None:
        """Merge nodes that are within a certain distance threshold (meters).

        Why: Boundary and free-space sampling can put nodes almost on top of each other;
        `build_graph_from_grid_map` thins them when `prune_graph` is set.

        What: Builds a KD-tree over the nodes' world xy, lists the pairs within `threshold` metres
        and deletes the second node of each pair whose two nodes both still exist. It repeats until
        no close pair is left or a pass deletes nothing. Nothing is averaged or rewired: the
        surviving node keeps its position.

        Args:
            graph: `networkx.Graph` whose nodes carry a `world` attribute, changed in place.
            threshold: Merge radius in metres, measured in world xy (the caller passes
                `merge_node_distance`).

        Outputs:
            graph (in place): Near-duplicate nodes are removed from `graph`; nothing is returned.
        """
        while True:
            # Collect positions of nodes
            node_positions = []
            node_ids = []

            for n, data in graph.nodes(data=True):
                world = data.get("world")
                if world is None:
                    continue
                world_tuple = self._point_to_tuple(world)
                node_positions.append((world_tuple[0], world_tuple[1]))
                node_ids.append(n)

            if len(node_positions) < 2:
                break

            node_coords = np.asarray(node_positions, dtype=float)

            try:
                tree = cKDTree(node_coords)
            except Exception:
                break

            pairs = tree.query_pairs(r=threshold)

            if not pairs:
                break

            merged = False

            # Merging pass
            for i, j in pairs:
                n1 = node_ids[i]
                n2 = node_ids[j]

                if not graph.has_node(n1) or not graph.has_node(n2):
                    continue

                graph.remove_node(n2)
                merged = True

            if not merged:
                break
