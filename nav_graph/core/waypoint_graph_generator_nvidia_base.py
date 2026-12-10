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

import copy
import logging
import os
from dataclasses import dataclass, field
from math import ceil
from typing import Optional

import cupy as cp
import cv2
import networkx as nx
import numpy as np
from scipy.spatial import Delaunay, cKDTree

import logging as _logging
from dataclasses import dataclass as _dataclass


class Logger:
    """Minimal stand-in for swagger.logger.Logger.

    What: Stand-in for `swagger.logger.Logger`: a thin wrapper around a standard `logging` logger
    with `info`, `warning` and `error`. It exists so that this copy of NVIDIA's code runs without
    the `swagger` package.
    """

    def __init__(self, name: str, level: int = _logging.INFO):
        """Why: The NVIDIA code logs through `swagger.logger.Logger`; this class offers the same three
        methods so that the file imports without the `swagger` package.

        What: Gets the standard `logging` logger of the given name and sets its level.

        Args:
            name: Logger name; the generator passes its module name.
            level: Logging level set on that logger.
        """
        self._log = _logging.getLogger(name)
        self._log.setLevel(level)

    def info(self, msg: str):
        """Why: The generator reports its progress (stage names, node and edge counts) through this
        method.

        What: Forwards the message to the wrapped logger at INFO level.

        Args:
            msg: Text to log.
        """
        self._log.info(msg)

    def warning(self, msg: str):
        """Why: The skeleton stage reports a missing cuCIM or an empty skeleton through this method.

        What: Forwards the message to the wrapped logger at WARNING level.

        Args:
            msg: Text to log.
        """
        self._log.warning(msg)

    def error(self, msg: str):
        """Why: `find_route` and the Delaunay stage report failures through this method instead of
        raising.

        What: Forwards the message to the wrapped logger at ERROR level.

        Args:
            msg: Text to log.
        """
        self._log.error(msg)


@_dataclass
class Point:
    """What: Stand-in for `swagger.models.Point`: a world position with x, y and an optional z in
    metres. `pixel_to_world` returns it, and `world_to_pixel`, `find_route` and `get_node_ids` take
    it.
    """
    # World x in metres.
    x: float
    # World y in metres.
    y: float
    # World z in metres; 0 unless given, and ignored by the coordinate transforms.
    z: float = 0.0


def pixel_to_world(row, col, resolution, x_offset, y_offset, cos_rot, sin_rot):
    """swagger.utils.pixel_to_world equivalent: y_offset already includes
    image_height*resolution (see build_graph_from_grid_map), row grows downward.

    Why: Converts a node's pixel to the world frame; it stands in for `swagger.utils.pixel_to_world`
    and is called by `WaypointGraphGenerator._pixel_to_world`.

    What: Computes x = col * resolution and y = -row * resolution, rotates by the given angle and
    adds the offsets, which are therefore the world position of pixel (0, 0).
    `build_graph_from_grid_map` adds the image height to its own y offset before calling, so that
    its caller's offsets mean the image's bottom-left corner. There is no half-cell shift: (row,
    col) maps to the top-left corner of its cell.

    Args:
        row: Pixel row, 0 at the top of the image and increasing downwards.
        col: Pixel column, 0 at the left.
        resolution: Cell size in metres per pixel.
        x_offset: World x of pixel (0, 0), the image's top-left corner, in metres.
        y_offset: World y of pixel (0, 0), in metres: the build's y offset plus the image height
            times the resolution.
        cos_rot: Cosine of the rotation of the image about z relative to the world.
        sin_rot: Sine of the same rotation.

    Returns:
        point: `Point` with world x and y in metres and z = 0.
    """
    x_m = col * resolution
    y_m = -row * resolution
    return Point(
        x=cos_rot * x_m - sin_rot * y_m + x_offset,
        y=sin_rot * x_m + cos_rot * y_m + y_offset,
        z=0.0,
    )


def world_to_pixel(point, resolution, x_offset, y_offset, cos_rot, sin_rot):
    """Inverse of pixel_to_world; returns (row, col) ints.

    Why: Inverse of `pixel_to_world`, called by `WaypointGraphGenerator._world_to_pixel` so that
    route and lookup queries can index the maps.

    What: Subtracts the offsets, undoes the rotation, divides by the resolution and rounds to the
    nearest integers. The result is not clamped to the image.

    Args:
        point: World position in metres: an object with `.x` and `.y` (a plain tuple is not accepted
            here).
        resolution: Cell size in metres per pixel.
        x_offset: World x of pixel (0, 0), in metres.
        y_offset: World y of pixel (0, 0), in metres.
        cos_rot: Cosine of the rotation of the image about z relative to the world.
        sin_rot: Sine of the same rotation.

    Returns:
        row: Pixel row (int), not clamped.
        col: Pixel column (int), not clamped.
    """
    dx, dy = point.x - x_offset, point.y - y_offset
    x_m = cos_rot * dx + sin_rot * dy
    y_m = -sin_rot * dx + cos_rot * dy
    return int(round(-y_m / resolution)), int(round(x_m / resolution))


@dataclass
class Color:
    """What: A colour of three channels, each checked to lie in 0-255. The config uses it for the edge
    and node colours of `visualize_graph`.
    """
    # Red by name, 0-255. `to_tuple` puts it first, and `visualize_graph` passes that tuple to
    # OpenCV on a BGR image, where the first channel is drawn as blue.
    r: int  # Red value
    # Green, 0-255.
    g: int  # Green value
    # Blue by name, 0-255. It is third in `to_tuple`, which OpenCV draws as red on the BGR image.
    b: int  # Blue value

    def __post_init__(self):
        """Why: Rejects a colour that OpenCV could not draw as given.

        What: Raises `ValueError` if any of the three channel values lies outside 0-255.
        """
        for color, name in [(self.r, "Red"), (self.g, "Green"), (self.b, "Blue")]:
            if not (0 <= color <= 255):
                raise ValueError(f"{name} value must be between 0 and 255")

    def to_tuple(self) -> tuple[int, int, int]:
        """Why: `visualize_graph` needs the colour as the plain tuple that OpenCV's drawing functions
        take.

        What: Returns the channels in the order (r, g, b).

        Returns:
            rgb: Tuple (r, g, b) of ints 0-255; OpenCV reads it as (blue, green, red) on a BGR
                image.
        """
        return self.r, self.g, self.b


@dataclass
class WaypointGraphGeneratorConfig:
    """Configuration for waypoint graph generation algorithm.

    All distance parameters are specified in meters and are converted
    to pixel units internally based on the resolution when needed.

    What: Settings of the NVIDIA generator: sampling and pruning distances in metres (converted to
    whole pixels, rounded up, with the map resolution), a switch for each stage and the colours of
    the debug image.
    """

    # Graph generation parameters (in meters)
    # Length in metres of the pieces each skeleton branch is cut into; the ends of a piece become
    # nodes. Counted in pixels along the branch, not in Euclidean length.
    skeleton_sample_distance: float = 1.5  # Distance between samples along skeleton image
    # Unitless. Boundary nodes are placed on the contour at factor x `safety_distance` from
    # obstacles, while the collision map is inflated by the safety distance only; a factor above 1
    # (enforced) keeps those nodes outside it.
    boundary_inflation_factor: float = 1.5  # Factor to inflate boundaries by safety distance (unitless)
    # Spacing in metres of the nodes interpolated along each straight contour segment; the contour's
    # vertices are always nodes.
    boundary_sample_distance: float = 2.5  # Distance between samples along contour
    # Free-space sampling adds nodes until no pixel is farther than this many metres from an
    # occupied pixel or a node; also the grid pitch used for a fully free map.
    free_space_sampling_threshold: float = 1.5  # Maximum distance from obstacles

    # Graph pruning parameters (in meters)
    # Nodes within this many metres of each other are merged during pruning, when the removed node's
    # edges can be re-attached without collision.
    merge_node_distance: float = 0.25  # Maximum distance to merge nodes
    # Connected components whose edge lengths add up to less than this many metres are deleted
    # during pruning.
    min_subgraph_length: float = 0.25  # Minimum total edge length to keep

    # Colors for visualization
    # Colour of the edges in the image written by `visualize_graph` (see `Color` for the channel
    # order).
    edge_color: Color = field(default_factory=lambda: Color(r=0, g=0, b=255))
    # Colour of the node dots in the image written by `visualize_graph`.
    node_color: Color = field(default_factory=lambda: Color(r=255, g=0, b=0))

    # Function flags
    # Run the skeleton stage (needs `skan`, and cuCIM or scikit-image).
    use_skeleton_graph: bool = True
    # Run the boundary-contour stage.
    use_boundary_sampling: bool = True
    # Run the free-space sampling stage.
    use_free_space_sampling: bool = True
    # Add collision-free Delaunay edges between all nodes. It is the only stage that connects
    # free-space nodes, so with it off and pruning on they are deleted as isolated nodes.
    use_delaunay_shortcuts: bool = True
    # Run the merge of close nodes and the removal of isolated nodes and small components.
    prune_graph: bool = True

    def __post_init__(self):
        """Validate configuration parameters after initialization.

        Why: Reports an invalid setting when the config is created instead of during a build.

        What: Raises `ValueError` if any of `skeleton_sample_distance`, `boundary_sample_distance`,
        `free_space_sampling_threshold`, `merge_node_distance` or `min_subgraph_length` is not
        positive, or if `boundary_inflation_factor` is not greater than 1.0.
        """
        # List of float parameters that must be positive
        distance_params = [
            "skeleton_sample_distance",
            "boundary_sample_distance",
            "free_space_sampling_threshold",
            "merge_node_distance",
            "min_subgraph_length",
        ]

        # Check each parameter
        for name in distance_params:
            value = getattr(self, name)
            if value <= 0:
                raise ValueError(f"Parameter '{name}' must be greater than 0, got {value}")

        if self.boundary_inflation_factor <= 1.0:
            raise ValueError("Parameter 'boundary_inflation_factor' must be greater than 1.0")


class WaypointGraphGenerator:
    """What: NVIDIA's CPU waypoint graph generator: it turns one occupancy image into a NetworkX graph
    whose nodes carry pixel and world positions and whose edges are collision-checked against the
    obstacles inflated by the robot radius, and it answers route and nearest-node queries on that
    graph. In this repository it serves only as the correctness oracle of the batched pipeline; the
    class of the same name in `waypoint_graph_generator.py` is a separate, reduced copy.
    """
    def __init__(
        self, config: WaypointGraphGeneratorConfig = WaypointGraphGeneratorConfig(), logger_level: int = logging.INFO
    ):
        """Why: Creates an idle generator; `oracle_local_graph` in `benchmarks/metrics.py` builds one
        with the default config for every map it scores.

        What: Stores the config, resets the map, transform and lookup state and wraps a `Logger` at
        the given level. The default config is one object created when the module is imported, so
        every generator constructed without a config shares it.

        Args:
            config: Generator settings. The default is a single shared
                `WaypointGraphGeneratorConfig()` instance (a mutable default argument).
            logger_level: Logging level for the generator's `Logger`.
        """
        self._graph: nx.Graph | None = None  # Store the current graph
        self._original_map: np.ndarray | None = None  # Store original map for visualization
        # Store inflated map for collision checks, shape is the same as the original map
        self._inflated_map: np.ndarray | None = None
        self._config = config  # Store graph generation configuration
        self._resolution: float | None = None  # Store resolution for coordinate conversion
        self._safety_distance: float | None = None  # Store robot radius for visualization
        self._occupancy_threshold: int = 127  # Store occupancy threshold
        # Store transform parameters
        self._x_offset: float = 0.0
        self._y_offset: float = 0.0
        self._rotation: float = 0.0  # Rotation in radians
        self._cos_rot: float = 1.0
        self._sin_rot: float = 0.0
        # Initialize logger
        self._logger = Logger(__name__, level=logger_level)

        self._node_map: np.ndarray | None = (
            None  # Map of nodes for quick lookup, pixel values are node indices if not NaN
        )

    @property
    def graph(self) -> nx.Graph:
        """Why: Read access to the last built graph without building again.

        What: Returns the graph stored by the last `build_graph_from_grid_map` call, or None before
        the first build.

        Returns:
            graph: The `networkx.Graph` of the last build, or None.
        """
        return self._graph

    def build_graph_from_grid_map(
        self,
        image: np.ndarray,
        resolution: float,
        safety_distance: float,
        occupancy_threshold: int = 127,
        x_offset: float = 0.0,
        y_offset: float = 0.0,
        rotation: float = 0.0,
    ) -> nx.Graph:
        """
        Build a waypoint graph from an occupancy grid map.

        Args:
            image: Occupancy grid (0-255, where values <= threshold are considered occupied)
            resolution: Meters per pixel in the map
            safety_distance: Radius of the robot in meters
            occupancy_threshold: Threshold to determine occupied cells (0-255)
            x_offset: Translation in the x direction (meters)
            y_offset: Translation in the y direction (meters)
            rotation: Rotation about the Z axis (radians)

        Returns:
            NetworkX.Graph object containing the waypoint graph

        Why: The generator's entry point: it builds the full waypoint graph, nodes and edges, of one
        occupancy image. In the repository `oracle_local_graph` in `benchmarks/metrics.py` calls it
        to get the reference graph for the batched pipeline's correctness metrics.

        What: Thresholds the image; a fully free image gets a regular grid graph and a collision map
        that blocks only a frame of one safety distance along the border. Otherwise it inflates the
        obstacles with the distance transform and builds the graph in pixel coordinates: skeleton
        edges, boundary contour nodes and edges, free-space nodes, Delaunay shortcut edges and
        pruning, each behind its config switch. Finally it re-keys the nodes to integers with
        `world` and `pixel` attributes, converts the edge weights to metres and builds the
        nearest-node lookup map.

        Args:
            image: (H, W) uint8 NumPy array, 0-255: values above `occupancy_threshold` are free, all
                others occupied. Row 0 is the top of the map.
            resolution: Cell size in metres per pixel.
            safety_distance: Robot radius in metres: pixels closer than this to an occupied pixel or
                to the image border form the collision map that every edge is checked against.
            occupancy_threshold: Pixel values strictly above this are free.
            x_offset: World x of the image's bottom-left corner, in metres (the ROS map origin).
            y_offset: World y of the image's bottom-left corner, in metres; the image height is
                added internally.
            rotation: Rotation of the image about z relative to the world, in radians.

        Returns:
            graph: `networkx.Graph`: nodes keyed 0..N-1 with `world` (x, y, 0.0) in metres and
                `pixel` (row, col), plus `node_type` = `boundary` on contour nodes only; edges carry
                `weight` in metres and `edge_type` (`skeleton`, `contour`, `delaunay`, `merge` or
                `grid`). Also kept as `self.graph`.
        """
        self._logger.info("Building graph from grid map...")
        self._resolution = resolution
        self._safety_distance = safety_distance
        self._original_map = copy.deepcopy(image)
        self._occupancy_threshold = occupancy_threshold
        self._x_offset = x_offset

        # When using ROS coordinates, we need to add the image height to the y_offset
        # This shifts the origin from top-left to bottom-left
        image_height = image.shape[0]
        self._y_offset = y_offset + (image_height * resolution)  # Add image height in meters

        self._cos_rot = np.cos(rotation)
        self._sin_rot = np.sin(rotation)
        self._node_map = None

        # Check if map is completely free before performing distance transform
        free_map = (self._original_map > self._occupancy_threshold).astype(np.uint8)
        if np.all(free_map):
            self._inflated_map = np.zeros_like(free_map, dtype=np.uint8)
            margin = self._to_pixels_int(self._safety_distance)
            self._inflated_map[:margin, :] = 1
            self._inflated_map[-margin:, :] = 1
            self._inflated_map[:, :margin] = 1
            self._inflated_map[:, -margin:] = 1
            # Map is completely free (all values > threshold), create grid graph directly
            self._graph = self._create_grid_graph(
                image.shape, grid_sample_distance=self._to_pixels_int(self._config.free_space_sampling_threshold)
            )
            self._build_nearest_node_map(self._graph)
            return self._graph

        # Map has obstacles, perform distance transform
        self._distance_transform(free_map)

        # Build graph from the skeleton of the map. Samples the nodes and edges along the skeleton.
        if self._config.use_skeleton_graph:
            graph = self._build_graph_from_skeleton(
                skeleton_sample_distance=self._to_pixels_int(self._config.skeleton_sample_distance)
            )
        else:
            graph = nx.Graph()

        # Sample nodes along obstacle boundaries
        if self._config.use_boundary_sampling:
            self._sample_obstacle_boundaries(
                graph, sample_distance=self._to_pixels_int(self._config.boundary_sample_distance)
            )

        # Sample nodes in free space
        if self._config.use_free_space_sampling:
            self._sample_free_space(
                graph, distance_threshold=self._to_pixels_int(self._config.free_space_sampling_threshold)
            )

        # Add shortcuts
        if self._config.use_delaunay_shortcuts:
            self._add_delaunay_shortcuts(graph)

        # Prune unnecessary nodes and edges from the graph
        if self._config.prune_graph:
            self._prune_graph(graph)

        # Add world coordinates to nodes
        graph = self._to_world_coordinates(graph)

        # Store and convert the graph to CSR format
        self._graph = graph
        self._logger.info(f"Final graph has {len(graph.nodes)} nodes and {len(graph.edges)} unique edges")
        self._build_nearest_node_map(self._graph)
        return self._graph

    def _astar_heuristic(self, n1, n2):
        """A* heuristic for the graph.

        Why: `find_route` runs `networkx.astar_path`, which needs an estimate of the remaining
        distance between two nodes.

        What: Returns the straight-line xy distance in metres between the two nodes' `world`
        positions.

        Args:
            n1: Id of a node of the current graph.
            n2: Id of another node of the current graph.

        Returns:
            distance: Euclidean xy distance between the two nodes, in metres.
        """
        world_n1 = self._graph.nodes[n1]["world"]
        world_n2 = self._graph.nodes[n2]["world"]
        return np.linalg.norm([world_n1[0] - world_n2[0], world_n1[1] - world_n2[1]])

    def find_route(self, start: Point, goal: Point, shortcut_distance: float = 0.0) -> list[Point]:
        """Find a route between two points in the graph. If the distance between the start and goal is less than
        shortcut_distance, we check if the line between them is collision free and return the start and goal points
        if it is. Otherwise, we use A* to find a route on the graph.

        Why: The route query of the original NVIDIA API: a path from one world point to another
        along the graph. Not called anywhere in the repository.

        What: Rejects a start or goal that is outside the map or inside the inflated obstacles. If
        the two points are closer than `shortcut_distance` and the straight line between them is
        free, it returns just those two points. Otherwise it looks up each point's graph node in the
        nearest-node map, checks that the point reaches its node in a straight line without
        collision, and runs A* over the edge weights. Every failure is logged and gives an empty
        list; a missing graph raises `RuntimeError`.

        Args:
            start: Start position: a `Point` in the world frame, in metres.
            goal: Goal position: a `Point` in the world frame, in metres.
            shortcut_distance: Distance in metres below which a direct collision-free line replaces
                the graph search; 0 turns the shortcut off.

        Returns:
            route: List of `Point`: the start, the graph nodes along the path and the goal; an empty
                list when no route is found.
        """
        if self._graph is None:
            raise RuntimeError("No graph has been built yet")

        distance = np.linalg.norm([start.x - goal.x, start.y - goal.y])
        start_pixel = self._world_to_pixel(start)
        goal_pixel = self._world_to_pixel(goal)

        if not self._is_valid_point(*start_pixel):
            self._logger.error(f"{start} Start is out of bounds or in inflated obstacle space")
            return []
        if not self._is_valid_point(*goal_pixel):
            self._logger.error(f"{goal} Goal is out of bounds or in inflated obstacle space")
            return []

        if distance < shortcut_distance and not self._check_line_collision(start_pixel, goal_pixel):
            return [start, goal]

        try:
            start_node, goal_node = self.get_node_ids([start, goal])
        except Exception as e:
            self._logger.error(f"Error getting start and goal nodes: {start} - {goal}: {e}")
            return []

        if start_node is None:
            self._logger.error(f"{start} Start is out of bounds")
            return []
        if goal_node is None:
            self._logger.error(f"{goal} Goal is out of bounds")
            return []

        try:
            start_node_pixel = self._graph.nodes[start_node]["pixel"]
            goal_node_pixel = self._graph.nodes[goal_node]["pixel"]
            if self._check_line_collision(start_pixel, start_node_pixel) or self._check_line_collision(
                goal_node_pixel, goal_pixel
            ):
                self._logger.error(f"Start or goal cannot connect to graph safely: {start} - {goal}")
                return []

            route_nodes = nx.astar_path(self._graph, start_node, goal_node, heuristic=self._astar_heuristic)
            return (
                [start]
                + [
                    Point(
                        x=self._graph.nodes[node]["world"][0],
                        y=self._graph.nodes[node]["world"][1],
                        z=self._graph.nodes[node]["world"][2],
                    )
                    for node in route_nodes
                ]
                + [goal]
            )
        except nx.NetworkXNoPath:
            self._logger.error(f"No path found for start: {start} and goal: {goal}")
            return []

    def _distance_transform(self, free_map: np.ndarray):
        """Inflate obstacles in the occupancy grid using a distance transform.

        Why: Produces the collision map that every edge check uses and the distance field from which
        the boundary contours are taken.

        What: Pads the free mask with a one-pixel ring of zeros, so that the image border counts as
        an obstacle, and runs OpenCV's exact Euclidean distance transform. `self._inflated_map` is
        set to 1 where the distance is below `safety_distance / resolution` pixels (no inflation
        factor here) and cropped back to the image size. `self._dist_transform` is kept padded, one
        pixel larger on every side.

        Args:
            free_map: (H, W) uint8 NumPy array: 1 = free pixel, 0 = occupied.

        Outputs:
            self._dist_transform (in place): (H + 2, W + 2) float32: distance in pixels to the
                nearest non-free pixel, still padded.
            self._inflated_map (in place): (H, W) uint8: 1 = occupied or closer than the safety
                distance to an obstacle or to the image border, 0 = free for the robot.
        """
        # Pad the binary map by 1 pixel on all sides to avoid nodes being created on the edges of the map
        free_map = np.pad(free_map, ((1, 1), (1, 1)), mode="constant", constant_values=0)
        # Compute the distance transform
        self._dist_transform = cv2.distanceTransform(free_map, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        # Filter the distance transform by the robot's radius
        self._inflated_map = (self._dist_transform < self._safety_distance / self._resolution).astype(np.uint8)
        # Unpad the distance transform to get the original map shape
        self._inflated_map = self._inflated_map[1:-1, 1:-1]

    def _create_grid_graph(self, shape: tuple[int, int], grid_sample_distance: int) -> nx.Graph:
        """Create a grid graph for completely free maps with a margin from the borders.

        Why: Shortcut of `build_graph_from_grid_map` for an image without obstacles: a regular
        lattice with edges replaces all the sampling stages.

        What: Places nodes every `step` pixels inside a margin of one safety distance (rounded up to
        whole pixels), where `step` is the requested pitch capped at half the smaller inner
        dimension, and links each node to its right, lower and lower-right neighbours with edges of
        type `grid`. The graph is passed through `_to_world_coordinates`, so nodes come out as
        integer ids and weights in metres. Raises `ValueError` when the height or the width is at
        most twice the margin.

        Args:
            shape: (height, width) of the image in pixels; must have exactly two entries.
            grid_sample_distance: Requested grid pitch in pixels.

        Returns:
            graph: `networkx.Graph` in world form: integer node ids with `world` and `pixel`
                attributes, `grid` edges weighted in metres.
        """
        self._logger.info("Creating grid for completely free map with margin...")
        height, width = shape

        # Calculate margin based on robot radius and resolution
        margin = self._to_pixels_int(self._safety_distance)

        # For very small maps, just create a single node
        if height <= 2 * margin or width <= 2 * margin:
            raise ValueError(
                f"Map is too small to create a grid graph (height: {height}, width: {width}, safety_distance:"
                f" {self._safety_distance}, resolution: {self._resolution})"
            )

        # Ensure minimum step size of 1 pixel
        # Choose step size for grid:
        # - Minimum of 1 pixel to ensure we can always create a grid
        # - Maximum of `free_space_sampling_threshold` pixels to avoid too sparse sampling in large maps
        # - For medium maps, use half the smallest map dimension (after margins)
        #   to create a reasonable number of waypoints
        step = max(1, min(grid_sample_distance, min(height - 2 * margin, width - 2 * margin) // 2))
        graph = nx.Graph()

        # Create grid nodes starting from corners with a margin
        for y in range(margin, height - margin, step):
            for x in range(margin, width - margin, step):
                graph.add_node((y, x))
                # Connect to right neighbor
                if x + step < width - margin:
                    graph.add_edge((y, x), (y, x + step), weight=step, edge_type="grid")
                # Connect to bottom neighbor
                if y + step < height - margin:
                    graph.add_edge((y, x), (y + step, x), weight=step, edge_type="grid")
                # Connect to diagonal neighbor
                if x + step < width - margin and y + step < height - margin:
                    graph.add_edge((y, x), (y + step, x + step), weight=step * np.sqrt(2), edge_type="grid")

        self._logger.info(f"Created grid graph with {len(graph.nodes)} nodes and {len(graph.edges)} edges")
        return self._to_world_coordinates(graph)

    def _to_world_coordinates(self, graph: nx.Graph) -> nx.Graph:
        """Convert nodes from pixel coordinates to world coordinates.

        Takes a NetworkX graph with nodes in pixel coordinates (y,x) and converts them to world coordinates (x,y,z)
        using the current transform parameters (resolution, offset, rotation). Edge weights are scaled by resolution
        to convert from pixels to meters.

        Args:
            graph: NetworkX graph with nodes in pixel coordinates (y,x)

        Returns:
            NetworkX graph with nodes converted to world coordinates (x,y,z) tuples, preserving all attributes.
            Original pixel coordinates are stored in node attribute 'pixel'.

        Why: All stages work on nodes keyed by their (row, col) pixel; callers need world positions,
        integer node ids and weights in metres. `build_graph_from_grid_map` calls it last, and
        `_create_grid_graph` calls it for the grid.

        What: Creates a new graph in which node i, in iteration order, carries `world` = (x, y, z)
        from `_pixel_to_world`, `pixel` = (row, col) and the attributes of the old node. Every edge
        is copied with its weight multiplied by the resolution.

        Args:
            graph: `networkx.Graph` whose node keys are (row, col) pixels and whose edge weights are
                pixel lengths; its edge data are modified in place (weights become metres).

        Returns:
            world_graph: New `networkx.Graph` with integer node ids 0..N-1, `world` and `pixel` node
                attributes and edge weights in metres.
        """
        world_graph = nx.Graph()
        pixel_to_id_lookup = {}
        # Convert each node to world coordinates and store mapping
        for i, (node, data) in enumerate(graph.nodes(data=True)):
            row, col = node
            world_point = self._pixel_to_world(row, col)
            world_point_array = tuple((world_point.x, world_point.y, world_point.z))
            pixel = (int(row), int(col))
            world_graph.add_node(i, world=world_point_array, pixel=pixel, **data)
            pixel_to_id_lookup[node] = i

        # Convert edge weights from pixels to meters and copy edges
        for src, dst, data in graph.edges(data=True):
            data["weight"] = float(data["weight"]) * self._resolution
            world_graph.add_edge(pixel_to_id_lookup[src], pixel_to_id_lookup[dst], **data)

        return world_graph

    def _build_graph_from_skeleton(self, skeleton_sample_distance: int) -> np.ndarray:
        """Generate a graph from the skeleton of the inflated map.

        Why: The first stage of a build when `use_skeleton_graph` is set: it lays nodes and edges
        along the centrelines of corridors and rooms, the medial axis of the space the robot fits
        in.

        What: Thins the non-inflated region to a one-pixel skeleton with cuCIM's `thin`, or with
        scikit-image's `skeletonize` when the cuCIM import or call raises `ImportError` or
        `RuntimeError`, and traces its branches with `skan.Skeleton`. Each branch is cut into
        `max(1, len(branch) // skeleton_sample_distance)` pieces of equal pixel count (a few pixels
        at the end of a branch can be left over); the two end pixels of a piece become nodes joined
        by an edge of type `skeleton`, weighted by their straight-line pixel distance. A piece whose
        straight line collides with the inflated map adds nothing. An empty skeleton gives an empty
        graph.

        Args:
            skeleton_sample_distance: Target piece length in pixels along a skeleton branch (the
                config value converted to pixels and rounded up).

        Returns:
            graph: `networkx.Graph` keyed by (row, col) pixels with `skeleton` edges weighted in
                pixels; possibly empty.
        """
        import skan

        self._logger.info("Generating skeleton...")
        try:
            from cucim.skimage.morphology import thin

            skeleton_image = thin((1 - self._inflated_map).view(cp.uint8))
            # self._inflated_map has 1 means occupied.
        except (RuntimeError, ImportError) as e:
            from skimage.morphology import skeletonize

            self._logger.warning(f"Failed to generate skeleton with cucim: {e}. Falling back to skimage.")
            skeleton_image = skeletonize(1 - self._inflated_map)

        if skeleton_image.sum() == 0:
            self._logger.warning("No skeleton found in map")
            return nx.Graph()

        self._logger.info("Building graph from skeleton...")
        # Convert to numpy if it's a cupy array, otherwise use as-is
        if hasattr(skeleton_image, "get"):  # cupy array
            skeleton_image_np = skeleton_image.get()
        else:  # numpy array
            skeleton_image_np = skeleton_image
        skeleton = skan.Skeleton(skeleton_image_np)
        graph = nx.Graph()

        for i in range(skeleton.n_paths):
            branch = skeleton.path_coordinates(i)
            # Count the number of segments in the branch
            num_segments = max(1, len(branch) // skeleton_sample_distance)
            segment_length = len(branch) // num_segments
            for j in range(num_segments):
                start = branch[j * segment_length]
                end = branch[min((j + 1) * segment_length, len(branch) - 1)]
                if self._check_line_collision(start, end):
                    continue
                dist = np.linalg.norm(end - start)
                graph.add_edge((start[0], start[1]), (end[0], end[1]), weight=dist, edge_type="skeleton")
        self._logger.info(f"Created skeleton graph with {len(graph.nodes)} nodes and {len(graph.edges)} edges")
        return graph

    def _check_line_collision(self, p0, p1):
        """
        Check if the line between two points intersects with any obstacles.

        Args:
            p0: Coordinates of the start point (y, x)
            p1: Coordinates of the end point (y, x)

        Returns:
            True if there is a collision, False otherwise

        Why: Every edge the generator proposes (skeleton pieces, contour links, Delaunay shortcuts,
        merges) and the route queries must not cut through obstacles; this is the one test they all
        share.

        What: Rounds both points to pixels and walks the Bresenham line between them over
        `_inflated_map`. It reports a collision when an endpoint or any pixel of the line is outside
        the map or on an inflated pixel; the two endpoints are tested too.

        Args:
            p0: (row, col) of the first point in pixels; floats are rounded.
            p1: (row, col) of the second point in pixels; floats are rounded.

        Returns:
            collision: True when the segment is blocked or leaves the map, False when it is free.
        """
        # Bresenham's line algorithm to get the pixels the line passes through
        y0, x0 = (int(round(v)) for v in p0)
        y1, x1 = (int(round(v)) for v in p1)
        if not self._is_within_bounds(y0, x0) or not self._is_within_bounds(y1, x1):
            return True
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy

        while True:
            if not self._is_within_bounds(y0, x0):
                return True
            if self._inflated_map[y0, x0]:
                return True  # Return early if a collision is detected
            if (y0 == y1) and (x0 == x1):
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy

        return False  # No collision detected

    def _sample_free_space(self, graph, distance_threshold: float):
        """
        Iteratively sample free space in a map by identifying and adding nodes at local maxima
        of large distance areas until no such areas remain.

        Args:
            graph: The graph to which new nodes will be added.
            distance_threshold: The threshold to identify areas with large distances.

        Why: Adds nodes in open areas that neither the skeleton nor the contours cover, so that no
        free pixel is left farther than the threshold from a node or an occupied pixel.

        What: Builds a mask that is 0 on the occupied pixels of the raw map (not the inflated one)
        and on the existing node pixels, and repeats: distance transform, take the 3 x 3 local
        maxima whose distance exceeds the threshold, and add each as a node unless an R-tree finds a
        node added by this stage inside the square of half-width `distance_threshold / 2` around it.
        It loops until no distance exceeds the threshold, with no cap on the number of rounds. The
        new nodes have no attributes and no edges; only the Delaunay stage connects them later.

        Args:
            graph: `networkx.Graph` keyed by (row, col) pixels, holding the nodes found so far;
                changed in place.
            distance_threshold: Coverage distance in pixels: sampling continues while some pixel is
                farther than this from every node and occupied pixel.

        Outputs:
            graph (in place): The free-space nodes are added to `graph`; nothing is returned.
        """
        from rtree import index

        # Initialize distance map with a large value
        # self._original_map is the deep copy of the original occupancy grid map (0-255)
        distance_map = np.full(self._original_map.shape, np.inf, dtype=np.float64)

        # Set occupied pixels to 0, leq to occupancy threshold -> occupied
        distance_map[self._original_map <= self._occupancy_threshold] = 0

        # Set node pixels to 0
        for node in graph.nodes():
            row, col = node
            distance_map[row, col] = 0

        # Initialize R-tree index
        idx = index.Index()

        # Initialize kernel for dilation
        kernel = np.ones((3, 3), np.uint8)

        while True:
            # Use distance transform to calculate distances to the nearest node
            distance_map = cv2.distanceTransform(
                (distance_map > 0).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
            )

            # Identify large distance areas
            large_distance_areas = (distance_map > distance_threshold).astype(np.uint8)

            if not np.any(large_distance_areas):
                break

            # Dilate the large distance areas
            dilated = cv2.dilate(distance_map, kernel)

            # Find local maxima
            local_maxima_mask = (distance_map == dilated) & (large_distance_areas > 0)
            local_maxima_coords = np.column_stack(np.where(local_maxima_mask))

            # Add local maxima as nodes in the graph
            for coord in local_maxima_coords:
                row, col = coord
                # Check if there are any nodes within distance_threshold/2
                half_threshold = distance_threshold / 2
                bounding_box = (col - half_threshold, row - half_threshold, col + half_threshold, row + half_threshold)
                intersections = list(idx.intersection(bounding_box))
                if len(intersections) == 0:
                    graph.add_node((row, col))
                    idx.insert(len(graph.nodes) - 1, (col, row, col, row))  # Insert node into R-tree
                    distance_map[row, col] = 0

    def _add_delaunay_shortcuts(self, graph: nx.Graph):
        """
        Create shortcuts based on Delaunay triangulation of nodes.

        Args:
            graph: NetworkX graph to add shortcuts to

        Why: The earlier stages leave separate families of nodes (skeleton chains, contour rings,
        isolated free-space nodes); this stage joins them and adds straight shortcuts. Without it
        the free-space nodes stay isolated and pruning deletes them.

        What: Triangulates all node pixels with SciPy's Delaunay and, for every triangle side that
        is not yet an edge, adds an edge of type `delaunay`, weighted by its pixel length, when the
        straight line is collision-free. It does nothing for fewer than three nodes, and logs an
        error and skips the stage if the triangulation fails.

        Args:
            graph: `networkx.Graph` keyed by (row, col) pixels; the shortcut edges are added in
                place.

        Outputs:
            graph (in place): Collision-free Delaunay edges are added to `graph`; nothing is
                returned.
        """
        self._logger.info("Adding Delaunay shortcuts...")
        nodes = list(graph.nodes())
        if len(nodes) < 3:  # Need at least 3 points for triangulation
            return

        # Convert nodes to numpy array and compute triangulation
        node_coords = np.array(nodes)
        try:
            tri = Delaunay(node_coords)
        except Exception as e:
            self._logger.error(f"Skipping Delaunay triangulation: {e}")
            return

        # Collect edges for batch processing
        edge_candidates = set()
        for simplex in tri.simplices:
            for i in range(3):
                n1, n2 = tuple(sorted([nodes[simplex[i]], nodes[simplex[(i + 1) % 3]]]))
                if not graph.has_edge(n1, n2):
                    edge_candidates.add((n1, n2))

        if not edge_candidates:
            return
        # Add valid edges
        for n1, n2 in edge_candidates:
            if not self._check_line_collision(n1, n2):
                dist = np.sqrt((n2[0] - n1[0]) ** 2 + (n2[1] - n1[1]) ** 2)
                graph.add_edge(n1, n2, weight=dist, edge_type="delaunay")

    def _sample_obstacle_boundaries(self, graph: nx.Graph, sample_distance: float = 50) -> list[tuple[int, int]]:
        """
        Sample nodes along obstacle boundaries.

        Args:
            graph: Existing graph
            sample_distance: Distance between samples along contour (in pixels).
                           Defaults to 50 (pixels).

        Why: Places nodes that follow the walls at `boundary_inflation_factor` times the safety
        distance and links them into rings a robot can follow around obstacles; run when
        `use_boundary_sampling` is set.

        What: Takes the contours of the region that is at least that far from obstacles. For each
        contour it adds every vertex, and the points interpolated at least `sample_distance` pixels
        apart along each straight segment, as nodes with `node_type = "boundary"`. It then calls
        `_connect_contour_nodes` to join consecutive nodes of the contour with collision-checked
        edges.

        Args:
            graph: `networkx.Graph` keyed by (row, col) pixels; nodes and edges are added in place.
            sample_distance: Minimum spacing in pixels of the interpolated nodes along a contour
                segment; the caller passes `boundary_sample_distance` in pixels, rounded up.

        Returns:
            graph (in place): Boundary nodes and `contour` edges are added to `graph`. The function
                returns None, although its annotation says a list of pixels.
        """
        # Find contours of inflated obstacles
        contours = self._find_obstacle_contours(
            self._config.boundary_inflation_factor * self._safety_distance / self._resolution
        )

        initial_num_nodes = len(graph.nodes())

        # Process each contour
        for contour in contours:
            contour_nodes = []

            # Process each vertex in the contour
            for i in range(len(contour)):
                p1 = contour[i][0]
                p2 = contour[(i + 1) % len(contour)][0]  # Wrap around to first point

                # Convert first point to y,x format
                row_1, col_1 = int(p1[1]), int(p1[0])
                contour_nodes.append((row_1, col_1))
                graph.add_node((row_1, col_1), node_type="boundary")

                # Calculate distance to next vertex
                segment_length = np.linalg.norm(p2 - p1)
                # Add intermediate points
                num_intermediate = int(segment_length / sample_distance)
                # Skip first and last points
                intermediate_points = np.linspace(p1, p2, num=num_intermediate, endpoint=False).astype(int).tolist()[1:]
                for point in intermediate_points:
                    # Interpolate point
                    col, row = point

                    # Add interpolated point
                    contour_nodes.append((row, col))
                    graph.add_node((row, col), node_type="boundary")

            # Connect consecutive nodes along the contour
            self._connect_contour_nodes(contour_nodes, graph)

        num_nodes_added = len(graph.nodes()) - initial_num_nodes
        self._logger.info(f"Added {num_nodes_added} nodes along obstacle boundaries")

    def _find_obstacle_contours(self, boundary_inflation: float) -> list[np.ndarray]:
        """Find contours of inflated obstacles using the distance map.

        Why: Boundary nodes follow the walls at a safe distance; this finds the curves they are
        placed on.

        What: Thresholds the distance transform at `boundary_inflation` pixels to get the region
        that far from obstacles and returns its outlines from `cv2.findContours`: every contour,
        outer ones and holes, reduced by the TC89-KCOS approximation to its dominant vertices. It
        works on the padded distance transform, so the coordinates are one pixel larger than image
        coordinates on both axes.

        Args:
            boundary_inflation: Clearance in pixels: pixels at least this far from every occupied
                pixel and from the image border form the region whose outline is traced.

        Returns:
            contours: List of OpenCV contours, each a (K, 1, 2) int32 array of (col, row) vertices
                in the padded image's coordinates.
        """
        # Use the distance transform to filter obstacles
        filtered_obstacles = (self._dist_transform >= boundary_inflation).astype(np.uint8)

        # Find contours
        contours, _ = cv2.findContours(filtered_obstacles, cv2.RETR_LIST, cv2.CHAIN_APPROX_TC89_KCOS)
        return contours

    def _is_within_bounds(self, row: int, col: int) -> bool:
        """Check if a point is within the bounds of the map.

        Why: Guards every index into the collision map: the line check, the node lookup and the
        flood-fill seeding all call it.

        What: Returns whether the pixel lies inside the shape of `_inflated_map`.

        Args:
            row: Pixel row to test.
            col: Pixel column to test.

        Returns:
            inside: True if 0 <= row < H and 0 <= col < W (bool).
        """
        return 0 <= row < self._inflated_map.shape[0] and 0 <= col < self._inflated_map.shape[1]

    def _is_valid_point(self, row: int, col: int) -> bool:
        """Check if a point is within bounds and in free space.

        Why: `find_route` rejects a start or goal that is outside the map or inside the inflated
        obstacles.

        What: Returns True when the pixel is within bounds and `_inflated_map` is 0 there.

        Args:
            row: Pixel row to test.
            col: Pixel column to test.

        Returns:
            valid: True if the robot may stand on that pixel (bool).
        """
        return self._is_within_bounds(row, col) and not self._inflated_map[row, col]

    def _connect_contour_nodes(self, contour_nodes: list[tuple[int, int]], graph: nx.Graph):
        """Connect consecutive nodes along the contour.

        Why: Turns the ordered nodes of one contour into a closed ring of edges, which is how
        boundary nodes get their connectivity in this generator.

        What: Joins each node to the next one in the list, and the last to the first, with an edge
        of type `contour` weighted by their pixel distance. Pairs whose straight line collides with
        the inflated map are left unconnected.

        Args:
            contour_nodes: Ordered list of (row, col) pixels along one contour.
            graph: `networkx.Graph` that already holds those nodes; the edges are added in place.

        Outputs:
            graph (in place): `contour` edges are added to `graph`; nothing is returned.
        """
        for i in range(len(contour_nodes)):
            n1 = contour_nodes[i]
            n2 = contour_nodes[(i + 1) % len(contour_nodes)]

            if not self._check_line_collision(n1, n2):
                dist = np.sqrt((n1[0] - n2[0]) ** 2 + (n1[1] - n2[1]) ** 2)
                graph.add_edge(n1, n2, weight=dist, edge_type="contour")

    def _prune_graph(self, graph: nx.Graph):
        """Remove isolated nodes, small subgraphs, and merge close nodes.

        Why: Cleans the raw graph before it is returned: near-duplicate nodes, nodes left without
        any edge and tiny disconnected fragments are useless for routing.

        What: Merges nodes within `merge_node_distance` (in pixels, rounded up) with
        `_merge_close_nodes`, removes every isolated node, then deletes each connected component
        whose edge weights add up to less than `min_subgraph_length` in pixels. It runs while the
        graph is still in pixel coordinates, so the weights it sums are pixel lengths.

        Args:
            graph: `networkx.Graph` keyed by (row, col) pixels with edge weights in pixels; changed
                in place.

        Outputs:
            graph (in place): Nodes and edges are removed from, and `merge` edges added to, `graph`;
                nothing is returned.
        """
        self._logger.info("Pruning graph...")

        if len(graph.nodes()) > 0:
            # Merge nodes that are close to each other
            self._merge_close_nodes(graph, threshold=self._to_pixels_int(self._config.merge_node_distance))

        # Remove isolated nodes and small subgraphs
        graph.remove_nodes_from(list(nx.isolates(graph)))

        # Find connected components and filter small ones
        components = list(nx.connected_components(graph))
        for component in components:
            subgraph = graph.subgraph(component)
            total_length = sum(d["weight"] for _, _, d in subgraph.edges(data=True))
            if total_length < self._to_pixels_int(self._config.min_subgraph_length):
                graph.remove_nodes_from(component)

    def _merge_close_nodes(self, graph: nx.Graph, threshold: float):
        """Merge nodes that are within a certain distance threshold.

        Why: Different stages put nodes almost on the same pixel; merging them removes the
        duplicates while keeping the graph connected.

        What: Repeatedly finds all node pairs within `threshold` pixels with a KD-tree and merges
        the second node of each pair into the first. The second node's neighbours are re-attached to
        the first with edges of type `merge`, but only if every one of those straight lines is
        collision-free; otherwise the pair is left as it is. A second node with no other neighbours
        is simply removed. It stops when no close pair remains or a pass merges nothing.

        Args:
            graph: `networkx.Graph` keyed by (row, col) pixels; changed in place.
            threshold: Merge distance in pixels.

        Outputs:
            graph (in place): Merged nodes are removed and `merge` edges added; nothing is returned.
        """
        while True:
            nodes = list(graph.nodes())
            node_coords = np.array(nodes)
            tree = cKDTree(node_coords)

            # Find pairs of nodes that are close to each other
            pairs = tree.query_pairs(r=threshold)

            if not pairs:
                break  # Exit loop if no pairs are found

            merged = False  # Track if any merge happened in this iteration

            for n1_idx, n2_idx in pairs:
                n1 = nodes[n1_idx]
                n2 = nodes[n2_idx]

                # Skip if n2 has already been removed
                if not graph.has_node(n2):
                    continue

                # Merge n2 into n1 and update edges
                # Check if all n2's neighbors can connect to n1 without collision
                neighbors = [n for n in graph.neighbors(n2) if n != n1]
                if neighbors:
                    collision = False
                    for dst in neighbors:
                        if self._check_line_collision(n1, dst):
                            collision = True
                            break

                    # Only merge if all connections are valid
                    if not collision:
                        for neighbor in neighbors:
                            dist = np.sqrt((neighbor[0] - n1[0]) ** 2 + (neighbor[1] - n1[1]) ** 2)
                            graph.add_edge(n1, neighbor, weight=dist, edge_type="merge")
                        graph.remove_node(n2)
                        merged = True  # A merge occurred
                else:
                    # No neighbors to check, safe to remove
                    graph.remove_node(n2)
                    merged = True  # A merge occurred

            if not merged:
                break  # Exit loop if no merges occurred in this iteration

    def pixel_to_world(self, row: float, col: float) -> Point:
        """Convert pixel coordinates to world coordinates with the graph's current transform.

        Why: Public form of the pixel-to-world conversion for users of the graph. Not called
        anywhere in the repository.

        What: Forwards to `_pixel_to_world`, which applies the transform of the last build.

        Args:
            row: Pixel row, 0 at the top of the image.
            col: Pixel column, 0 at the left of the image.

        Returns:
            point: `Point` with world x and y in metres and z = 0.
        """
        return self._pixel_to_world(row, col)

    def world_to_pixel(self, point: Point) -> tuple[int, int]:
        """Convert world coordinates to pixel coordinates with the graph's current transform.

        Why: Public form of the world-to-pixel conversion for users of the graph. Not called
        anywhere in the repository.

        What: Forwards to `_world_to_pixel`, which applies the inverse transform of the last build.

        Args:
            point: `Point` in the world frame, in metres.

        Returns:
            row: Pixel row (int), not clamped to the image.
            col: Pixel column (int), not clamped to the image.
        """
        return self._world_to_pixel(point)

    def _pixel_to_world(self, row: float, col: float) -> Point:
        """Convert pixel coordinates to world coordinates with the current transform.

        Why: Applies the current build's transform to one pixel; `_to_world_coordinates` uses it for
        every node.

        What: Calls the module-level `pixel_to_world` with the stored resolution, offsets and
        rotation; the stored y offset already includes the image height.

        Args:
            row: Pixel row, 0 at the top of the image.
            col: Pixel column, 0 at the left of the image.

        Returns:
            point: `Point` with world x and y in metres and z = 0.
        """
        return pixel_to_world(row, col, self._resolution, self._x_offset, self._y_offset, self._cos_rot, self._sin_rot)

    def _world_to_pixel(self, point: Point) -> tuple[int, int]:
        """Convert world coordinates to pixel coordinates with the inverse transform.

        Why: Applies the inverse transform to one world point; `find_route` and `get_node_ids` use
        it to index the collision map and the node map.

        What: Calls the module-level `world_to_pixel` with the stored resolution, offsets and
        rotation.

        Args:
            point: `Point` in the world frame, in metres.

        Returns:
            row: Pixel row (int), not clamped to the image.
            col: Pixel column (int), not clamped to the image.
        """
        return world_to_pixel(point, self._resolution, self._x_offset, self._y_offset, self._cos_rot, self._sin_rot)

    def visualize_graph(
        self,
        output_dir: str = ".",
        output_filename: str = "waypoint_graph.png",
    ) -> None:
        """Create and save a visualization of the graph and original map.

        Why: Writes a debug picture of the last built graph on top of the map. Not called anywhere
        in the repository.

        What: Converts the stored grey map to a colour image, draws every edge as a one-pixel line
        in `edge_color` and every node as a filled dot of radius 2 in `node_color`, and writes the
        image with OpenCV. Raises `RuntimeError` when no graph has been built or the file cannot be
        written.

        Args:
            output_dir: Directory to write the image into.
            output_filename: File name of the image; its extension selects the format.

        Outputs:
            image file: `output_dir/output_filename`: the map with the graph's edges and nodes drawn
                on it.
        """
        if self._graph is None:
            raise RuntimeError("No graph has been built yet")

        self._logger.info("Starting visualization...")

        # Graph visualization using self._original_map
        map_vis = cv2.cvtColor(self._original_map, cv2.COLOR_GRAY2BGR)

        # Draw edges in red
        lines = []
        for src, dst in self._graph.edges():
            src_pixel = self._graph.nodes[src]["pixel"]
            dst_pixel = self._graph.nodes[dst]["pixel"]
            lines.append([[src_pixel[1], src_pixel[0]], [dst_pixel[1], dst_pixel[0]]])
        if lines:
            lines = np.array(lines)
            edge_color = self._config.edge_color.to_tuple()
            cv2.polylines(map_vis, lines, False, edge_color, 1)

        # Draw nodes in blue
        node_radius = 2
        node_color = self._config.node_color.to_tuple()
        for _, pixel in self._graph.nodes(data="pixel"):
            y, x = pixel
            cv2.circle(map_vis, (x, y), node_radius, node_color, -1)

        output_path = os.path.join(output_dir, output_filename)
        if not cv2.imwrite(output_path, map_vis):
            raise RuntimeError(f"Failed to save visualization to {output_path}")

        self._logger.info(f"Saved visualization to {output_path}")

    def get_node_ids(self, points: list[Point]) -> list[Optional[int]]:
        """
        Find the nearest graph node to each query point on the node lookup map.

        Args:
            points: List of Point objects containing x, y, z coordinates in the world frame

        Returns:
            List of node indices (None if no valid path exists)

        Why: Routing needs the graph node that belongs to an arbitrary world position; `find_route`
        calls it for the start and the goal.

        What: Converts each point to a pixel and reads the nearest-node map there, building the map
        first if it is missing. A point outside the image, inside the inflated obstacles, or in free
        space that no node's flood fill reached gives None. Raises `RuntimeError` when no graph has
        been built.

        Args:
            points: List of `Point` objects in the world frame, in metres.

        Returns:
            ids: List with one entry per point: the integer id of the node whose region contains the
                point, or None.
        """
        if self._graph is None:
            raise RuntimeError("No graph has been built yet")

        if self._node_map is None:
            self._build_nearest_node_map(self._graph)

        results = []
        for point in points:
            y, x = self._world_to_pixel(point)
            if not self._is_within_bounds(y, x):
                results.append(None)
                continue
            label = self._node_map[y, x]
            if label < 0:
                results.append(None)
            else:
                results.append(int(label))

        return results

    def _build_nearest_node_map(self, graph: nx.Graph):
        """Build a nearest node map from the graph for quick lookup.

        Why: Precomputes for every free pixel which graph node it belongs to, so that `get_node_ids`
        and `find_route` are a table lookup; every build ends with it.

        What: Creates `self._node_map` with -2 on inflated pixels and -1 elsewhere, writes each
        node's id at its pixel (nodes outside the map or on inflated pixels are skipped) and
        flood-fills outwards through 4-connected free pixels with a numba-compiled breadth-first
        search. Each free pixel ends up with the id of the node whose fill reaches it first, that is
        the node nearest in 4-connected steps through non-inflated pixels, not in a straight line;
        free pixels that no node reaches stay -1.

        Args:
            graph: The final graph, whose nodes have integer ids and a `pixel` attribute.

        Outputs:
            self._node_map (in place): (H, W) int32: node id per pixel, -1 = free but not reached
                from any node, -2 = inflated obstacle.
        """
        import numba

        @numba.njit
        def _flood_fill_numba(node_map, nodes, width):
            """Flood fill the node map with the node ids.

            Why: The flood fill visits every free pixel of the map, which is too slow as a plain
            Python loop, so numba compiles it.

            What: Seeds a queue with the node pixels, labelling each with its node id, then
            processes the queue in order: every 4-neighbour inside the image that still holds -1
            takes the current pixel's label and is appended to the queue. Pixels holding -2 are
            never entered.

            Args:
                node_map: Flat (H * W,) int32 view of the node map, modified in place: -1 =
                    unlabelled free pixel, -2 = inflated obstacle.
                nodes: (K, 2) int32 array of seeds: (node id, flat pixel index) per row.
                width: Image width in pixels, used to convert between a flat index and (row, col).

            Outputs:
                node_map (in place): Every free pixel reachable from a seed holds the id of the seed
                    that reached it first.
            """
            directions = ((-1, 0), (1, 0), (0, -1), (0, 1))
            queue = []
            height = len(node_map) // width

            for i, pixel in nodes:
                if 0 <= pixel < len(node_map):
                    node_map[pixel] = i
                    queue.append(pixel)

            for id in queue:
                current_row = id // width
                current_col = id % width
                for dy, dx in directions:
                    new_row = current_row + dy
                    new_col = current_col + dx
                    if 0 <= new_row < height and 0 <= new_col < width:
                        nid = new_row * width + new_col
                        if node_map[nid] == -1:
                            node_map[nid] = node_map[id]
                            queue.append(nid)

        self._logger.info("Building nearest node map...")

        height, width = self._original_map.shape
        self._node_map = np.full((height, width), -1, dtype=np.int32)
        self._node_map[self._inflated_map.astype(bool)] = -2

        if len(graph) == 0:  # Empty graph
            return

        graph_pixels = np.array(
            [
                (i, y * width + x)
                for i, (y, x) in graph.nodes(data="pixel")
                if self._is_within_bounds(y, x) and not self._inflated_map[y, x]
            ],
            dtype=np.int32,
        )
        if graph_pixels.size == 0:
            return
        node_map = self._node_map.reshape(-1)
        _flood_fill_numba(node_map, graph_pixels, width)

        self._logger.info("Nearest node map built")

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

        Why: The stages take their spacings, margins and thresholds as whole pixels and must never
        get 0.

        What: Rounds the result of `_to_pixels` up to the next integer and returns at least 1. The
        copy in `waypoint_graph_generator.py` truncates instead and can return 0.

        Args:
            meters: A distance in metres.

        Returns:
            pixels: The distance in whole pixels (int), rounded up, never below 1.
        """
        return max(1, int(ceil(self._to_pixels(meters))))
