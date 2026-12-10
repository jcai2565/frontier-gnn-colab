"""GPU-accelerated frontier detection using CuPy CUDA kernels.

Frontiers are cells at the boundary between known-free and unknown space.
Two kernels are provided:
  - Occupancy grid mode (int8: -1=unknown, 0=free, 100=occupied)
  - Traversability mode (float32: -1=unknown, [0.5,1]=free, 0=occupied)
"""

from __future__ import annotations

import math
from typing import Tuple

import cupy as cp
import numpy as np

from nav_graph.core.config import FrontierConfig


# ═══════════════════════════════════════════════════════════════════════════
#  CUDA Kernels
# ═══════════════════════════════════════════════════════════════════════════

# CUDA C source of `identify_frontiers`, the kernel behind `detect_from_occupancy_grid`, one thread
# per cell of an int8 grid. An unknown cell whose window passes the free, unknown and occupied
# neighbour counts gets its cell-centre world xy appended to the output list; every free cell is
# written as 255 into the cost map.
_FRONTIER_KERNEL_OCC = r'''
extern "C" __global__
void identify_frontiers(
    const signed char* matrix,
    double* valid_local_frontiers_pose,
    int* frontier_count,
    int rows, int cols,
    signed char unknown_value,
    signed char free_value,
    int min_free_neighbours,
    int min_unknown_neighbours,
    int max_occupied_neighbours,
    double origin_x,
    double origin_y,
    double resolution,
    short* cost_matrix,
    int kernel_size
){
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= cols || row >= rows) return;

    int idx = row * cols + col;
    if (matrix[idx] == unknown_value) {
        int free_count = 0;
        int unknown_count = 0;
        for (int dr = -kernel_size; dr <= kernel_size; dr++) {
            for (int dc = -kernel_size; dc <= kernel_size; dc++) {
                if (dr == 0 && dc == 0) continue;
                int nr = row + dr;
                int nc = col + dc;
                if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                    int n_idx = nr * cols + nc;
                    if (matrix[n_idx] == free_value) free_count++;
                    else if (matrix[n_idx] == unknown_value) unknown_count++;
                }
            }
        }
        int occupied = (2 * kernel_size + 1) * (2 * kernel_size + 1) - 1 - free_count - unknown_count;
        if (free_count >= min_free_neighbours && unknown_count >= min_unknown_neighbours && occupied <= max_occupied_neighbours) {
            int pos = atomicAdd(frontier_count, 1);
            int output_idx = pos * 2;
            valid_local_frontiers_pose[output_idx]     = origin_x + ((double)col + 0.5) * resolution;
            valid_local_frontiers_pose[output_idx + 1] = origin_y + ((double)row + 0.5) * resolution;
        }
    }
    if (matrix[idx] == free_value) {
        cost_matrix[idx] = 255;
    }
}
'''

# CUDA C source of `identify_frontiers_traversability`, the kernel behind the unused
# `detect_from_traversability`: the same test on a float grid where -1 is unknown and a value from
# 0.5 to 1 is free, with the origin taken as the grid centre and x, y decreasing as column and row
# increase.
_FRONTIER_KERNEL_TRAVERSABILITY = r'''
extern "C" __global__
void identify_frontiers_traversability(
    const float* matrix,
    float* valid_local_frontiers_pose,
    int* frontier_count,
    int rows, int cols,
    float unknown_value,
    float min_free_value,
    float max_free_value,
    int min_free_neighbours,
    int min_unknown_neighbours,
    int max_occupied_neighbours,
    double origin_x,
    double origin_y,
    double resolution,
    short* cost_matrix,
    int kernel_size
){
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= cols || row >= rows) return;

    int idx = row * cols + col;
    if (matrix[idx] == unknown_value) {
        int free_count = 0;
        int unknown_count = 0;
        for (int dr = -kernel_size; dr <= kernel_size; dr++) {
            for (int dc = -kernel_size; dc <= kernel_size; dc++) {
                if (dr == 0 && dc == 0) continue;
                int nr = row + dr;
                int nc = col + dc;
                if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                    int n_idx = nr * cols + nc;
                    if (matrix[n_idx] >= min_free_value && matrix[n_idx] <= max_free_value) free_count++;
                    else if (matrix[n_idx] == unknown_value) unknown_count++;
                }
            }
        }
        int occupied = (2 * kernel_size + 1) * (2 * kernel_size + 1) - 1 - free_count - unknown_count;
        if (free_count >= min_free_neighbours && unknown_count >= min_unknown_neighbours && occupied <= max_occupied_neighbours) {
            int pos = atomicAdd(frontier_count, 1);
            int output_idx = pos * 2;
            valid_local_frontiers_pose[output_idx]     = origin_x - ((double)(col - cols/2) + 0.5) * resolution;
            valid_local_frontiers_pose[output_idx + 1] = origin_y - ((double)(row - rows/2) + 0.5) * resolution;
        }
    }
    if (matrix[idx] >= min_free_value && matrix[idx] <= max_free_value) {
        cost_matrix[idx] = 255;
    }
}
'''

# Compile once on import
_kernel_occ = cp.RawKernel(_FRONTIER_KERNEL_OCC, 'identify_frontiers')
_kernel_trav = cp.RawKernel(_FRONTIER_KERNEL_TRAVERSABILITY, 'identify_frontiers_traversability')


class FrontierDetector:
    """Stateless GPU frontier detector.

    Usage::

        detector = FrontierDetector()
        frontiers, cost = detector.detect_from_occupancy_grid(grid, height, width, origin_x, origin_y, resolution)

    What: Wrapper around the two frontier kernels plus a NumPy clustering step. It keeps a
    `FrontierConfig` and the two neighbour-count thresholds derived from it; it holds no map between
    calls.
    """

    def __init__(self, config: FrontierConfig | None = None):
        """Why: Turns the window fractions of `FrontierConfig` into the whole neighbour counts the
        kernel compares against.

        What: Stores `config` (a default `FrontierConfig` when None) and computes `_min_free` and
        `_min_unknown` as the fraction times the (2k+1)^2 - 1 neighbours of the window, rounded
        down, at least 1; with the defaults (k = 5, fractions 0.15) both are 18 of 120 neighbours.
        The counts are fixed here: changing the fractions on the config later has no effect, while
        `kernel_size` and `max_occupied_neighbours` are read again at every call.

        Args:
            config: `FrontierConfig`; only its six detector fields are read by this class. `None`
                uses the defaults.
        """
        self.config = config or FrontierConfig()
        ks = self.config.kernel_size
        window_area = (2 * ks + 1) ** 2 - 1
        self._min_free = max(1, int(self.config.min_free_fraction * window_area))
        self._min_unknown = max(1, int(self.config.min_unknown_fraction * window_area))

    def detect_from_occupancy_grid(
        self,
        data: np.ndarray,
        height: int,
        width: int,
        origin_x: float,
        origin_y: float,
        resolution: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Detect frontiers from a ROS-style occupancy grid.

        Args:
            data: (H, W) int8 array — -1=unknown, 0=free, 100=occupied.
            [increasing column -> increasing x coordinate, increasing row -> increasing y coordinate]
            height, width: Grid dimensions.
            origin_x, origin_y: World-frame origin of the grid.
            resolution: Meters per cell.

        Returns:
            frontiers: (F, 2) float64 world [x, y] positions.
            cost_map: (H, W) int16 — 255=free, 0=other (input to local graph generator).

        Why: The frontier search of every `NavigationGraphBuilder.update`, and in the same call the
        source of the free-cell map the local graph generator works on.

        What: Copies the grid to the GPU and runs `identify_frontiers` with one thread per cell. A
        cell is a frontier when it is unknown and its window of half-width `kernel_size` holds at
        least `_min_free` free neighbours, at least `_min_unknown` unknown neighbours and at most
        `max_occupied_neighbours` others, where positions outside the grid count as others. Each
        frontier is reported at its cell centre, `origin + (index + 0.5) * resolution`; the order of
        the rows changes from run to run because the threads append concurrently. Both outputs are
        copied back to NumPy.

        Args:
            data: (H, W) occupancy grid, -1 unknown, 0 free, 100 occupied, row along +y and column
                along +x. A NumPy array or a CUDA tensor (anything `cp.asarray` accepts); converted
                to int8.
            height: Number of rows H of `data`.
            width: Number of columns W of `data`.
            origin_x: World x in metres of the outer corner of cell [0, 0], the grid's minimum x.
            origin_y: World y in metres of the same corner, the grid's minimum y.
            resolution: Cell size in metres.

        Returns:
            frontiers: (F, 2) float64 NumPy array: world [x, y] in metres of the centre of every
                frontier cell, in no fixed order.
            cost_map: (H, W) int16 NumPy array in the layout of `data`: 255 where the cell is free,
                0 elsewhere (unknown and occupied alike).
        """
        data_cp = cp.asarray(data, dtype=cp.int8)
        cost_cp = cp.zeros((height, width), dtype=cp.int16)
        frontier_poses = cp.zeros((height * width * 2,), dtype=cp.float64)
        valid_count = cp.zeros(1, dtype=cp.int32)

        threads = (8, 8)
        blocks = (math.ceil(width / 8), math.ceil(height / 8))

        _kernel_occ(
            blocks, threads,
            (data_cp, frontier_poses, valid_count, height, width,
             cp.int8(-1), cp.int8(0),
             self._min_free, self._min_unknown,
             self.config.max_occupied_neighbours,
             origin_x, origin_y, resolution,
             cost_cp, self.config.kernel_size),
        )
        cp.cuda.Stream.null.synchronize()

        count = int(valid_count[0].item())
        frontiers = cp.asnumpy(frontier_poses[:count * 2].reshape((-1, 2)))
        cost = cp.asnumpy(cost_cp)
        return frontiers, cost

    def detect_from_traversability(
        self,
        data: np.ndarray,
        height: int,
        width: int,
        origin_x: float,
        origin_y: float,
        resolution: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Detect frontiers from a traversability grid.

        Args:
            data: (H, W) float32 — NaN=unknown, 0=occupied, [0.5,1]=free.
            height, width: Grid dimensions.
            origin_x, origin_y: World-frame center of the grid.
            resolution: Meters per cell.

        Returns:
            frontiers: (F, 2) float32 world [x, y] positions.
            cost_map: (H, W) int16 — 255=free, 0=other.

        Why: Older entry point that finds frontiers directly on a traversability map with the origin
        at the map centre. Not called anywhere in the repository: `NavigationGraphBuilder.update`
        converts traversability to an occupancy grid and calls `detect_from_occupancy_grid`.

        What: Replaces NaN by -1, mirrors the columns, overwrites a fixed border of 10 cells with -1
        (unknown) and runs `identify_frontiers_traversability`: the same neighbour test, with free
        meaning a value from 0.5 to 1. Positions are computed with the origin as the grid centre and
        with x and y decreasing as the column and row of the mirrored array increase.

        Args:
            data: (H, W) float32 NumPy traversability map: NaN unknown, 0 occupied, 0.5 to 1 free.
            height: Number of rows H of `data`.
            width: Number of columns W of `data`.
            origin_x: World x in metres of the centre of the grid.
            origin_y: World y in metres of the centre of the grid.
            resolution: Cell size in metres.

        Returns:
            frontiers: (F, 2) float32 NumPy array: world [x, y] in metres of the frontier cells, in
                no fixed order.
            cost_map: (H, W) int16 NumPy array, 255 where the cell is free and 0 elsewhere,
                including the 10-cell border; it is in the layout the kernel worked on (see the
                note), not necessarily that of `data`.
        """
        data_clean = np.nan_to_num(data, nan=-1.0)
        data_cp = cp.fliplr(cp.asarray(data_clean, dtype=cp.float32))

        # Zero out border
        border = 10
        data_cp[:border, :] = -1.0
        data_cp[-border:, :] = -1.0
        data_cp[:, :border] = -1.0
        data_cp[:, -border:] = -1.0

        cost_cp = cp.zeros((height, width), dtype=cp.int16)
        frontier_poses = cp.zeros((height * width * 2,), dtype=cp.float32)
        valid_count = cp.zeros(1, dtype=cp.int32)

        threads = (8, 8)
        blocks = (math.ceil(width / 8), math.ceil(height / 8))

        _kernel_trav(
            blocks, threads,
            (data_cp, frontier_poses, valid_count, height, width,
             cp.float32(-1.0), cp.float32(0.5), cp.float32(1.0),
             self._min_free, self._min_unknown,
             self.config.max_occupied_neighbours,
             origin_x, origin_y, resolution,
             cost_cp, self.config.kernel_size),
        )
        cp.cuda.Stream.null.synchronize()

        count = int(valid_count[0].item())
        frontiers = cp.asnumpy(frontier_poses[:count * 2].reshape((-1, 2)))
        cost = cp.asnumpy(cost_cp)
        return frontiers, cost

    def cluster_frontiers(self, frontiers: np.ndarray) -> np.ndarray:
        """Grid-bin clustering of raw frontiers.

        Returns:
            centroids: (C, 2) float64 — cluster centroids that pass the minimum-size filter.

        Why: Reduces the many raw frontier cells of a frame to a few representative points before
        `NavigationGraphBuilder` snaps them onto graph nodes.

        What: Assigns every point to the world-aligned square bin of side
        `minimum_distance_between_frontiers` it falls in, drops the bins with fewer than
        `minimum_points_in_cluster` points and returns the mean position of each remaining bin. Runs
        in NumPy on the CPU. A frontier that straddles a bin border gives two centroids, which can
        lie closer together than the bin size.

        Args:
            frontiers: (F, 2) NumPy array of world [x, y] in metres, as returned by
                `detect_from_occupancy_grid`.

        Returns:
            centroids: (C, 2) float64 NumPy array: the mean xy of the points of each kept bin,
                ordered by bin key. Shape (0, 2) when there is no input or no bin is large enough.
        """
        if frontiers.shape[0] == 0:
            return np.empty((0, 2), dtype=np.float64)

        min_dist = self.config.minimum_distance_between_frontiers
        inv_res = 1.0 / min_dist
        cell_idx = np.floor(frontiers * inv_res).astype(np.int64)
        keys = cell_idx[:, 0] + cell_idx[:, 1] * 1_000_000_007

        unique_keys, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
        valid = counts >= self.config.minimum_points_in_cluster

        if not valid.any():
            return np.empty((0, 2), dtype=np.float64)

        valid_idx = np.where(valid)[0]
        sums = np.zeros((len(unique_keys), 2), dtype=np.float64)
        np.add.at(sums, inverse, frontiers)
        centroids = sums[valid_idx] / counts[valid_idx, None]
        return centroids
