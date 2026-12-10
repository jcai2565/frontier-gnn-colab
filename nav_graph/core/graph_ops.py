"""Graph operations and algorithms for NavGraphResult.

Standalone functions that operate on NavGraphResult objects. Add new graph
algorithms here — each function takes a NavGraphResult (and optional params)
and returns a result.

NavGraphResult is composed of pointers to the the variables storing the graph on the GPU.

Example — adding a new algorithm::

    def my_custom_algorithm(result: NavGraphResult, ...) -> ...:
        # Access result.node_positions, result.edge_index, etc.
        ...
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
import heapq
from torch_geometric.data import Data

if TYPE_CHECKING:
    from nav_graph.core.graph_result import NavGraphResult


# ═══════════════════════════════════════════════════════════════════════════
#  Conversion functions
# ═══════════════════════════════════════════════════════════════════════════

def to_numpy(result: NavGraphResult) -> dict:
    """Return all fields as numpy arrays (CPU).

    Returns:
        Dict with keys: node_positions, node_ids, node_types, edge_index,
        edge_weights, and optionally frontiers.
        ith index in node_positions, node_ids and node_types corresponds to the same node in the graph.
        jth index in edge_index corresponds to jth index in edge_weights
        jth index in edge_index or edge_index[j] = (node_id_a, node_id_b) where node_id_a and node_id_b correspond to two different node ids which should be present in node_ids.

    Why: Gives CPU-side code (plotting, NetworkX, saving) the graph as NumPy arrays.
    `NavGraphResult.to_numpy()` delegates here; the visualiser's `plot_nav_graph`,
    `examples/01_basic_graph_generation.py`, `examples/06_dijkstra_benchmark.py` and a test use it,
    and `to_dict` builds on it.

    What: Copies the five graph tensors to the CPU and returns them in a dict under the names of the
    result's fields. The key `frontiers` is added only when the result carries raw frontier cells.

    Args:
        result: `NavGraphResult` with tensors on any device.

    Returns:
        data: Dict of NumPy arrays: `node_positions` (N, 3), `node_ids` (N,), `node_types` (N,),
            `edge_index` (E, 2) of node IDs, `edge_weights` (E,), and `frontiers` (F, 2) when
            present.
    """
    out = {
        "node_positions": result.node_positions.cpu().numpy(),
        "node_ids": result.node_ids.cpu().numpy(),
        "node_types": result.node_types.cpu().numpy(),
        "edge_index": result.edge_index.cpu().numpy(),
        "edge_weights": result.edge_weights.cpu().numpy(),
    }
    if result.frontiers is not None:
        out["frontiers"] = result.frontiers.cpu().numpy()
    return out


def to_dict(result: NavGraphResult) -> dict:
    """Serializable dict (lists) for JSON export.

    Why: JSON export of a graph. `NavGraphResult.to_dict()` delegates here;
    `examples/05_incremental_global_graph_generation.py` dumps the result to a JSON file and
    `examples/01_basic_graph_generation.py` prints its keys.

    What: Calls `to_numpy` and converts every array to nested Python lists with `tolist()`.

    Args:
        result: `NavGraphResult` with tensors on any device.

    Returns:
        data: Dict with the same keys as `to_numpy`, each value a (nested) list of Python numbers
            that `json.dump` accepts.
    """
    np_data = to_numpy(result)
    return {k: v.tolist() for k, v in np_data.items()}


def to_adjacency_tensor(result: NavGraphResult) -> torch.Tensor:
    """returns (N, N) float32 dense adjacency matrix depending on the cuda memory left

    Why: Gives the graph as a dense matrix for consumers that want one (the example names GNN
    input). `NavGraphResult.to_adjacency_tensor()` delegates here;
    `examples/01_basic_graph_generation.py` and a test call it.

    What: Allocates an (N, N) float32 zero matrix on the device of `node_positions` and writes each
    edge's weight at `[i, j]` and `[j, i]`, where i and j are the row indices of the two endpoint
    IDs. The fill is a Python loop over the edges through an ID-to-row dict, and an edge with an
    endpoint that is not in `node_ids` is skipped. Above 30,000 nodes the function always raises
    `ValueError`, with a message that depends on the free CUDA memory.

    Args:
        result: `NavGraphResult`; its `edge_index` holds node IDs, which are translated to row
            indices here.

    Returns:
        adjacency: (N, N) float32 tensor on the device of `node_positions`: the edge weight where
            two nodes are connected, 0 elsewhere, including the diagonal.
    """
    n = result.num_nodes
    device = result.node_positions.device

    if n > 30_000:
        dense_bytes = 4 * n * n
        free_bytes, _ = torch.cuda.mem_get_info(device=device)

        if dense_bytes > free_bytes * 0.8:       ## usually need a buffer with other mem-allocations
            raise ValueError(
                f"Dense adjacency matrix {dense_bytes / 1024**3:.2f} GB)"
                f"but only {free_bytes / 1024**3:.2f} GB is free on {device}"
                f"returning a sparse representation"
            )
        else:
            raise ValueError(
                f"Exceeds the maximum number we want to allocate to the GPU"
            )

    adj = torch.zeros(n, n, dtype=torch.float32, device=result.node_positions.device)
    if result.num_edges > 0:
        id_to_idx = {int(nid): i for i, nid in enumerate(result.node_ids.cpu().tolist())}
        # above line might be useless need to check later. Incorrect code 
        src = result.edge_index[:, 0].cpu().tolist()
        tgt = result.edge_index[:, 1].cpu().tolist()
        w = result.edge_weights.cpu().tolist()
        for s, t, weight in zip(src, tgt, w):
            si, ti = id_to_idx.get(s), id_to_idx.get(t)
            if si is not None and ti is not None:
                adj[si, ti] = weight
                adj[ti, si] = weight
    return adj

def build_csr(results: NavGraphResult) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Converts the edge list (E, 2) into CSR -> Compressed Sparse Row.

    Handles non-contiguous node IDs (e.g. [5, 12, 13, 56]) by remapping
    source IDs to contiguous indices [0..N-1] that match the ordering
    of results.node_ids.  This keeps row_ptr compact at shape (N+1,)
    regardless of how sparse the ID space is.

    col_idx stores the original node IDs of neighbors (not remapped), so
    people using the library can work directly with node IDs without an extra lookup.

    Indexing convention:
        col_idx[row_ptr[i] : row_ptr[i+1]]  →  neighbor node IDs of results.node_ids[i]
        weights[row_ptr[i] : row_ptr[i+1]]  →  corresponding edge weights

    example:  node_ids = [5, 12, 13, 56]
    Node 5  (idx 0) → neighbors: [12, 13]
    Node 12 (idx 1) → neighbors: [5, 13, 56]
    Node 13 (idx 2) → neighbors: [5, 12, 56]
    Node 56 (idx 3) → neighbors: [12, 13]

    returns:
    row_ptr:  [0,     2,        5,        8,    10]  ← where each node's neighbors start
            ↑      ↑         ↑         ↑      ↑
            idx0   idx1      idx2      idx3    end
    col_idx:  [12,13, 5,13,56, 5,12,56, 12,13] ← neighbor node IDs (original, not remapped)
    weights:  [w, w,  w, w, w, w, w, w, w, w]  ← corresponding edge weights

    All operations (sort, searchsorted, argsort, scatter_add, cumsum) are
    native torch ops and run entirely on GPU when the input tensors are on CUDA.
    No CPU roundtrip is needed.

    Why: The search functions in this file walk neighbour lists; this turns the result's undirected
    edge list of node IDs into CSR form, one contiguous neighbour slice per node. Its only caller is
    `GPUShortestPathSolver.__init__`.

    What: Duplicates every edge in both directions, translates the source ID of each to the row
    index of that node in `node_ids` (sort plus `searchsorted`) and sorts the directed edges by that
    row. `row_ptr` is a per-row count followed by a cumulative sum, and `col_idx` keeps the
    neighbour as a node ID, not as a row index. With no edges it returns an all-zero `row_ptr` and
    two empty arrays. Hidden assumption: every edge endpoint is present in `node_ids`; an unknown ID
    is mapped to a wrong or out-of-range row without a check.

    Args:
        results: `NavGraphResult`, or any object with `node_ids`, `edge_index`, `edge_weights`,
            `num_nodes` and `num_edges`. The outputs are created on the device of `edge_index`.

    Returns:
        row_ptr: (N + 1,) long tensor: `row_ptr[i]:row_ptr[i+1]` is the slice of `col_idx` and
            `weights` that belongs to the node `node_ids[i]`.
        col_idx: (2E,) long tensor of neighbour node IDs (not row indices), grouped by source row;
            the order inside a row is not defined (unstable sort).
        weights: (2E,) float32 tensor: the edge weight that goes with each `col_idx` entry.
    """
    N = results.num_nodes
    device = results.edge_index.device

    if results.num_edges == 0:
        row_ptr = torch.zeros(N + 1, dtype=torch.long, device=device)
        col_idx = torch.empty(0, dtype=torch.long, device=device)
        weights = torch.empty(0, dtype=torch.float32, device=device)
        return (row_ptr, col_idx, weights)

    edge_ids = results.edge_index                                   # (E, 2)
    edge_weights = results.edge_weights                             # (E,)

    # undirected: duplicate edges in both directions
    edge_ids = torch.cat([edge_ids, edge_ids.flip(1)], dim=0)      # (2E, 2)
    edge_weights = edge_weights.repeat(2)                           # (2E,)

    # remap only src to contiguous indices [0..N-1] for row_ptr.
    # sorted_ids lets us use searchsorted; sort_perm maps sorted position → original position in node_ids.
    # TODO: results.node_ids should be sorted and sort_perm would return 0,1,2,3,4,5, .. N-1
    sorted_ids, sort_perm = results.node_ids.sort()                 # (N,) each
    src_idx = sort_perm[torch.searchsorted(sorted_ids, edge_ids[:, 0])]  # (2E,)
    col_idx = edge_ids[:, 1]                                        # (2E,) original node IDs

    # sort by remapped src so scatter_add builds row_ptr correctly
    order = torch.argsort(src_idx)                                  # (2E,)
    src_idx = src_idx[order]
    col_idx = col_idx[order]
    weights = edge_weights[order]

    row_ptr = torch.zeros(N + 1, dtype=torch.long, device=device)  # (N+1,)
    row_ptr.scatter_add_(0, src_idx + 1, torch.ones_like(src_idx))
    row_ptr.cumsum_(0, out=row_ptr)

    return (row_ptr, col_idx, weights)

def bfs_cpu(results: NavGraphResult, row_ptr: torch.Tensor, col_idx: torch.Tensor, start: int, target: int| None) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run a breadth-first search (BFS) traversal from a starting node over a graph in
    CSR-like format.

    This function expects graph connectivity to be provided via `row_ptr` and `col_idx`
    from build_csr.  row_ptr is indexed by contiguous indices [0..N-1] matching
    results.node_ids, while col_idx contains original node IDs.  Internally this
    function builds an id→idx mapping to translate col_idx entries back to contiguous
    indices for array indexing.

    Args:
        results (NavGraphResult): Graph data containing node_ids for id↔idx mapping.
        row_ptr (torch.Tensor): 1D integer tensor of shape `(num_nodes + 1,)`
            containing row offsets into col_idx.
        col_idx (torch.Tensor): 1D integer tensor containing neighbor node IDs
            (original, not remapped) from build_csr.
        start (int): Node ID of the source node from which BFS begins.
        target(int| None): Node ID of the target node, or None for full BFS.

    Returns:
        distance (torch.Tensor): (N,) long tensor, -1 = unreachable, distances[i] encodes the depth of results.node_ids[i] from start
        prev (torch.Tensor): (N,) long tensor, -1 = no predecessor, prev[i] encodes the prev node ID for results.node_ids[i] in the bfs path from start

    Why: Reference breadth-first search in plain Python on the CSR arrays from `build_csr`: hop
    counts and a predecessor tree from one start node. Nothing in the repository calls it.

    What: Moves the CSR arrays to the CPU, builds an ID-to-row dict and expands the graph level by
    level, reading tensor elements one at a time. Each node gets its hop count and the row of the
    node it was first reached from. With a `target` the function returns as soon as that node is
    reached, so nodes that would be found later stay at -1. A start or target ID that is not in
    `node_ids` raises `KeyError`.

    Args:
        results: `NavGraphResult`; only `node_ids` and `num_nodes` are read.
        row_ptr: (N + 1,) long tensor from `build_csr`.
        col_idx: (2E,) long tensor of neighbour node IDs from `build_csr`.
        start: Node ID (not row index) of the start node.
        target: Node ID of the node at which to stop early, or None for a full search. It has no
            default, so it must always be passed.

    Returns:
        distances: (N,) long CPU tensor aligned with `node_ids`: number of hops from the start, -1 =
            not reached.
        prev: (N,) long CPU tensor: row index (into `node_ids`) of each node's predecessor, -1 for
            the start and for nodes not reached.
    """

    col_idx = col_idx.cpu()
    row_ptr = row_ptr.cpu()
    N = results.num_nodes

    # build id → contiguous index mapping
    node_ids_cpu = results.node_ids.cpu()
    id_to_idx = {}
    for i in range(N):
        id_to_idx[node_ids_cpu[i].item()] = i

    start_idx = id_to_idx[start]
    target_idx = id_to_idx[target] if target is not None else None

    distances = torch.full((N,), -1, dtype=torch.long, device='cpu')
    prev = torch.full((N,), -1, dtype=torch.long, device='cpu')
    distances[start_idx] = 0            # zero bfs depth at the start node
    frontier = [start_idx]
    while frontier:
        next_frontier = []
        for u in frontier:
            current_depth = distances[u].item()
            for idx in range(row_ptr[u].item(), row_ptr[u+1].item()):
                v_id = col_idx[idx].item()          # original node ID from col_idx
                v = id_to_idx[v_id]                  # remap to contiguous index
                if distances[v] == -1:
                    # hasn't been visited before. can prove this is the only case here.
                    distances[v] = current_depth + 1
                    next_frontier.append(v)
                    prev[v] = u
                    if target_idx is not None and v == target_idx:
                        return (distances, prev)
        frontier = next_frontier
    return (distances, prev)

def dijkstra_cpu(results: NavGraphResult, row_ptr: torch.Tensor, col_idx: torch.Tensor, weights: torch.Tensor, start: int, target: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute shortest path using Dijkstra's algorithm on CPU.

    This function finds the shortest path from a start node to a target node
    in a weighted graph using Dijkstra's algorithm, executed on CPU.

    Expects CSR arrays from build_csr where row_ptr is indexed by contiguous
    indices [0..N-1] matching results.node_ids, and col_idx contains original
    node IDs.  Internally builds an id→idx mapping to translate col_idx entries.

    Args:
        results (NavGraphResult): Graph data containing node_ids for id↔idx mapping.
        row_ptr (torch.Tensor): Row pointer array for CSR format.
                               Shape: (num_nodes + 1,). row_ptr[i] indexes into col_idx/weights
                               for the node results.node_ids[i].
        col_idx (torch.Tensor): Neighbor node IDs (original, not remapped) from build_csr.
                               Shape: (2 * num_edges,).
        weights (torch.Tensor): Edge weights corresponding to col_idx entries.
                               Shape: (2 * num_edges,).
        start (int): Node ID of the starting node.
        target (int): Node ID of the target/destination node.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: A tuple containing:
            - distances (torch.Tensor): Shortest distances from start to all nodes. Shape: (num_nodes,).
              distances[i] is the shortest distance to results.node_ids[i].
            - prev (torch.Tensor): Previous contiguous indices for path reconstruction. Shape: (num_nodes,).
              prev[i] is the contiguous index of the predecessor of results.node_ids[i].

    Why: Reference weighted shortest path in plain Python (binary heap) on the CSR arrays from
    `build_csr`. Nothing in the repository calls it.

    What: Dijkstra from `start` with stale heap entries skipped when they are popped. It returns
    when `target` is taken off the heap, so distances are final only for the nodes settled before
    that moment. Neighbour IDs from `col_idx` are translated to rows through a dict; a start or
    target ID that is not in `node_ids` raises `KeyError`, which also rules out None as target.

    Args:
        results: `NavGraphResult`; only `node_ids` and `num_nodes` are read.
        row_ptr: (N + 1,) long tensor from `build_csr`.
        col_idx: (2E,) long tensor of neighbour node IDs from `build_csr`.
        weights: (2E,) float tensor of edge weights from `build_csr`; assumed non-negative, as
            Dijkstra requires.
        start: Node ID (not row index) of the start node.
        target: Node ID of the goal node; required.

    Returns:
        distances: (N,) float32 CPU tensor aligned with `node_ids`: path length from the start, inf
            = not reached. Nodes not settled before the early return hold an upper bound.
        prev: (N,) long CPU tensor: row index of each node's predecessor on that path, -1 = none.
    """
    N = results.num_nodes
    row_ptr = row_ptr.cpu()
    col_idx = col_idx.cpu()
    weights = weights.cpu()

    # build id → contiguous index mapping
    node_ids_cpu = results.node_ids.cpu()
    id_to_idx = {}
    for i in range(N):
        id_to_idx[node_ids_cpu[i].item()] = i

    start_idx = id_to_idx[start]
    target_idx = id_to_idx[target]

    distances = torch.full((N,), float('inf'), dtype=torch.float32, device='cpu')
    prev = torch.full((N,), -1, dtype=torch.long, device='cpu')
    visited = torch.zeros(N, dtype=torch.bool, device='cpu')            # zero indicates no one has visited yet,

    distances[start_idx] = 0.0
    heap = [(0.0, start_idx)]

    while heap:
        d, u = heapq.heappop(heap)          # d is the minimum path length from source to a node u in V \ S, where S is the visited set.
        if visited[u]:
            continue
        visited[u] = True

        if u == target_idx:
            return (distances, prev)

        for idx in range(row_ptr[u].item(), row_ptr[u+1].item()):
            v_id = col_idx[idx].item()          # original node ID from col_idx
            v = id_to_idx[v_id]                  # remap to contiguous index
            w = weights[idx].item()

            new_distance = d + w
            if new_distance < distances[v].item():
                distances[v] = new_distance
                prev[v] = u
                heapq.heappush(heap, (new_distance, v))
    return (distances, prev)


# ═══════════════════════════════════════════════════════════════════════════
#  GPU graph algorithms
# ═══════════════════════════════════════════════════════════════════════════

def _build_id_to_idx(node_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a GPU-resident lookup for converting node IDs to contiguous indices.

    Node IDs are sparse and non-contiguous (e.g. [56, 12, 5, 13]).  Algorithms
    index arrays like `distances[i]` by contiguous position i, not by node ID.
    This helper enables O(log N) lookup of contiguous index for any node ID:

        sorted_ids, sort_perm = _build_id_to_idx(node_ids)
        contiguous_idx = sort_perm[torch.searchsorted(sorted_ids, query_id)]

    Why this works:
        sort_perm[j] = original index in node_ids of the j-th sorted element.
        searchsorted(sorted_ids, q) = sorted position j where sorted_ids[j] == q.
        So sort_perm[searchsorted(sorted_ids, q)] = original index of q in node_ids.

    Example:
        node_ids  = [56, 12,  5, 13]
        sorted_ids= [ 5, 12, 13, 56]
        sort_perm = [ 2,  1,  3,  0]   ← sort_perm[j] = where sorted_ids[j] came from
        lookup(13): searchsorted → 2, sort_perm[2] = 3, node_ids[3] = 13 ✓

    Returns:
        sorted_ids: (N,) sorted node IDs — the sorted sequence for searchsorted.
        sort_perm:  (N,) long — sort_perm[j] is the original index in node_ids
                    of the j-th sorted element.  Index into this with the result
                    of searchsorted to get contiguous indices.

    Why: Node IDs are sparse while the search arrays are indexed by row; `bfs_gpu` and
    `bellman_ford_gpu` need an ID-to-row lookup that stays on the GPU.

    What: Returns `node_ids.sort()`. A row index is then `sort_perm[torch.searchsorted(sorted_ids,
    id)]`, which is correct only for IDs that are present in `node_ids`.

    Args:
        node_ids: (N,) long tensor of node IDs in row order.

    Returns:
        sorted_ids: (N,) tensor of the node IDs in ascending order, the search key for
            `searchsorted`.
        sort_perm: (N,) long tensor: the row index in `node_ids` of each entry of `sorted_ids`.
    """
    return node_ids.sort()


def bfs_gpu(results: NavGraphResult, row_ptr: torch.Tensor, col_idx: torch.Tensor,
            start: int, target: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Level-synchronous BFS executed entirely on GPU using the CSR from build_csr.

    Instead of processing one node at a time, each BFS level processes the
    entire frontier in parallel.  Each iteration:
      1. Gathers all neighbor ranges for frontier nodes via row_ptr.
      2. Collects all neighbor node IDs from col_idx.
      3. Remaps them to contiguous indices and filters already-visited nodes.
      4. Updates distances and predecessors for the new frontier.

    The number of iterations equals the BFS depth (graph diameter in the worst
    case), which is typically small for navigation graphs.  All operations
    (gather, index_select, scatter, masked_select) are native torch ops on CUDA.

    Indexing convention (same as build_csr):
        distances[i] and prev[i] correspond to the node results.node_ids[i].

    Args:
        results (NavGraphResult): Graph data containing node_ids for id↔idx mapping.
        row_ptr (torch.Tensor): (N+1,) row pointer from build_csr, on GPU.
        col_idx (torch.Tensor): (2E,) neighbor node IDs (original) from build_csr, on GPU.
        start (int): Node ID of the source node.
        target (int | None): Node ID of the target, or None for full BFS.

    Returns:
        distances (torch.Tensor): (N,) long tensor on GPU, -1 = unreachable.
            distances[i] is the BFS depth of results.node_ids[i] from start.
        prev (torch.Tensor): (N,) long tensor on GPU, -1 = no predecessor.
            prev[i] is the contiguous index of the predecessor of results.node_ids[i].

    Why: Breadth-first search that handles one whole level per step with tensor operations, so the
    number of Python iterations is the search depth and not the node count. Nothing in the
    repository calls it.

    What: Starting from the start node's row, each iteration gathers the neighbour slices of all
    nodes of the current level from the CSR arrays, translates the neighbour IDs to rows, keeps the
    rows not reached before and removes duplicates with `torch.unique`. The new nodes get the
    current depth and one of their parents in the previous level as predecessor. With a `target` it
    returns after the level in which the target was reached. Start and target IDs are looked up with
    `searchsorted` and are not checked for existence.

    Args:
        results: `NavGraphResult`; only `node_ids` and `num_nodes` are read.
        row_ptr: (N + 1,) long tensor from `build_csr`; its device hosts all work and the outputs.
        col_idx: (2E,) long tensor of neighbour node IDs from `build_csr`, on the same device.
        start: Node ID (not row index) of the start node.
        target: Node ID at which to stop early, or None (the default) for a full search.

    Returns:
        distances: (N,) long tensor on the device of `row_ptr`, aligned with `node_ids`: hops from
            the start, -1 = not reached.
        prev: (N,) long tensor on the same device: row index of each node's predecessor, -1 = none.
    """
    N = results.num_nodes
    device = row_ptr.device

    # id → contiguous index mapping on GPU
    sorted_ids, sort_perm = _build_id_to_idx(results.node_ids)

    start_idx = sort_perm[torch.searchsorted(sorted_ids, torch.tensor(start, device=device))].item()
    target_idx = None
    if target is not None:
        target_idx = sort_perm[torch.searchsorted(sorted_ids, torch.tensor(target, device=device))].item()

    distances = torch.full((N,), -1, dtype=torch.long, device=device)
    prev = torch.full((N,), -1, dtype=torch.long, device=device)
    distances[start_idx] = 0

    # frontier is a 1D tensor of contiguous indices of active nodes
    frontier = torch.tensor([start_idx], dtype=torch.long, device=device)
    depth = 0

    while frontier.numel() > 0:
        depth += 1

        # gather row_ptr start/end for each frontier node
        rp_start = row_ptr[frontier]                        # (F,)
        rp_end = row_ptr[frontier + 1]                      # (F,)
        degrees = rp_end - rp_start                         # (F,)

        total_neighbors = degrees.sum().item()
        if total_neighbors == 0:
            break

        # build flat index into col_idx for all neighbors of all frontier nodes
        # offsets[i] = cumulative sum of degrees before frontier node i
        offsets = torch.zeros(frontier.numel() + 1, dtype=torch.long, device=device)
        offsets[1:] = degrees.cumsum(0)

        # for each frontier node, generate indices [rp_start[i], rp_start[i]+1, ..., rp_end[i]-1]
        neighbor_flat_idx = torch.arange(total_neighbors, dtype=torch.long, device=device)
        # which frontier node does each flat position belong to?
        node_of = torch.searchsorted(offsets[1:], neighbor_flat_idx, right=True)  # (total_neighbors,)
        # actual col_idx position = rp_start[node_of] + (flat_pos - offsets[node_of])
        col_positions = rp_start[node_of] + (neighbor_flat_idx - offsets[node_of])

        # gather neighbor IDs and remap to contiguous indices
        neighbor_ids = col_idx[col_positions]                               # (total_neighbors,) original node IDs
        neighbor_idx = sort_perm[torch.searchsorted(sorted_ids, neighbor_ids)]  # (total_neighbors,) contiguous indices

        # which frontier node is the parent of each neighbor?
        parent_idx = frontier[node_of]                                      # (total_neighbors,)

        # filter to unvisited neighbors only
        unvisited_mask = distances[neighbor_idx] == -1
        new_idx = neighbor_idx[unvisited_mask]
        new_parents = parent_idx[unvisited_mask]

        if new_idx.numel() == 0:
            break

        # deduplicate: if a node is reached by multiple parents in the same level,
        # keep only the first occurrence (any parent is valid for BFS)
        unique_idx, inverse = torch.unique(new_idx, return_inverse=True)
        # pick the first parent for each unique node
        first_parent = torch.full((unique_idx.numel(),), -1, dtype=torch.long, device=device)
        # scatter in reverse order so the first occurrence wins (last write in reversed order)
        rev_order = torch.arange(new_parents.numel() - 1, -1, -1, device=device)
        first_parent.scatter_(0, inverse[rev_order], new_parents[rev_order])

        distances[unique_idx] = depth
        prev[unique_idx] = first_parent

        # check early termination
        if target_idx is not None and distances[target_idx].item() != -1:
            return (distances, prev)

        frontier = unique_idx

    return (distances, prev)


def bellman_ford_gpu(results: NavGraphResult, row_ptr: torch.Tensor, col_idx: torch.Tensor,
                     weights: torch.Tensor, start: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Single-source shortest path via Bellman-Ford relaxation on GPU.

    This is the GPU-friendly alternative to Dijkstra.  Instead of a sequential
    priority queue, it relaxes ALL edges in parallel each iteration using
    scatter_reduce('min').  Converges when no distance improves in an iteration.

    Worst case is O(V) iterations, but on navigation graphs with bounded-range
    edge weights it typically converges in iterations close to the graph diameter.

    Algorithm per iteration:
        for all edges (u → v) with weight w, in parallel:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                prev[v] = u

    All operations run on GPU via torch: gather, add, scatter_reduce.
    No CPU roundtrip until the final result.

    Indexing convention (same as build_csr):
        distances[i] and prev[i] correspond to the node results.node_ids[i].

    Args:
        results (NavGraphResult): Graph data containing node_ids for id↔idx mapping.
        row_ptr (torch.Tensor): (N+1,) row pointer from build_csr, on GPU.
        col_idx (torch.Tensor): (2E,) neighbor node IDs (original) from build_csr, on GPU.
        weights (torch.Tensor): (2E,) edge weights from build_csr, on GPU.
        start (int): Node ID of the source node.

    Returns:
        distances (torch.Tensor): (N,) float32 on GPU, inf = unreachable.
            distances[i] is the shortest distance to results.node_ids[i] from start.
        prev (torch.Tensor): (N,) long on GPU, -1 = no predecessor.
            prev[i] is the contiguous index of the predecessor of results.node_ids[i].

    Why: Single-source shortest paths with tensor operations in place of a priority queue; it is the
    search behind `GPUShortestPathSolver.shortest_path`, its only caller.

    What: Expands the CSR arrays once into flat lists of source rows and destination rows. Each
    round takes the edges whose source improved in the previous round, proposes `distance[source] +
    weight` and keeps the minimum per destination with `scatter_reduce_` (`amin`); destinations that
    improved get the proposing source as predecessor and form the next active set. It stops when
    nothing improves, after at most N - 1 rounds, and always computes the whole tree: there is no
    target and no early exit.

    Args:
        results: Object with `node_ids` and `num_nodes`: a `NavGraphResult` or a `_NavGraphShim`.
        row_ptr: (N + 1,) long tensor from `build_csr`; its device hosts all work and the outputs.
        col_idx: (2E,) long tensor of neighbour node IDs from `build_csr`, on the same device.
        weights: (2E,) float32 tensor of edge weights from `build_csr`; assumed non-negative.
        start: Node ID (not row index) of the source node; not checked for existence.

    Returns:
        distances: (N,) float32 tensor aligned with `node_ids`: shortest path length from the start,
            inf = unreachable.
        prev: (N,) long tensor: row index of each node's predecessor on a shortest path, -1 for the
            start and for unreachable nodes.
    """
    N = results.num_nodes
    device = row_ptr.device

    sorted_ids, sort_perm = _build_id_to_idx(results.node_ids)

    start_idx = sort_perm[torch.searchsorted(sorted_ids, torch.tensor(start, device=device))].item()

    # expand CSR into flat edge lists: src_all[k] → dst_all[k] with weight weights_all[k]
    # src_all: for each node i, repeat i for (row_ptr[i+1] - row_ptr[i]) times
    counts_all = row_ptr[1:] - row_ptr[:-1]                                # (N,)
    src_all = torch.repeat_interleave(torch.arange(N, device=device), counts_all)  # (2E,)
    dst_all = sort_perm[torch.searchsorted(sorted_ids, col_idx)]           # (2E,) remap col_idx to contiguous
    weights_all = weights                                                   # (2E,)

    distances = torch.full((N,), float('inf'), dtype=torch.float32, device=device)
    prev = torch.full((N,), -1, dtype=torch.long, device=device)
    distances[start_idx] = 0.0

    # active set: only relax edges from nodes whose distance changed last iteration
    active = torch.zeros(N, dtype=torch.bool, device=device)
    active[start_idx] = True

    for _ in range(N - 1):
        # select edges whose source is in the active set
        active_edge_mask = active[src_all]                                  # (2E,)
        if not active_edge_mask.any():
            break

        src = src_all[active_edge_mask]
        dst = dst_all[active_edge_mask]
        w = weights_all[active_edge_mask]

        # propose new distances for active edges only
        proposals = distances[src] + w                                      # (A,)

        # find the minimum proposal for each destination node
        new_dist = distances.clone()
        new_dist.scatter_reduce_(0, dst, proposals, reduce='amin', include_self=True)

        # identify which nodes actually improved
        improved = new_dist < distances
        if not improved.any():
            break

        # update predecessors for improved nodes:
        # find which edge gave the winning proposal for each improved destination
        is_winner = improved[dst] & (proposals == new_dist[dst])            # (A,)
        prev[dst[is_winner]] = src[is_winner]

        distances[improved] = new_dist[improved]

        # next iteration: only relax from nodes that improved this round
        active = improved

    return (distances, prev)


def astar_cpu(results: NavGraphResult, row_ptr: torch.Tensor, col_idx: torch.Tensor,
              weights: torch.Tensor, start: int, target: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    A* shortest path on CPU, using Euclidean distance as the heuristic.

    A* is Dijkstra with a heuristic that guides the search toward the target,
    reducing the number of nodes expanded.  The priority queue is ordered by
    f(n) = g(n) + h(n), where g(n) is the distance from start to n and h(n)
    is the Euclidean distance from n to target.

    The Euclidean heuristic is admissible (never overestimates) since edge
    weights are Euclidean distances, so A* is guaranteed to find the optimal
    path.

    This runs on CPU because A* relies on a sequential priority queue which
    does not parallelize well on GPU for general sparse graphs.  For navigation
    graphs of typical size (thousands of nodes) CPU A* with a good heuristic
    will outperform GPU alternatives due to fewer node expansions.

    Expects CSR from build_csr.  Uses results.node_positions for the heuristic.

    Indexing convention (same as build_csr):
        distances[i] and prev[i] correspond to the node results.node_ids[i].

    Args:
        results (NavGraphResult): Graph data with node_ids and node_positions.
        row_ptr (torch.Tensor): (N+1,) row pointer from build_csr.
        col_idx (torch.Tensor): (2E,) neighbor node IDs (original) from build_csr.
        weights (torch.Tensor): (2E,) edge weights from build_csr.
        start (int): Node ID of the source node.
        target (int): Node ID of the target node.

    Returns:
        distances (torch.Tensor): (N,) float32 on CPU, inf = unreachable.
            distances[i] is the shortest distance to results.node_ids[i] from start.
        prev (torch.Tensor): (N,) long on CPU, -1 = no predecessor.
            prev[i] is the contiguous index of the predecessor of results.node_ids[i].

    Why: Goal-directed shortest path between two nodes on the CPU: the straight-line distance to the
    target steers the search so that fewer nodes are expanded than with Dijkstra. Nothing in the
    repository calls it.

    What: Copies the CSR arrays, node IDs and positions to NumPy, precomputes for every node the 3-D
    Euclidean distance to the target as heuristic and runs A* with a binary heap ordered by path
    length plus heuristic. It returns when the target is taken off the heap or when the heap runs
    empty. A start or target ID that is not in `node_ids` raises `KeyError`.

    Args:
        results: `NavGraphResult`; `node_ids`, `node_positions` ((N, 3), metres) and `num_nodes` are
            read.
        row_ptr: (N + 1,) long tensor from `build_csr`.
        col_idx: (2E,) long tensor of neighbour node IDs from `build_csr`.
        weights: (2E,) tensor of edge weights from `build_csr`; see the note for the condition they
            must meet.
        start: Node ID (not row index) of the start node.
        target: Node ID of the goal node; required.

    Returns:
        distances: (N,) float32 CPU tensor aligned with `node_ids`: path length from the start.
            Final for the target and the other expanded nodes, an upper bound or inf for the rest.
        prev: (N,) int64 CPU tensor: row index of each node's predecessor, -1 = none.
    """
    N = results.num_nodes

    # move everything to numpy for fast scalar access in the inner loop
    row_ptr_np = row_ptr.cpu().numpy()
    col_idx_np = col_idx.cpu().numpy()
    weights_np = weights.cpu().numpy().astype(np.float64)
    positions_np = results.node_positions.cpu().numpy()                     # (N, 3)

    # build id → contiguous index mapping
    node_ids_np = results.node_ids.cpu().numpy()
    id_to_idx = {}
    for i in range(N):
        id_to_idx[int(node_ids_np[i])] = i

    start_idx = id_to_idx[start]
    target_idx = id_to_idx[target]

    # precompute heuristic: euclidean distance from each node to target
    target_pos = positions_np[target_idx]                                   # (3,)
    diff = positions_np - target_pos                                        # (N, 3)
    h = np.sqrt((diff * diff).sum(axis=1))                                  # (N,)

    dist = np.full(N, np.inf, dtype=np.float64)
    prev = np.full(N, -1, dtype=np.int64)
    visited = np.zeros(N, dtype=np.bool_)

    dist[start_idx] = 0.0
    # heap entries: (f_score, g_score, node_idx)
    # f = g + h.  We include g separately to avoid re-reading from the dist array.
    heap = [(h[start_idx], 0.0, start_idx)]

    while heap:
        f, g, u = heapq.heappop(heap)
        if visited[u]:
            continue
        visited[u] = True

        if u == target_idx:
            return (torch.from_numpy(dist.astype(np.float32)), torch.from_numpy(prev))

        for idx in range(row_ptr_np[u], row_ptr_np[u + 1]):
            v_id = int(col_idx_np[idx])
            v = id_to_idx[v_id]
            w = weights_np[idx]

            new_g = g + w
            if new_g < dist[v]:
                dist[v] = new_g
                prev[v] = u
                heapq.heappush(heap, (new_g + h[v], new_g, v))

    return (torch.from_numpy(dist.astype(np.float32)), torch.from_numpy(prev))


def to_pyg(result: NavGraphResult):
    """Convert to a PyTorch Geometric Data object (requires torch_geometric).

    Why: Hands the graph to PyTorch Geometric models. `NavGraphResult.to_pyg()` delegates here and
    `examples/04_rl_observation.py` calls it.

    What: Translates the endpoint IDs of every edge to row indices through a dict, in Python on the
    CPU, and builds a (2, 2E) `edge_index` that lists each undirected edge in both directions, with
    the weights repeated to match. The `Data` object carries the node positions as `x`, the weights
    as a (2E, 1) `edge_attr` and the node types as `node_type`. An edge endpoint that is not in
    `node_ids` raises `KeyError`.

    Args:
        result: `NavGraphResult`; the new tensors are created on the device of `node_positions`.

    Returns:
        data: `torch_geometric.data.Data` with `x` (N, 3), `edge_index` (2, 2E) of long row indices,
            `edge_attr` (2E, 1) and `node_type` (N,). `x` and `node_type` are the result's own
            tensors, not copies.
    """

    id_to_idx = {int(nid): i for i, nid in enumerate(result.node_ids.cpu().tolist())}
    if result.num_edges > 0:
        src = [id_to_idx[int(s)] for s in result.edge_index[:, 0].cpu().tolist()]
        tgt = [id_to_idx[int(t)] for t in result.edge_index[:, 1].cpu().tolist()]
        ei = torch.tensor([src + tgt, tgt + src], dtype=torch.long, device=result.node_positions.device)
        ew = torch.cat([result.edge_weights, result.edge_weights])
    else:
        ei = torch.empty((2, 0), dtype=torch.long, device=result.node_positions.device)
        ew = torch.empty((0,), dtype=torch.float32, device=result.node_positions.device)

    return Data(
        x=result.node_positions,
        edge_index=ei,
        edge_attr=ew.unsqueeze(-1),
        node_type=result.node_types,
    )


# ═══════════════════════════════════════════════════════════════════════════
#  Graph algorithms
# ═══════════════════════════════════════════════════════════════════════════

def reconstruct_path(
    predecessors: torch.Tensor,
    source_idx: int,
    target_idx: int,
) -> list[int]:
    """Reconstruct shortest path from Dijkstra predecessor tensor.

    Args:
        predecessors: (N,) int64 predecessor tensor from dijkstra_cpu.
        source_idx: Source node index.
        target_idx: Target node index.

    Returns:
        List of node indices from source to target, or empty list if
        no path exists.

    Why: Turns the predecessor array of one of the search functions into the ordered list of nodes
    on the path. Its only caller is `examples/06_dijkstra_benchmark.py`, which cannot run at present
    (see the file notes).

    What: Walks `predecessors` back from the target to the source, collecting row indices, and
    reverses the list. It returns an empty list when the target has no predecessor and is not the
    source, when the walk meets -1 or when it revisits an index, which guards against a cyclic
    array. With source equal to target it returns that single index.

    Args:
        predecessors: (N,) long tensor of predecessor row indices, -1 = none: the `prev` output of
            the search functions here. CPU or GPU; each step reads one element with `.item()`.
        source_idx: Row index (not node ID) of the first node of the path.
        target_idx: Row index (not node ID) of the last node of the path.

    Returns:
        path: List of row indices from source to target, both included; empty when there is no path.
    """
    if predecessors[target_idx].item() == -1 and target_idx != source_idx:
        return []

    path = [target_idx]
    current = target_idx
    visited = set()
    while current != source_idx:
        visited.add(current)
        prev = int(predecessors[current].item())
        if prev == -1 or prev in visited:
            return []
        path.append(prev)
        current = prev
    path.reverse()
    return path

# ═══════════════════════════════════════════════════════════════════════════
#  GPU shortest-path solver
# ═══════════════════════════════════════════════════════════════════════════

class GPUShortestPathSolver:
    """GPU-accelerated shortest-path queries on a NavGraphResult.

    Builds a CSR representation once from a NavGraphResult (via build_csr),
    caches it, and answers point-to-point shortest-path queries using
    Bellman-Ford on GPU.  Intended to be rebuilt each time the graph changes
    (i.e. once per costmap update) — see the design note in build_csr.

    All intermediate computation stays on GPU.  The returned path is a
    world-frame (P, 3) tensor on the same device as the input graph.

    Usage::

        solver = GPUShortestPathSolver(result)
        path_xyz = solver.shortest_path(start_x, start_y, goal_x, goal_y)
        # path_xyz is (P, 3) float32 on GPU — world-frame [x, y, z] waypoints

    For BFS or A* queries, use the standalone bfs_gpu / astar_cpu functions
    with the CSR exposed via solver.csr.

    What: Point-to-point shortest-path queries on one `NavGraphResult` on the GPU: the constructor
    builds the CSR arrays (`build_csr`) and an ID lookup once, and `shortest_path` snaps two world
    xy positions to their nearest nodes, runs `bellman_ford_gpu` and returns the node positions
    along the path. It keeps references to the result's tensors, so it has to be rebuilt whenever
    the graph changes. Nothing in the repository creates one, and its constructor depends on
    `build_csr`, which is suspected to fail (see there).
    """

    def __init__(self, result: NavGraphResult):
        """Why: Prepares everything a query needs once per graph, so that repeated `shortest_path`
        calls on the same result do not rebuild the CSR arrays.

        What: Sets all cached fields to None and returns at once for a result with no nodes or no
        edges, which leaves the solver not `ready`. Otherwise it keeps references to the result's
        position and ID tensors, builds the CSR arrays with `build_csr` and stores the sorted IDs
        with their permutation for ID-to-row lookups.

        Args:
            result: `NavGraphResult` to query. Its tensors are referenced, not copied, so the solver
                is valid only while the graph is unchanged.
        """
        self._positions = None          # (N, 3) GPU tensor
        self._node_ids = None           # (N,)   GPU tensor
        self._row_ptr = None
        self._col_idx = None
        self._weights = None
        self._sorted_ids = None         # (N,) for searchsorted lookups
        self._sort_perm = None          # (N,) maps sorted position → original index

        if result.num_nodes == 0 or result.num_edges == 0:
            return

        self._positions = result.node_positions                             # (N, 3)
        self._node_ids = result.node_ids                                    # (N,)
        self._row_ptr, self._col_idx, self._weights = build_csr(result)
        self._sorted_ids, self._sort_perm = result.node_ids.sort()

    @property
    def ready(self) -> bool:
        """True if the solver has a valid graph to query.

        Why: Tells callers, and `csr` and `shortest_path` in this class, whether the solver holds a
        graph or was built from an empty one.

        What: True when the CSR row pointer exists, which is the case only for a result with at
        least one node and one edge.

        Returns:
            ready: bool: True when queries can use the graph, False when `shortest_path` falls back
                to a straight line.
        """
        return self._row_ptr is not None

    @property
    def csr(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """The cached CSR tuple (row_ptr, col_idx, weights), or None if not ready.

        Why: Exposes the cached CSR arrays so that the standalone search functions (`bfs_gpu`,
        `astar_cpu` and the others) can run on the same graph without building them again. Nothing
        in the repository reads it.

        What: Returns the three arrays from `build_csr`, or None when the solver is not `ready`.

        Returns:
            csr: Tuple `(row_ptr, col_idx, weights)` as described under `build_csr`, or None.
        """
        if not self.ready:
            return None
        return (self._row_ptr, self._col_idx, self._weights)

    def _snap_to_nearest(self, x: float, y: float) -> int:
        """Find the node ID closest to a world-frame (x, y) position.

        Computes squared Euclidean distance in the xy-plane to all nodes and
        returns the node ID of the nearest one.  Runs on GPU via vectorized torch.

        Args:
            x: World-frame x coordinate.
            y: World-frame y coordinate.

        Returns:
            Node ID (int) of the nearest graph node.

        Why: Queries are given as world positions while the search works on nodes; `shortest_path`
        uses this to pick the start node and the goal node.

        What: Computes the squared xy distance from the point to every node on the GPU and returns
        the ID of the closest one. Any node qualifies, whatever its type, and there is no distance
        limit.

        Args:
            x: World-frame x of the query point, metres.
            y: World-frame y of the query point, metres.

        Returns:
            node_id: ID (int, not row index) of the node nearest to the point in xy.
        """
        xy = self._positions[:, :2]                                         # (N, 2)
        query = torch.tensor([[x, y]], dtype=xy.dtype, device=xy.device)    # (1, 2)
        sq_dist = ((xy - query) ** 2).sum(dim=1)                            # (N,)
        nearest_idx = sq_dist.argmin().item()
        return int(self._node_ids[nearest_idx].item())

    def _id_to_idx(self, node_id: int) -> int:
        """Convert a node ID to its contiguous index in node_ids.

        Why: The predecessor array is indexed by row while `_snap_to_nearest` returns a node ID;
        `shortest_path` converts with this.

        What: Looks the ID up in the sorted ID list with `searchsorted` and maps the position back
        through the sort permutation. The result is correct only for IDs that are present in the
        graph.

        Args:
            node_id: Node ID to convert.

        Returns:
            index: Row index (int) of that node in `node_ids`.
        """
        device = self._sorted_ids.device
        return self._sort_perm[
            torch.searchsorted(self._sorted_ids, torch.tensor(node_id, device=device))
        ].item()

    def reconstruct_path_gpu(self, prev: torch.Tensor, source_idx: int,
                             target_idx: int) -> torch.Tensor:
        """Retrace the shortest path from predecessors, returning world-frame positions.

        Walks the prev tensor from target back to source to recover the sequence
        of contiguous indices, then gathers the corresponding (x, y, z) positions.

        Unlike reconstruct_path (which returns a list of indices), this returns
        the actual world-frame coordinates as a GPU tensor ready for downstream use.

        Args:
            prev (torch.Tensor): (N,) predecessor tensor from bellman_ford_gpu / bfs_gpu.
                prev[i] is the contiguous index of the predecessor of node_ids[i],
                or -1 if no predecessor.
            source_idx (int): Contiguous index of the source node.
            target_idx (int): Contiguous index of the target node.

        Returns:
            (P, 3) float32 tensor on the same device as self._positions.
            World-frame [x, y, z] waypoints from source to target (inclusive).
            Empty (0, 3) tensor if no path exists.

        Why: Turns the predecessor array of `bellman_ford_gpu` into waypoints a caller can follow;
        called by `shortest_path`.

        What: Walks `prev` back from the target row to the source row in a Python loop that reads
        one element from the GPU per step, reverses the list of rows and gathers the node positions.
        It returns an empty (0, 3) tensor when the target has no predecessor and is not the source,
        when the walk meets -1 or when it revisits a row.

        Args:
            prev: (N,) long tensor of predecessor row indices, -1 = none, from `bellman_ford_gpu` or
                `bfs_gpu`.
            source_idx: Row index (not node ID) of the start node.
            target_idx: Row index (not node ID) of the goal node.

        Returns:
            path: (P, 3) float32 tensor of node positions (world xyz, metres) from source to target,
                both included, on the graph's device; (0, 3) when there is no path.
        """
        device = prev.device

        if prev[target_idx].item() == -1 and target_idx != source_idx:
            return torch.empty((0, 3), dtype=torch.float32, device=device)

        # walk backwards from target to source — path length bounded by N
        path_indices = [target_idx]
        current = target_idx
        visited = set()
        while current != source_idx:
            visited.add(current)
            p = int(prev[current].item())
            if p == -1 or p in visited:
                return torch.empty((0, 3), dtype=torch.float32, device=device)
            path_indices.append(p)
            current = p

        path_indices.reverse()
        idx_tensor = torch.tensor(path_indices, dtype=torch.long, device=device)
        return self._positions[idx_tensor]                                  # (P, 3)

    def shortest_path(
        self,
        start_x: float,
        start_y: float,
        goal_x: float,
        goal_y: float,
    ) -> torch.Tensor:
        """Find the shortest path between two world-frame (x, y) positions.

        Snaps start/goal to the nearest graph nodes, runs Bellman-Ford on GPU,
        and returns the path as world-frame coordinates.  The returned path
        includes the snapped start and goal nodes (not the raw query points).

        Args:
            start_x, start_y: Start position in world frame.
            goal_x, goal_y: Goal position in world frame.

        Returns:
            (P, 3) float32 tensor on GPU — [x, y, z] waypoints from start to goal.
            Falls back to a straight-line 2-point path if no graph or no path exists.

        Why: The query the class exists for: a route over the graph between two world positions,
        computed on the GPU.

        What: Snaps start and goal to their nearest nodes in xy, runs `bellman_ford_gpu` from the
        start node over the cached CSR arrays (with a `_NavGraphShim` in place of the result) and
        returns the node positions along the path. The raw query points are not part of a path that
        was found. It returns the two-point straight line from start to goal at z = 0 when the
        solver is not `ready`, when both points snap to the same node or when the goal node is
        unreachable.

        Args:
            start_x: World-frame x of the start position, metres.
            start_y: World-frame y of the start position, metres.
            goal_x: World-frame x of the goal position, metres.
            goal_y: World-frame y of the goal position, metres.

        Returns:
            path: (P, 3) float32 tensor of world xyz waypoints from the snapped start node to the
                snapped goal node, on the graph's device; or the (2, 3) straight-line fallback,
                which is on the CPU when the solver is not ready.
        """
        device = self._positions.device if self.ready else 'cpu'
        straight_line = torch.tensor(
            [[start_x, start_y, 0.0], [goal_x, goal_y, 0.0]],
            dtype=torch.float32, device=device,
        )

        if not self.ready:
            return straight_line

        start_id = self._snap_to_nearest(start_x, start_y)
        goal_id = self._snap_to_nearest(goal_x, goal_y)

        start_idx = self._id_to_idx(start_id)
        goal_idx = self._id_to_idx(goal_id)

        if start_idx == goal_idx:
            return straight_line

        distances, prev = bellman_ford_gpu(
            # bellman_ford_gpu expects a NavGraphResult for the id remapping.
            # we build a lightweight shim that exposes what it needs.
            _NavGraphShim(self._node_ids, self._positions),
            self._row_ptr, self._col_idx, self._weights,
            start=start_id,
        )

        # check if target is reachable
        if distances[goal_idx].item() == float('inf'):
            return straight_line

        return self.reconstruct_path_gpu(prev, start_idx, goal_idx)


class _NavGraphShim:
    """Minimal shim exposing node_ids and num_nodes for the GPU algorithms.

    The GPU graph algorithms (bellman_ford_gpu, bfs_gpu) only need node_ids
    and num_nodes from the NavGraphResult.  This avoids requiring the full
    dataclass when calling from GPUShortestPathSolver, which already holds
    the tensors it needs.

    What: Stand-in for a `NavGraphResult` that carries only `node_ids`, `node_positions` and
    `num_nodes`. `GPUShortestPathSolver.shortest_path` passes one to `bellman_ford_gpu`, which reads
    only `node_ids` and `num_nodes`, so the solver does not have to keep the full result object.
    """
    __slots__ = ('node_ids', 'node_positions', 'num_nodes')

    def __init__(self, node_ids: torch.Tensor, node_positions: torch.Tensor):
        """Why: Builds the small stand-in that `GPUShortestPathSolver.shortest_path` passes to
        `bellman_ford_gpu` in place of a full `NavGraphResult`.

        What: Stores the two tensors and sets `num_nodes` to the length of `node_ids`.

        Args:
            node_ids: (N,) long tensor of node IDs in row order.
            node_positions: (N, 3) float tensor of node positions; stored, but `bellman_ford_gpu`
                does not read it.
        """
        self.node_ids = node_ids
        self.node_positions = node_positions
        self.num_nodes = node_ids.shape[0]


# ═══════════════════════════════════════════════════════════════════════════
#  scipy-based shortest path solver (CPU)
# ═══════════════════════════════════════════════════════════════════════════

class ShortestPathSolver:
    """Fast shortest-path queries on a NavGraphResult using scipy's C-compiled Dijkstra.

    Builds a scipy CSR matrix once from a NavGraphResult, then answers
    point-to-point shortest-path queries efficiently. Intended to be rebuilt
    each time the graph changes (i.e. once per costmap update).

    Usage::

        solver = ShortestPathSolver(result)
        path_xy = solver.shortest_path(sx, sy, gx, gy)

    What: CPU counterpart of `GPUShortestPathSolver`, exported from the `nav_graph` package: the
    constructor copies the graph to NumPy and builds a symmetric SciPy CSR matrix, and
    `shortest_path` snaps two world xy positions to nodes and runs
    `scipy.sparse.csgraph.shortest_path`. It is a snapshot of the graph at construction time and has
    to be rebuilt after the graph changes. Nothing in the repository creates one.
    """

    def __init__(self, result: NavGraphResult):
        """Why: Builds the SciPy graph once, so that several `shortest_path` queries on the same result
        share it.

        What: Leaves the solver not `ready` for a result with no nodes or no edges. Otherwise it
        copies IDs, positions, edges and weights to NumPy, translates the edge endpoint IDs to row
        indices through a dense lookup array of length largest ID + 1, drops edges with an endpoint
        that is not a current node and stores a symmetric (N, N) float64 `csr_matrix` that holds
        every edge in both directions.

        Args:
            result: `NavGraphResult` to query. It is copied to the CPU, so later changes of the
                graph are not seen.
        """
        from scipy.sparse import csr_matrix

        self._positions = None   # (N, 3) numpy — full [x, y, z]
        self._csr = None

        if result.num_nodes == 0 or result.num_edges == 0:
            return

        node_ids = result.node_ids.cpu().numpy()
        positions = result.node_positions.cpu().numpy()  # (N, 3)
        edges = result.edge_index.cpu().numpy()      # (E, 2) node IDs
        weights = result.edge_weights.cpu().numpy()   # (E,)

        N = len(node_ids)

        # Map node IDs -> contiguous indices [0..N-1]
        id_to_idx = np.full(int(node_ids.max()) + 1, -1, dtype=np.int32)
        id_to_idx[node_ids] = np.arange(N, dtype=np.int32)

        src = id_to_idx[edges[:, 0]]
        tgt = id_to_idx[edges[:, 1]]

        valid = (src >= 0) & (tgt >= 0)
        src, tgt, w = src[valid], tgt[valid], weights[valid]

        # Undirected: both directions
        row = np.concatenate([src, tgt])
        col = np.concatenate([tgt, src])
        data = np.concatenate([w, w]).astype(np.float64)

        self._csr = csr_matrix((data, (row, col)), shape=(N, N))
        self._positions = positions

    @property
    def ready(self) -> bool:
        """True if the solver has a valid graph to query.

        Why: Tells callers and `shortest_path` whether a graph was loaded.

        What: True when both the CSR matrix and the position array exist, which is the case only for
        a result with at least one node and one edge.

        Returns:
            ready: bool: False means `shortest_path` returns the straight-line fallback.
        """
        return self._csr is not None and self._positions is not None

    def shortest_path(
        self,
        start_x: float,
        start_y: float,
        goal_x: float,
        goal_y: float,
    ) -> np.ndarray:
        """Find the shortest path between two world-frame positions.

        Snaps start/goal to the nearest graph nodes (by x, y proximity),
        runs scipy's C-compiled Dijkstra, and returns the path as
        world-frame coordinates including Z values.

        Args:
            start_x, start_y: Start position in world frame.
            goal_x, goal_y: Goal position in world frame.

        Returns:
            (P, 3) numpy array of [x, y, z] waypoints from start to goal.
            Z values come from the graph node positions (0 for costmap
            mode, real elevation for elevation map mode).
            Falls back to a straight line (z=0) if no graph or no path.

        Why: A route between two world positions over the graph, computed on the CPU and returned as
        NumPy waypoints.

        What: Snaps start and goal to their nearest nodes in xy and runs
        `scipy.sparse.csgraph.shortest_path` from the start node (undirected, SciPy's default
        method, all destinations), then walks the predecessor array back from the goal node. The
        result is the raw start point, the positions of the nodes on the path and the raw goal
        point; the two raw points take the z of their snapped nodes. It returns the two-point
        straight line at z = 0 when the solver is not `ready`, when both points snap to the same
        node or when the goal is unreachable.

        Args:
            start_x: World-frame x of the start position, metres.
            start_y: World-frame y of the start position, metres.
            goal_x: World-frame x of the goal position, metres.
            goal_y: World-frame y of the goal position, metres.

        Returns:
            path: (P + 2, 3) NumPy array of world xyz waypoints, P being the number of nodes on the
                path; or the (2, 3) straight-line fallback.
        """
        straight_line = np.array([[start_x, start_y, 0.0], [goal_x, goal_y, 0.0]])

        if not self.ready:
            return straight_line

        from scipy.sparse.csgraph import shortest_path as sp

        positions = self._positions  # (N, 3)

        # Snap to nearest node by x, y distance (ignore z for snapping)
        start_idx = int(np.argmin((positions[:, 0] - start_x) ** 2 + (positions[:, 1] - start_y) ** 2))
        goal_idx = int(np.argmin((positions[:, 0] - goal_x) ** 2 + (positions[:, 1] - goal_y) ** 2))

        if start_idx == goal_idx:
            return straight_line

        dist_matrix, predecessors = sp(
            self._csr,
            directed=False,
            indices=start_idx,
            return_predecessors=True,
        )

        if dist_matrix[goal_idx] == np.inf:
            return straight_line

        # Reconstruct path from predecessors
        path_indices = []
        cur = goal_idx
        while cur != start_idx and cur >= 0:
            path_indices.append(cur)
            cur = int(predecessors[cur])
        path_indices.append(start_idx)
        path_indices.reverse()

        path_positions = positions[path_indices]  # (P, 3)
        start_z = positions[start_idx, 2]
        goal_z = positions[goal_idx, 2]
        return np.vstack([[start_x, start_y, start_z], path_positions, [goal_x, goal_y, goal_z]])
