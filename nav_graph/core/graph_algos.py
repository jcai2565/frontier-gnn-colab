"""GPU graph algorithms on edge lists (torch only): multi-source shortest paths and connected components.

The planners' graph computations - one shortest-path tree per cycle, a K x K distance matrix for the global
TSP, "is this node connected to the robot" - are what TARE runs as C++ loops (A* per pair, BFS). Here they are
data-parallel over the edge list and over the K sources at once.

`sssp`: Bellman-Ford with a frontier. Iteration t relaxes only the out-edges of nodes whose distance changed in
iteration t-1, for all K sources in the same kernels, so the work per iteration is proportional to the frontier
(the BFS layer), not to |E|; the number of iterations is the depth of the shortest-path tree in hops. Distances
are exact (the fixed point is the same as full Bellman-Ford); predecessors are the smallest-index minimal
predecessor, an order-independent reduction, so equal-cost ties resolve identically run after run.
"""
from __future__ import annotations

import torch


class CSR:
    """Out-edge CSR of a directed edge list (both directions of an undirected graph must be given).

    What: Compressed-sparse-row form of a directed edge list: the out-edges of each node are stored
    next to each other, so that `sssp` can fetch the out-edges of a set of nodes by index
    arithmetic. Nodes are dense indices 0..n-1, not the graph's stable node IDs, and an undirected
    graph must give every edge in both directions.
    """

    def __init__(self, src: torch.Tensor, dst: torch.Tensor, w: torch.Tensor, n: int):
        """Why: Builds the structure once per graph so that every later `sssp` or `components` call
        works on edge arrays sorted by source node.

        What: Sorts the edges by source node and stores `src`, `col` (targets, long) and `w`
        (weights, float32) in that order, `rowptr` of length n + 1 with the start of each node's run
        of edges, and `n`. All tensors stay on the device of `src`.

        Args:
            src: (E,) integer tensor: source node index of each directed edge, in 0..n-1.
            dst: (E,) integer tensor: target node index of each directed edge.
            w: (E,) tensor of edge weights (edge lengths in metres in the library's graphs); `sssp`
                assumes they are not negative.
            n: Number of nodes; every index must be below it.
        """
        order = torch.argsort(src)
        self.n = int(n)
        self.col = dst[order].long()
        self.w = w[order].float()
        counts = torch.bincount(src.long(), minlength=n)
        self.rowptr = torch.zeros(n + 1, dtype=torch.long, device=src.device)
        self.rowptr[1:] = torch.cumsum(counts, 0)
        self.src = src[order].long()


def _out_edges(csr: CSR, nodes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(edge indices, owning node index into `nodes`) of every out-edge of `nodes`.

    Why: `sssp` relaxes only the out-edges of the nodes whose distance just changed; this gathers
    those edges for a whole batch of nodes without a Python loop.

    What: Reads each node's run of edges from `rowptr` and expands the runs into one flat list of
    edge positions with `repeat_interleave` and a running offset. A node that appears several times
    in `nodes` (once per source row in `sssp`) contributes its edges once per appearance.

    Args:
        csr: The `CSR` whose `rowptr` is read.
        nodes: (M,) long tensor of node indices on the CSR's device; repeats are allowed.

    Returns:
        edge_indices: (T,) long: positions into `csr.col`, `csr.w` and `csr.src` of every out-edge
            of the listed nodes, grouped by node in the order of `nodes`; empty when they have no
            out-edges.
        owner: (T,) long: for each of those edges, the position in `nodes` of the node it leaves.
    """
    start, end = csr.rowptr[nodes], csr.rowptr[nodes + 1]
    deg = end - start
    tot = int(deg.sum())
    if tot == 0:
        z = torch.zeros(0, dtype=torch.long, device=nodes.device)
        return z, z
    owner = torch.repeat_interleave(torch.arange(len(nodes), device=nodes.device), deg)
    offs = torch.arange(tot, device=nodes.device) - torch.repeat_interleave(torch.cumsum(deg, 0) - deg, deg)
    return start[owner] + offs, owner


@torch.no_grad()
def sssp(csr: CSR, sources: torch.Tensor, max_iter: int | None = None,
         with_parent: bool = True) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Multi-source shortest paths. Returns dist (K, N) float32 (inf unreachable) and parent (K, N) long
    (-1 at the source / unreachable), for K source node indices. Work per iteration is proportional to the
    out-edges of the current frontier (the relaxation is an in-place scatter-min into dist), never to N.

    Why: Shortest-path distances from several source nodes at once: what a planner needs for the
    shortest-path tree from the robot and for the K x K distance matrix of a tour problem. In this
    repository only `benchmarks/graph_ops.py` and `tests/core/test_graph_algos.py` call it; the
    planners use `GraphView.sssp` instead.

    What: Bellman-Ford with a frontier: each round takes the (source, node) pairs whose distance
    dropped in the round before, relaxes only their out-edges with an in-place scatter-min into a
    flat array of K * N distances, and stops when nothing improves or after `max_iter` rounds. With
    `with_parent`, every edge (u, v) with `dist[u] + w == dist[v]` within 1e-4 names u as a possible
    predecessor of v and the smallest u is kept, which makes equal-cost ties repeatable. Sources and
    results use node indices, not node IDs.

    Args:
        csr: `CSR` of the graph, with both directions of every undirected edge.
        sources: (K,) node indices to start from (tensor, list or array); each gets its own row of
            the result.
        max_iter: Upper bound on the number of rounds; `None` or 0 means N, the number of nodes.
            With a smaller value, nodes that need more hops keep a distance that is too large or
            infinite.
        with_parent: False skips the predecessor pass, which builds a (K, E) matrix, and returns
            `None` in its place.

    Returns:
        dist: (K, N) float32 on the CSR's device: path length from source k to node n, `inf` where n
            cannot be reached.
        parent: (K, N) long: the node before n on a shortest path from source k, -1 at the source
            itself and at unreachable nodes; `None` when `with_parent` is False.
    """
    dev = csr.col.device
    sources = torch.as_tensor(sources, dtype=torch.long, device=dev).view(-1)
    K, N = len(sources), csr.n
    dist = torch.full((K * N,), float("inf"), device=dev)
    ar = torch.arange(K, device=dev)
    fk, fn = ar, sources                                   # frontier as (source row, node) pairs
    dist[fk * N + fn] = 0.0
    it, limit = 0, (max_iter or N)
    while it < limit and fn.numel():
        e, owner = _out_edges(csr, fn)
        if e.numel() == 0:
            break
        k_e = fk[owner]
        tgt = k_e * N + csr.col[e]
        cand = dist[k_e * N + fn[owner]] + csr.w[e]
        before = dist[tgt]
        dist.scatter_reduce_(0, tgt, cand, reduce="amin", include_self=True)
        improved = dist[tgt] < before
        if not bool(improved.any()):
            break
        mark = torch.zeros(K * N, dtype=torch.bool, device=dev)     # dedupe without a sort: a K*N byte scan
        mark[tgt[improved]] = True
        nxt = torch.nonzero(mark, as_tuple=True)[0]                 # nodes whose distance dropped: next frontier
        fk, fn = nxt // N, nxt % N
        it += 1
    dist = dist.view(K, N)
    parent = None
    if with_parent:
        # every edge (u -> v) with dist[v] == dist[u] + w is a minimal predecessor; keep the smallest u
        cand = dist[:, csr.src] + csr.w                                  # (K, E)
        tight = torch.isfinite(cand) & ((cand - dist[:, csr.col]).abs() < 1e-4)
        kk, ee = torch.nonzero(tight, as_tuple=True)
        parent = torch.full((K * N,), N, dtype=torch.long, device=dev)
        parent.scatter_reduce_(0, kk * N + csr.col[ee], csr.src[ee], reduce="amin", include_self=True)
        parent = parent.view(K, N)
        parent[parent == N] = -1
        parent[ar, sources] = -1
    return dist, parent


@torch.no_grad()
def components(csr: CSR) -> torch.Tensor:
    """Connected-component label per node (the smallest node index in the component): min-label hooking
    over the edge list plus pointer jumping (label = label[label]) each round, so the number of rounds is
    logarithmic in the component diameter rather than linear.

    Why: Answers for the whole graph at once whether two nodes are connected, for example a node and
    the robot's node: they are when their labels are equal. Called only by `benchmarks/graph_ops.py`
    and `tests/core/test_graph_algos.py`.

    What: Starts with every node labelled by its own index. Each round gives every node the smallest
    label among its own and those of the sources of its incoming edges, then replaces each label by
    the label of that label until nothing changes (pointer jumping), and the loop ends when a round
    changes nothing. With both directions of every edge present, a node's final label is the
    smallest node index of its connected component.

    Args:
        csr: `CSR` holding both directions of every undirected edge; the weights are not used.

    Returns:
        labels: (N,) long on the CSR's device: the smallest node index of each node's component; an
            isolated node keeps its own index.
    """
    dev = csr.col.device
    lab = torch.arange(csr.n, device=dev)
    while True:
        new = lab.clone()
        new.scatter_reduce_(0, csr.col, lab[csr.src], reduce="amin", include_self=True)
        new = torch.minimum(new, lab)
        # pointer jumping: follow labels to their root until stable
        while True:
            jumped = new[new]
            if bool((jumped == new).all()):
                break
            new = jumped
        if bool((new == lab).all()):
            return lab
        lab = new
