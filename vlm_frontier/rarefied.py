"""Rarefied decision graph G_s for one robot: the policy chooses among frontier GROUPS, not raw nodes.

Single-env numpy port of the "groups" mode of ``nav_graph.rl_native.rarefy`` (Cao et al.,
"Deep RL-based large-scale robot exploration", RA-L 2024), which Rohan's batched RL policy acts on:

  1. shortest paths + predecessor tree from the robot's node over the navigation graph;
  2. candidate nodes (reachable frontiers) grouped into connected components of the subgraph they
     induce; one representative per group (its member nearest the robot along the graph); the
     ``max_groups`` nearest groups are kept, and groups farther than ``max_path_hops`` hops dropped;
  3. the tree path to every representative, string-pulled: a waypoint survives only where the
     straight line from the previous kept waypoint breaks (OCCUPIED and UNKNOWN cells block), at
     most ``max_kept`` waypoints per path, the representative always last;
  4. G_s = robot node + kept waypoints + the kept groups' nodes (nearest ``max_frontier``), with
     chain edges along each pulled path and the original edges inside each group.

Differences from the batched version, by design here: the action is a group's representative (the
runner plans to it and re-decides every step) instead of the robot's first G_s neighbour on the path
toward it -- the same choice of *which frontier group to head for*; and there is no fallback for an
empty candidate set because the runner only asks for a decision when candidates exist.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from .sim2d import FREE, RES


@dataclass
class RarefyConfig:
    max_groups: int = 8       # frontier groups kept (= choices offered to the policy)
    max_kept: int = 8         # waypoints kept per string-pulled path (representative last)
    max_frontier: int = 64    # group member nodes kept in G_s, nearest first
    max_path_hops: int = 128  # groups whose tree path is longer are dropped


@dataclass
class Rarefied:
    nodes: np.ndarray          # (M,) full-graph index of each G_s node; nodes[0] = robot's node
    edge_index: np.ndarray     # (2, E) G_s edges, local indices, each undirected edge once
    reps: np.ndarray           # (G,) local index of each kept group's representative, nearest first
    members: list              # G arrays: full-graph indices of every candidate node in that group
    n_groups_total: int        # groups before the max_groups cut


def los_free_many(grid: np.ndarray, a: np.ndarray, bs: np.ndarray) -> np.ndarray:
    """(K,) bool: segment a -> bs[k] crosses only FREE cells (vectorised ``sim2d.line_is_free``)."""
    if len(bs) == 0:
        return np.zeros(0, bool)
    n = max(2, int(np.linalg.norm(bs - a, axis=1).max() / (RES * 0.5)) + 1)
    s = np.linspace(0.0, 1.0, n)[None, :, None]
    pts = a[None, None] * (1 - s) + bs[:, None] * s                              # (K, n, 2)
    c = np.clip((pts[..., 0] / RES).astype(int), 0, grid.shape[1] - 1)
    r = np.clip((pts[..., 1] / RES).astype(int), 0, grid.shape[0] - 1)
    return (grid[r, c] == FREE).all(1)


def _string_pull(path: np.ndarray, pos: np.ndarray, belief: np.ndarray, max_kept: int) -> list[int]:
    """Positions (into ``path``) of the kept waypoints, starting with 0 and ending with the last."""
    last, anchor, kept = len(path) - 1, 0, [0]
    while anchor < last and len(kept) < max_kept:
        later = np.arange(anchor + 1, last + 1)
        vis = los_free_many(belief, pos[path[anchor]], pos[path[later]])
        vis[0] = True                                         # the next vertex is always reachable
        anchor = int(later[np.flatnonzero(vis).max()])
        kept.append(anchor)
    if kept[-1] != last:
        kept.append(last)                                     # the representative always ends the chain
    return kept


def rarefy(pos: np.ndarray, ei: np.ndarray, src: int, cand: np.ndarray, belief: np.ndarray,
           cfg: RarefyConfig | None = None) -> Rarefied:
    """Build G_s. ``pos`` (N, 2) node xy; ``ei`` (2, E) local edges; ``src`` the robot's node;
    ``cand`` (N,) bool nodes the policy may head for; ``belief`` the occupancy belief."""
    cfg = cfg or RarefyConfig()
    n = len(pos)
    if ei.shape[1]:
        w = np.linalg.norm(pos[ei[0]] - pos[ei[1]], axis=1) + 1e-6
        adj = csr_matrix((w, (ei[0], ei[1])), shape=(n, n))
    else:
        adj = csr_matrix((n, n))
    dist, pred = dijkstra(adj, directed=False, indices=src, return_predecessors=True)
    is_f = cand & np.isfinite(dist)

    # 2. groups = components of the candidate-induced subgraph; representative = nearest member
    keep = is_f[ei[0]] & is_f[ei[1]] if ei.shape[1] else np.zeros(0, bool)
    fadj = csr_matrix((np.ones(int(keep.sum())), (ei[0][keep], ei[1][keep])), shape=(n, n))
    lab = connected_components(fadj, directed=False)[1]
    f_idx = np.flatnonzero(is_f)
    f_idx = f_idx[np.argsort(dist[f_idx], kind="stable")]
    _, first = np.unique(lab[f_idx], return_index=True)
    reps_full = f_idx[np.sort(first)]                         # nearest member per group, groups nearest first
    n_total = len(reps_full)

    nodes, chain, kept_groups = [src], [], []
    for rep in reps_full:
        if len(kept_groups) == cfg.max_groups:
            break
        path = [rep]
        while path[-1] != src and len(path) <= cfg.max_path_hops + 1:
            path.append(pred[path[-1]])
        if path[-1] != src:
            continue                                          # too far along the graph: dropped
        path = np.array(path[::-1])
        kept = path[_string_pull(path, pos, belief, cfg.max_kept)]
        chain += list(zip(kept[:-1], kept[1:]))
        nodes += list(kept[1:])
        kept_groups.append((rep, np.flatnonzero(is_f & (lab == lab[rep]))))

    # 4. the kept groups' member nodes (nearest max_frontier) and the original edges among them
    mem = np.concatenate([m for _, m in kept_groups]) if kept_groups else np.zeros(0, np.int64)
    mem = mem[np.argsort(dist[mem], kind="stable")][:cfg.max_frontier]
    in_g = np.zeros(n, bool)
    in_g[mem] = True
    g_e = in_g[ei[0]] & in_g[ei[1]] & (lab[ei[0]] == lab[ei[1]]) if ei.shape[1] else np.zeros(0, bool)
    nodes = list(dict.fromkeys(nodes + list(mem) + [r for r, _ in kept_groups]))   # unique, robot first

    local = np.full(n, -1, np.int64)
    local[np.array(nodes)] = np.arange(len(nodes))
    e = np.array(chain + list(zip(ei[0][g_e], ei[1][g_e])), np.int64).reshape(-1, 2)
    e = local[e]
    e = e[(e >= 0).all(1) & (e[:, 0] != e[:, 1])]
    e = np.unique(np.sort(e, axis=1), axis=0)
    return Rarefied(nodes=np.array(nodes, np.int64), edge_index=e.T.copy(),
                    reps=local[np.array([r for r, _ in kept_groups], np.int64)],
                    members=[m for _, m in kept_groups], n_groups_total=n_total)
