"""One exploration loop for every policy and both environments.

Each step: sense -> update the graph -> (VLM capture / score / project) ->
the policy ranks the reachable frontier nodes -> plan on the graph -> move.
Everything except the ranking is shared, so policies differ only in where they
choose to go. Goal approach after detection, blacklisting of unreachable
targets and recovery moves are the same for all of them.

Policies implement ``rank(d: Decision) -> np.ndarray`` (candidate indices, best
first). :class:`Recorder` saves every decision with the expert's costs for
imitation learning (and DAgger, whichever policy drives).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from nav_graph import NavGraphConfig, NavigationGraphBuilder
from nav_graph.core.graph_ops import ShortestPathSolver

from .pipeline import VLMFrontierPipeline, policy_node_features
from .rarefied import rarefy
from .scorers import GoalSpec
from .sim2d import FREE, RES, UNKNOWN, line_is_free, plan_best, start_node

FRONTIER = 2


# ──────────────────────────────────────────────────────────────────────────────
#  Graph helpers
# ──────────────────────────────────────────────────────────────────────────────

def edge_index_local(result) -> np.ndarray:
    """(2, E) edges as array indices (the library stores node IDs)."""
    if result.num_edges == 0:
        return np.zeros((2, 0), np.int64)
    ids = result.node_ids.cpu().numpy()
    lut = np.full(int(ids.max()) + 1, -1, np.int64)
    lut[ids] = np.arange(len(ids))
    e = lut[result.edge_index.cpu().numpy()]
    e = e[(e >= 0).all(1)]
    return e.T.copy()


def graph_distances(pos: np.ndarray, ei: np.ndarray, src: int) -> tuple[np.ndarray, np.ndarray]:
    """Shortest path length along graph edges from node ``src`` to every node, and component labels."""
    n = len(pos)
    w = np.linalg.norm(pos[ei[0]] - pos[ei[1]], axis=1) + 1e-6
    adj = csr_matrix((w, (ei[0], ei[1])), shape=(n, n))
    comp = connected_components(adj, directed=False)[1]
    return dijkstra(adj, directed=False, indices=src), comp


# ──────────────────────────────────────────────────────────────────────────────
#  Decisions and policies
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Decision:
    """Everything a policy may look at when choosing the next frontier."""
    step: int
    robot: np.ndarray
    yaw: float
    pos: np.ndarray            # (N, 2)
    types: np.ndarray          # (N,)
    edge_index: np.ndarray     # (2, E) local indices
    feats: torch.Tensor        # (N, F) policy_node_features
    feat_names: list[str]
    layer_scores: np.ndarray   # (N, L) builder score layers (incl. "combined")
    layer_names: list[str]
    cand: np.ndarray           # (N,) bool: nodes the policy may choose
    gdist: np.ndarray          # (N,) graph distance from the robot (inf = unreachable)
    env: Any
    cost: np.ndarray | None = None   # (N,) expert cost when not per node (rarefied graph: per group)

    @property
    def combined(self) -> np.ndarray:
        return self.layer_scores[:, self.layer_names.index("combined")]


def _order(cand: np.ndarray, key: np.ndarray) -> np.ndarray:
    """Candidate indices sorted by ascending key."""
    idx = np.flatnonzero(cand)
    return idx[np.argsort(key[idx], kind="stable")]


class NearestFrontier:
    name, uses_vlm = "nearest", False

    def rank(self, d: Decision) -> np.ndarray:
        return _order(d.cand, d.gdist)


class ScoreFrontier:
    """The library's combined score (+ the ``vlm_goal`` layer when ``uses_vlm``)."""

    def __init__(self, uses_vlm: bool = False):
        self.uses_vlm = uses_vlm
        self.name = "frontier+vlm" if uses_vlm else "frontier"

    def rank(self, d: Decision) -> np.ndarray:
        return _order(d.cand, -d.combined)


def expert_costs(d: Decision) -> np.ndarray:
    """Privileged cost: graph path length to the node + true geodesic distance from it to the goal.
    On the rarefied graph a choice is a whole frontier group: its cost is the best member's."""
    if d.cost is not None:
        return d.cost
    return d.gdist + d.env.geodesic_at(d.pos)


class Expert:
    name, uses_vlm = "expert", False

    def rank(self, d: Decision) -> np.ndarray:
        return _order(d.cand, expert_costs(d))


class EpsilonGreedy:
    """With probability ``eps`` put a random candidate first (wider state coverage for imitation data)."""

    def __init__(self, policy, eps: float, seed: int = 0):
        self.policy, self.eps = policy, eps
        self.name, self.uses_vlm = f"{policy.name}-eps{eps:g}", policy.uses_vlm
        self.rng = np.random.default_rng(seed)

    def rank(self, d: Decision) -> np.ndarray:
        order = self.policy.rank(d)
        if len(order) > 1 and self.rng.random() < self.eps:
            k = self.rng.integers(len(order))
            order = np.concatenate([[order[k]], np.delete(order, k)])
        return order


# ──────────────────────────────────────────────────────────────────────────────
#  Recording decisions (imitation-learning data)
# ──────────────────────────────────────────────────────────────────────────────

class Recorder:
    """Collects decisions of one episode and saves them as one compressed ``.npz``.

    Arrays (D decisions, nodes and edges concatenated, ``*_ptr`` = offsets):
    ``x`` (sumN, F) policy features · ``layers`` (sumN, L) score layers ·
    ``cand`` (sumN,) · ``cost`` (sumN,) expert cost (inf = not a valid choice) ·
    ``edge_index`` (2, sumE) local to each graph · ``node_ptr``, ``edge_ptr`` (D+1,) ·
    ``chosen`` (D,) node the driving policy went for · ``step`` (D,).
    """

    def __init__(self):
        self.rows: list[dict] = []
        self.feat_names: list[str] = []
        self.layer_names: list[str] = []

    def add(self, d: Decision, chosen: int | None) -> None:
        cost = np.where(d.cand, expert_costs(d), np.inf)
        if not np.isfinite(cost).any():
            return
        self.feat_names, self.layer_names = d.feat_names, d.layer_names
        self.rows.append({"x": d.feats.float().cpu().numpy(), "layers": d.layer_scores.astype(np.float32),
                          "cand": d.cand.copy(), "cost": cost.astype(np.float32), "ei": d.edge_index.astype(np.int32),
                          "chosen": -1 if chosen is None else int(chosen), "step": d.step})

    def __len__(self) -> int:
        return len(self.rows)

    def save(self, path: str, meta: dict) -> None:
        if not self.rows:
            return
        n = [len(r["x"]) for r in self.rows]
        e = [r["ei"].shape[1] for r in self.rows]
        np.savez_compressed(
            path,
            x=np.concatenate([r["x"] for r in self.rows]), layers=np.concatenate([r["layers"] for r in self.rows]),
            cand=np.concatenate([r["cand"] for r in self.rows]), cost=np.concatenate([r["cost"] for r in self.rows]),
            edge_index=np.concatenate([r["ei"] for r in self.rows], axis=1),
            node_ptr=np.concatenate([[0], np.cumsum(n)]), edge_ptr=np.concatenate([[0], np.cumsum(e)]),
            chosen=np.array([r["chosen"] for r in self.rows]), step=np.array([r["step"] for r in self.rows]),
            meta=json.dumps({**meta, "feat_names": self.feat_names, "layer_names": self.layer_names}))


# ──────────────────────────────────────────────────────────────────────────────
#  The loop
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class RunConfig:
    steps: int | None = None          # None = the env's default
    step_len: float | None = None
    vlm_weight: float = 2.0
    blacklist_ttl: int = 15
    max_recoveries: int = 5
    safety_distance: float = 0.15
    max_edge_distance: float = 1.5
    graph: str = "full"               # "full": choose among frontier nodes; "rarefied": among frontier groups (G_s)
    extra: dict = field(default_factory=dict)


def _recovery_path(belief, robot, rng, max_d: float = 1.5, n_dirs: int = 16) -> np.ndarray:
    ang = np.linspace(-math.pi, math.pi, n_dirs, endpoint=False) + rng.uniform(0, 2 * math.pi / n_dirs)
    ts = np.arange(RES, max_d, RES)
    px = robot[0] + np.cos(ang)[:, None] * ts
    py = robot[1] + np.sin(ang)[:, None] * ts
    r = np.clip((py / RES).astype(int), 0, belief.shape[0] - 1)
    c = np.clip((px / RES).astype(int), 0, belief.shape[1] - 1)
    free = belief[r, c] == FREE
    run = np.where(free.all(1), len(ts), free.argmin(1))
    best = rng.choice(np.flatnonzero(run == run.max()))
    dd = max(ts[max(run[best] - 1, 0)], RES)
    return np.array([[*robot, 0.0], [robot[0] + dd * math.cos(ang[best]), robot[1] + dd * math.sin(ang[best]), 0.0]])


def run_episode(env, policy, *, scorer=None, cfg: RunConfig | None = None, recorder: Recorder | None = None,
                on_step: Callable[[dict], None] | None = None, seed: int = 0) -> dict:
    """Run one episode; returns metrics. ``scorer`` is required when ``policy.uses_vlm``
    (or when recording, so VLM features are present for every policy)."""
    cfg = cfg or RunConfig()
    steps = cfg.steps or env.default_steps
    step_len = cfg.step_len or env.default_step_len
    rng = np.random.default_rng(seed)
    robot, yaw = env.start.copy(), float(env.start_yaw)
    shortest = float(env.field[int(robot[1] / RES), int(robot[0] / RES)])
    belief = np.full_like(env.gt, UNKNOWN)
    travelled, blacklist, goal_est, recoveries = 0.0, [], None, 0
    traj = [robot.copy()]

    builder = NavigationGraphBuilder(NavGraphConfig(safety_distance=cfg.safety_distance,
                                                    global_max_candidate_edge_distance=cfg.max_edge_distance))
    pipe = None
    if scorer is not None:
        pipe = VLMFrontierPipeline(builder, scorer, GoalSpec(text=env.goal_text),
                                   layer_weight=cfg.vlm_weight if policy.uses_vlm else 0.0, max_workers=4)

    success, step, end, n_dec = False, 0, "max steps", 0
    n_groups, n_gs_nodes, n_full_nodes = [], [], []
    try:
        for step in range(steps):
            views, det = env.sense(belief, robot, yaw, step)
            if det is not None:
                goal_est = det
            result = builder.update(belief, RES, 0.0, 0.0, robot_xy=tuple(robot), robot_yaw=yaw)
            if result.num_nodes == 0:
                end = "empty graph"
                break
            if pipe is not None:
                if pipe.wants_capture(result, tuple(robot), yaw):
                    pipe.submit(views, result)
                pipe.poll(result, belief=belief, resolution=RES, wait_all=True)
                scores, names = builder.compute_layers()
            else:
                scores, names = result.node_scores, result.score_layer_names
            layer_scores = scores.cpu().numpy()
            pos = result.node_positions[:, :2].cpu().numpy().astype(np.float64)
            types = result.node_types.cpu().numpy()
            ei = edge_index_local(result)

            blacklist = [(b, t) for b, t in blacklist if step - t < cfg.blacklist_ttl]
            s_node = start_node(belief, pos, robot)
            if s_node is not None:
                gd, comp = graph_distances(pos, ei, s_node)
                gdist = gd + float(np.linalg.norm(pos[s_node] - robot))
                reachable = np.isfinite(gdist)
            else:
                gdist, reachable = np.full(len(pos), np.inf), np.zeros(len(pos), bool)

            target, path, d = None, None, None
            solver = ShortestPathSolver(result)
            if goal_est is not None:
                u = (robot - goal_est) / max(np.linalg.norm(robot - goal_est), 1e-6)
                approach = goal_est + 0.5 * u
                if np.linalg.norm(robot - goal_est) < 4.0 and line_is_free(belief, robot, approach):
                    path = np.array([[*robot, 0.0], [*approach, 0.0]])
                    target = int(np.argmin(np.linalg.norm(pos - approach, axis=1)))
                order = np.argsort(np.linalg.norm(pos - goal_est, axis=1))
                order = order[reachable[order]]
            else:
                ok = reachable.copy()
                for b, _ in blacklist:
                    ok &= np.linalg.norm(pos - b, axis=1) > 1.0
                cand = ok & (types == FRONTIER)
                if not cand.any():  # no frontier left in reach: any node at least 1 m away
                    cand = ok & (np.linalg.norm(pos - robot, axis=1) > 1.0)
                order = np.zeros(0, np.int64)
                if cand.any():
                    feats, fnames = policy_node_features(result, tuple(robot), pipe)
                    if cfg.graph == "rarefied":
                        rg = rarefy(pos, ei, s_node, cand, belief)
                        sub = rg.nodes
                        gcost = np.full(len(sub), np.inf)
                        for r, m in zip(rg.reps, rg.members):
                            gcost[r] = float(np.min(gdist[m] + env.geodesic_at(pos[m])))
                        c_sub = np.zeros(len(sub), bool)
                        c_sub[rg.reps] = True
                        d = Decision(step, robot.copy(), yaw, pos[sub], types[sub], rg.edge_index, feats[sub], fnames,
                                     layer_scores[sub], list(names), c_sub, gdist[sub], env, cost=gcost)
                        order = sub[np.asarray(policy.rank(d), dtype=np.int64)]
                        n_groups.append(len(rg.reps))
                        n_gs_nodes.append(len(sub))
                    else:
                        sub = None
                        d = Decision(step, robot.copy(), yaw, pos, types, ei, feats, fnames, layer_scores, list(names),
                                     cand, gdist, env)
                        order = np.asarray(policy.rank(d), dtype=np.int64)
                    n_full_nodes.append(len(pos))
                    n_dec += 1
            for idx in order[:10] if path is None else []:
                p = plan_best(solver, belief, pos, robot, int(idx)) if s_node is not None else None
                if p is not None:
                    target, path = int(idx), p
                    break
                blacklist.append((pos[idx].copy(), step))
            if recorder is not None and d is not None:
                chosen = target
                if sub is not None and target is not None:
                    hit = np.flatnonzero(sub == target)
                    chosen = int(hit[0]) if len(hit) else None
                recorder.add(d, chosen)

            if target is None:
                recoveries += 1
                if recoveries > cfg.max_recoveries:
                    end = "no visible start node" if s_node is None else "no reachable target"
                    break
                path = _recovery_path(belief, robot, rng)
            else:
                recoveries = 0

            if on_step is not None:
                on_step({"step": step, "env": env, "belief": belief, "robot": robot, "yaw": yaw, "traj": traj,
                         "result": result, "pos": pos, "types": types, "layer_scores": layer_scores,
                         "layer_names": list(names), "path": path, "target": target, "pipe": pipe,
                         "goal_est": goal_est, "travelled": travelled, "views": views, "policy": policy.name})

            new, moved, reached = env.move(path, step_len)
            if target is not None and (reached or moved < 0.2) and goal_est is None:
                blacklist.append((pos[target].copy(), step))
            if moved > 1e-6:
                yaw = math.atan2(new[1] - robot[1], new[0] - robot[0])
            travelled += moved
            robot = new
            traj.append(robot.copy())
            if env.distance_to_goal(robot) <= 1.0:
                success, end = True, "success"
                break
    finally:
        stats = dict(pipe.stats) if pipe else {}
        if pipe:
            pipe.close()

    spl = float(success) * shortest / max(travelled, shortest) if np.isfinite(shortest) else 0.0
    return {"policy": policy.name, "env": env.name, "seed": env.seed, "goal": env.category, "success": success,
            "spl": spl, "travelled": travelled, "shortest": shortest, "steps": step + 1, "end": end,
            "decisions": n_dec, "vlm_requests": stats.get("requests", 0),
            "vlm_scored_views": stats.get("scored_views", 0), "graph": cfg.graph,
            "mean_full_nodes": float(np.mean(n_full_nodes)) if n_full_nodes else None,
            "mean_gs_nodes": float(np.mean(n_gs_nodes)) if n_gs_nodes else None,
            "mean_groups": float(np.mean(n_groups)) if n_groups else None}


def save_rows(rows: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
