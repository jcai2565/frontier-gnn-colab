#!/usr/bin/env python3
"""Example 9: Closed-loop exploration with a baseline policy and a GNN policy head.

A robot with a simulated 360-degree LiDAR explores a hidden indoor floor plan.
Every step:

  1. **Sense**   — ray-cast the ground-truth map, reveal cells in a belief grid
                   (-1 = unknown, 0 = free, 100 = occupied).
  2. **Build**   — ``NavigationGraphBuilder.update()`` merges the belief grid into
                   the persistent GPU graph, marks frontier nodes and scores every
                   node with the built-in exploration layer.
  3. **Decide**  — a policy picks a target node:
                     * ``score``   : argmax of the built-in "combined" exploration
                                     score over frontier nodes (default baseline)
                     * ``nearest`` : closest frontier by graph distance (classic
                                     frontier exploration)
                     * ``gat``     : an *untrained* GAT policy (torch_geometric)
                                     — shows the GNN observation/action interface;
                                     its choices are random until it is trained.
                   The GAT runs every step regardless of the policy so its output
                   distribution can be visualised next to the baseline.
  4. **Act**     — follow the graph shortest path toward the target for
                   ``--step-len`` metres.

Writes an animated GIF and a final summary PNG.

Run::

    python examples/09_closed_loop_exploration.py
    python examples/09_closed_loop_exploration.py --policy nearest --seed 3
    python examples/09_closed_loop_exploration.py --policy gat --out-dir /tmp/demo
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import time

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from PIL import Image  # noqa: E402

from nav_graph import NavigationGraphBuilder, NavGraphConfig  # noqa: E402
from nav_graph.core.graph_ops import ShortestPathSolver  # noqa: E402
from vlm_frontier.sim2d import (  # noqa: E402  (run from the repo root)
    FREE, OCC, RES, UNKNOWN, components, edge_segments, lidar_scan, make_floor_plan, plan,
    start_node, walk,
)

# ──────────────────────────────────────────────────────────────────────────────
#  GNN policy head (untrained — illustrates the observation / action interface)
# ──────────────────────────────────────────────────────────────────────────────

class GATPolicy(torch.nn.Module):
    """3-layer GAT producing one logit per node; softmax over frontier nodes."""

    IN_DIM = 6

    def __init__(self, hidden: int = 32, heads: int = 4):
        super().__init__()
        from torch_geometric.nn import GATConv
        self.c1 = GATConv(self.IN_DIM, hidden, heads=heads)
        self.c2 = GATConv(hidden * heads, hidden, heads=heads)
        self.c3 = GATConv(hidden * heads, 1, heads=1)

    @staticmethod
    def node_features(result, robot_xy, combined: torch.Tensor) -> torch.Tensor:
        pos = result.node_positions[:, :2]
        rel = (pos - torch.tensor(robot_xy, dtype=pos.dtype, device=pos.device)) / 10.0
        dist = rel.norm(dim=1, keepdim=True)
        is_frontier = (result.node_types == 2).float().unsqueeze(1)
        is_free = (result.node_types == 1).float().unsqueeze(1)
        return torch.cat([rel, dist, is_frontier, is_free, combined.unsqueeze(1)], dim=1)

    def forward(self, x, edge_index):
        x = torch.nn.functional.elu(self.c1(x, edge_index))
        x = torch.nn.functional.elu(self.c2(x, edge_index))
        return self.c3(x, edge_index).squeeze(-1)


# ──────────────────────────────────────────────────────────────────────────────
#  Main loop
# ──────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", choices=["score", "nearest", "gat"], default="score")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--step-len", type=float, default=1.0, help="metres travelled per decision")
    ap.add_argument("--coverage-stop", type=float, default=0.97)
    ap.add_argument("--out-dir", default="demo_outputs")
    ap.add_argument("--dpi", type=int, default=60)
    ap.add_argument("--gif", action="store_true",
                    help="write a GIF even if MP4 is available (GIFs are ~10x larger)")
    args = ap.parse_args()

    logging.disable(logging.CRITICAL)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    gt = make_floor_plan(args.seed)
    H, W = gt.shape
    extent = (0, W * RES, 0, H * RES)
    belief = np.full_like(gt, UNKNOWN)
    gt_free = gt == FREE

    robot = np.array([2.0, 2.0])
    yaw = 0.0
    traj = [robot.copy()]
    travelled = 0.0
    blacklist: list[tuple[np.ndarray, int]] = []  # (position, step added); entries expire
    BLACKLIST_TTL = 15
    history = {"dist": [], "cov": [], "ms": []}

    # Candidate-edge distance must exceed node spacing (~1 m) or the graph fragments;
    # the ROS node uses 1.2 m for the same reason.
    builder = NavigationGraphBuilder(NavGraphConfig(
        safety_distance=0.15,
        global_max_candidate_edge_distance=1.5,
    ))
    gat = GATPolicy().cuda().eval()

    belief_cmap = ListedColormap(["#9e9e9e", "#ffffff", "#212121"])  # unknown, free, occ
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))
    frames: list[Image.Image] = []

    for step in range(args.steps):
        # 1. Sense
        lidar_scan(gt, belief, *robot)

        # 2. Build (GPU)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        result = builder.update(belief, RES, 0.0, 0.0, robot_xy=tuple(robot), robot_yaw=yaw)
        torch.cuda.synchronize()
        update_ms = (time.perf_counter() - t0) * 1000

        cov = float((gt_free & (belief != UNKNOWN)).sum() / gt_free.sum())
        history["dist"].append(travelled)
        history["cov"].append(cov)
        history["ms"].append(update_ms)

        N = result.num_nodes
        if N == 0:  # occasionally happens on the first frame; just re-sense
            print(f"step {step:3d} | empty graph, retrying")
            continue
        pos = result.node_positions[:, :2].cpu().numpy()
        types = result.node_types.cpu().numpy()
        combined = result.get_scores("combined")

        # GNN forward pass (runs regardless of policy, for visualisation)
        data = result.to_pyg()
        with torch.no_grad():
            feats = GATPolicy.node_features(result, tuple(robot), combined)
            logits = gat(feats, data.edge_index)

        # Candidate targets: frontier nodes not near previously reached targets
        blacklist = [(b, t) for b, t in blacklist if step - t < BLACKLIST_TTL]
        # Action mask: only nodes reachable on the graph from where the robot stands
        start = start_node(belief, pos, robot)
        comp = components(result)
        reachable = comp == comp[start] if start is not None else np.zeros(N, bool)
        cand = (types == 2) & reachable
        for b, _ in blacklist:
            cand &= np.linalg.norm(pos - b, axis=1) > 1.0
        if not cand.any():  # fall back to any non-visited node with high score
            cand = reachable.copy()
            for b, _ in blacklist:
                cand &= np.linalg.norm(pos - b, axis=1) > 1.0
            cand &= np.linalg.norm(pos - robot, axis=1) > 1.0
        cand_t = torch.as_tensor(cand, device=logits.device)
        probs = torch.softmax(logits.masked_fill(~cand_t, -1e9), dim=0).cpu().numpy()
        probs[~cand] = 0.0

        # 3. Decide
        solver = ShortestPathSolver(result)
        order: np.ndarray
        if args.policy == "score":
            sc = combined.cpu().numpy().copy()
            sc[~cand] = -np.inf
            order = np.argsort(-sc)
        elif args.policy == "gat":
            order = np.argsort(-probs)
        else:  # nearest by Euclidean, path-checked below
            d = np.linalg.norm(pos - robot, axis=1)
            d[~cand] = np.inf
            order = np.argsort(d)
        order = order[cand[order]]

        target, path = None, None
        for idx in order[:10]:
            p = plan(solver, pos, robot, start, idx)
            if p is not None:
                target, path = idx, p
                break
            blacklist.append((pos[idx].copy(), step))  # unreachable on current graph

        if target is None:
            print(f"  [no plan] graph components={comp.max() + 1}  visible start node={start}  "
                  f"frontiers total={int((types == 2).sum())} reachable={int(((types == 2) & reachable).sum())}")

        done = cov >= args.coverage_stop or target is None

        # ── Render ──────────────────────────────────────────────────────────
        for ax in axes.flat:
            ax.clear()
        segs = edge_segments(result)
        tr = np.array(traj)

        ax = axes[0, 0]
        ax.imshow(np.where(gt == OCC, 2, 1), cmap=belief_cmap, vmin=0, vmax=2, origin="lower", extent=extent)
        ax.imshow(np.where(belief == UNKNOWN, 1.0, np.nan), cmap="Greys", alpha=0.35, vmin=0, vmax=1,
                  origin="lower", extent=extent)
        ax.plot(tr[:, 0], tr[:, 1], "-", color="#1e88e5", lw=2)
        ax.plot(*robot, "o", color="#d81b60", ms=9)
        ax.set_title("Ground truth (shaded = not yet observed) + trajectory")

        ax = axes[0, 1]
        ax.imshow(np.select([belief == UNKNOWN, belief == FREE], [0, 1], 2), cmap=belief_cmap, vmin=0, vmax=2,
                  origin="lower", extent=extent)
        ax.add_collection(LineCollection(segs, colors="#64b5f6", linewidths=0.8))
        free_m = types != 2
        ax.scatter(pos[free_m, 0], pos[free_m, 1], s=8, c="#1565c0", zorder=3)
        fr = types == 2
        sc_np = combined.cpu().numpy()
        s = ax.scatter(pos[fr, 0], pos[fr, 1], s=45, c=sc_np[fr], cmap="plasma", vmin=0, vmax=1,
                       edgecolors="k", linewidths=0.4, zorder=4)
        if path is not None:
            ax.plot(path[:, 0], path[:, 1], "-", color="#e53935", lw=2.2, zorder=5)
            ax.plot(*pos[target], "*", color="#00e676", ms=20, mec="k", zorder=6)
        ax.plot(*robot, "o", color="#d81b60", ms=9, zorder=6)
        ax.set_title(f"Belief map + GPU nav graph  |  {N} nodes, {result.num_edges} edges, "
                     f"{int(fr.sum())} frontiers\nfrontier colour = exploration score;  "
                     f"policy = {args.policy}")

        ax = axes[1, 0]
        ax.imshow(np.select([belief == UNKNOWN, belief == FREE], [0, 1], 2), cmap=belief_cmap, vmin=0, vmax=2,
                  origin="lower", extent=extent, alpha=0.5)
        ax.add_collection(LineCollection(segs, colors="#bdbdbd", linewidths=0.6))
        ax.scatter(pos[:, 0], pos[:, 1], s=6, c="#9e9e9e", zorder=3)
        pm = probs > 0
        ax.scatter(pos[pm, 0], pos[pm, 1], s=20 + 600 * probs[pm] / max(probs.max(), 1e-9), c=probs[pm],
                   cmap="viridis", edgecolors="k", linewidths=0.4, zorder=4)
        ax.plot(*robot, "o", color="#d81b60", ms=9, zorder=6)
        ax.set_title(f"Untrained GAT policy  pi(node | graph)  over candidates\n"
                     f"input x: ({N}, {GATPolicy.IN_DIM}),  edge_index: {tuple(data.edge_index.shape)}")

        ax = axes[1, 1]
        ax.plot(history["dist"], np.array(history["cov"]) * 100, color="#43a047", lw=2)
        ax.set_xlabel("distance travelled (m)")
        ax.set_ylabel("free space observed (%)", color="#43a047")
        ax.set_ylim(0, 100)
        ax.set_xlim(0, max(10.0, travelled * 1.05))
        ax.grid(alpha=0.3)
        ax2 = ax.twinx()
        ax2.plot(history["dist"], history["ms"], color="#fb8c00", lw=1, alpha=0.8)
        ax2.set_ylabel("graph update (ms)", color="#fb8c00")
        ax2.set_ylim(0, max(50, max(history["ms"][1:] or [0]) * 1.1))  # skip JIT warm-up frame
        ax.set_title(f"step {step}   coverage {cov * 100:.1f}%   travelled {travelled:.1f} m   "
                     f"update {update_ms:.1f} ms")

        for a in (axes[0, 0], axes[0, 1], axes[1, 0]):
            a.set_xlim(extent[0], extent[1])
            a.set_ylim(extent[2], extent[3])
            a.set_aspect("equal")
            a.set_xticks([])
            a.set_yticks([])
        if step == 0:
            fig.colorbar(s, ax=axes[0, 1], fraction=0.03, pad=0.01)
        fig.tight_layout()
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        ax2.remove()  # recreated next frame

        print(f"step {step:3d} | nodes {N:4d} | edges {result.num_edges:4d} | frontiers {int(fr.sum()):3d} | "
              f"cov {cov * 100:5.1f}% | dist {travelled:6.1f} m | update {update_ms:6.1f} ms")
        if done:
            break

        # 4. Act — follow the graph path, stopping short of ground-truth walls.
        # A target is retired once reached, or when the path to it is blocked
        # (graph edges can reach into space the robot has not actually seen).
        new, moved, reached = walk(gt, path, args.step_len)
        if reached or moved < 0.2:
            blacklist.append((pos[target].copy(), step))
        if moved > 1e-6:
            yaw = math.atan2(new[1] - robot[1], new[0] - robot[0])
        travelled += moved
        robot = new
        traj.append(robot.copy())

    if not frames:
        print("no frames rendered (graph never built)")
        return
    stem = os.path.join(args.out_dir, f"exploration_{args.policy}_seed{args.seed}")
    frames[-1].save(stem + "_final.png")
    try:
        if args.gif:
            raise ImportError
        import imageio_ffmpeg  # optional: pip install imageio-ffmpeg
        w, h = frames[0].size
        w, h = w - w % 2, h - h % 2  # yuv420p needs even dimensions
        out = stem + ".mp4"
        writer = imageio_ffmpeg.write_frames(out, (w, h), fps=6, quality=7, macro_block_size=1)
        writer.send(None)
        for f in frames:
            writer.send(np.ascontiguousarray(np.asarray(f)[:h, :w]))
        writer.close()
    except ImportError:
        out = stem + ".gif"
        frames[0].save(out, save_all=True, append_images=frames[1:], duration=180, loop=0, optimize=True)
    ms = np.array(history["ms"][1:] or history["ms"])  # frame 0 includes CuPy kernel JIT
    print(f"\nwrote {out} ({len(frames)} frames)")
    print(f"final coverage {history['cov'][-1] * 100:.1f}% after {travelled:.1f} m; "
          f"graph update (excl. warm-up) median {np.median(ms):.1f} ms, p95 {np.percentile(ms, 95):.1f} ms")


if __name__ == "__main__":
    main()
