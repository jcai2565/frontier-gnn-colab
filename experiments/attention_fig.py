"""Figure: what the GATv2 student attends to at one decision on the rarefied graph G_s.

Runs one 2-D episode with a GATv2 checkpoint (trained on G_s), records every decision, and draws
the one with the most frontier groups (or ``--step``): the robot's belief map, the full navigation
graph (faint), G_s with each edge's width = the last GATv2 layer's attention (mean over heads, both
directions summed), the candidate groups sized by the policy's probability, the group the
privileged expert would pick, and the goal the policy never sees.

    python experiments/attention_fig.py --ckpt ~/ckpt2/gatv2_gs_r1.pt --seed 100003 --out fig_attention.png
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vlm_frontier.envs import Sim2DEnv  # noqa: E402
from vlm_frontier.gnn import GNNPolicy, build_inputs  # noqa: E402
from vlm_frontier.runner import RunConfig, edge_index_local, expert_costs, run_episode  # noqa: E402
from vlm_frontier.sim2d import FREE, OCC, RES, UNKNOWN  # noqa: E402

SURFACE, INK, INK2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"


class Spy:
    """Wraps a GNNPolicy; keeps each decision and the attention behind it."""

    def __init__(self, pol: GNNPolicy):
        self.pol, self.name, self.uses_vlm, self.log = pol, pol.name, pol.uses_vlm, {}

    def rank(self, d):
        inp, e, ea, _ = build_inputs(d.feats.float().cpu().numpy(), d.layer_scores.astype(np.float32),
                                     d.feat_names, d.layer_names, d.edge_index, d.cand, self.pol.use_vlm)
        with torch.no_grad():
            z, att = self.pol.model(torch.from_numpy(inp), e, ea, return_attention=True)
        self.log[d.step] = {"d": d, "z": z.numpy(), "att": [(a.numpy(), w.numpy()) for a, w in att]}
        return self.pol.rank(d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seed", type=int, default=100003)
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--step", type=int, help="decision step to draw (default: the one with most groups)")
    ap.add_argument("--out", default="fig_attention.png")
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    pol = GNNPolicy.load(os.path.expanduser(args.ckpt))
    assert pol.cfg["arch"] == "gatv2", "attention needs a GATv2 checkpoint"
    spy, env = Spy(pol), Sim2DEnv(args.seed)
    frames = {}

    def on_step(s):
        frames[s["step"]] = {"belief": s["belief"].copy(), "robot": s["robot"].copy(), "traj": np.array(s["traj"]),
                             "pos": s["pos"].copy(), "ei": edge_index_local(s["result"])}

    row = run_episode(env, spy, scorer=env.mock_scorer(args.noise, args.seed), cfg=RunConfig(graph="rarefied"),
                      on_step=on_step, seed=args.seed)
    print({k: row[k] for k in ("success", "spl", "steps", "decisions")})
    steps = sorted(set(spy.log) & set(frames))
    step = args.step if args.step is not None else max(steps, key=lambda s: (int(spy.log[s]["d"].cand.sum()), -s))
    rec, fr = spy.log[step], frames[step]
    d, z = rec["d"], rec["z"]

    # last GATv2 layer, mean over heads. Attention is a softmax over each node's incoming edges, so a
    # node with few neighbours gives each a large weight regardless of content: show it relative to
    # uniform (alpha x in-degree incl. the self-loop; 1 = chance), the stronger direction per edge
    ei_a, alpha = rec["att"][-1]
    a = alpha.mean(1)
    indeg = np.bincount(ei_a[1], minlength=len(d.pos))
    ratio = a * indeg[ei_a[1]]
    keep = ei_a[0] != ei_a[1]
    pair = {}
    for u, v, w in zip(ei_a[0][keep], ei_a[1][keep], ratio[keep]):
        k = (min(u, v), max(u, v))
        pair[k] = max(pair.get(k, 0.0), float(w))
    cand = np.flatnonzero(d.cand)
    p = np.exp(z[cand] - z[cand].max())
    p /= p.sum()
    expert = cand[np.argmin(expert_costs(d)[cand])]

    b = fr["belief"]
    img = np.ones(b.shape + (3,))
    img[b == UNKNOWN] = (0.94, 0.94, 0.93)
    img[b == OCC] = (0.29, 0.29, 0.29)
    H, W = b.shape
    known = np.argwhere(b != UNKNOWN)
    (r0, c0), (r1, c1) = known.min(0), known.max(0)
    fig, ax = plt.subplots(figsize=(7.6, 6.4), facecolor=SURFACE)
    ax.imshow(img, origin="lower", extent=[0, W * RES, 0, H * RES], interpolation="nearest")
    pos, ei = fr["pos"], fr["ei"]
    for u, v in ei.T:
        ax.plot(*pos[[u, v]].T, color="#c9c9c9", lw=0.6, zorder=1)
    ax.scatter(*pos.T, s=4, color="#b5b5b5", zorder=1)
    amax = max(max(pair.values()) if pair else 1.0, 1.0 + 1e-6)
    for (u, v), w in pair.items():
        lw = 0.8 + 7.0 * float(np.clip((w - 1.0) / (amax - 1.0), 0, 1))
        ax.plot(*d.pos[[u, v]].T, color=ORANGE, lw=lw, alpha=0.9, solid_capstyle="round", zorder=2)
    ax.scatter(*d.pos.T, s=14, color=ORANGE, edgecolor=SURFACE, lw=0.8, zorder=3)
    ax.plot(*fr["traj"].T, color=INK2, lw=1.2, ls="--", zorder=2)
    for i, pi in zip(cand, p):
        ax.scatter(*d.pos[i], s=60 + 900 * pi, color=BLUE, alpha=0.85, edgecolor=SURFACE, lw=2, zorder=4)
        ax.annotate(f"{pi:.2f}", d.pos[i], xytext=(9, 7), textcoords="offset points", fontsize=9, color=INK, zorder=6)
    ax.scatter(*d.pos[expert], s=420, facecolor="none", edgecolor=INK, lw=1.6, zorder=5)
    ax.scatter(*fr["robot"], s=90, color=INK, edgecolor=SURFACE, lw=2, zorder=6)
    ax.scatter(*env.goal_xy, s=220, marker="*", color=INK, edgecolor=SURFACE, lw=1, zorder=6)
    m = 1.5
    ax.set_xlim(min(c0 * RES, env.goal_xy[0]) - m, max(c1 * RES, env.goal_xy[0]) + m)
    ax.set_ylim(min(r0 * RES, env.goal_xy[1]) - m, max(r1 * RES, env.goal_xy[1]) + m)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    n_full = len(pos)
    ax.set_title(f"One decision: {n_full} graph nodes → {len(d.pos)} in the rarefied graph, {len(cand)} frontier groups",
                 color=INK, fontsize=11, loc="left", pad=10)
    handles = [Line2D([], [], color="#c9c9c9", lw=1, label="full navigation graph"),
               Line2D([], [], color=ORANGE, lw=4, label="rarefied graph; width = GATv2 attention above chance"),
               Line2D([], [], marker="o", ls="", ms=10, color=BLUE, label="frontier group; size, label = policy prob."),
               Line2D([], [], marker="o", ls="", ms=13, mfc="none", mec=INK, label="group the expert picks"),
               Line2D([], [], marker="o", ls="", ms=8, color=INK, label="robot (dashed: path so far)"),
               Line2D([], [], marker="*", ls="", ms=13, color=INK, label="goal (hidden from the policy)")]
    ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(os.path.expanduser(args.out), dpi=200, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.15)
    print(f"step {step}: {len(cand)} groups, policy picks p={p.max():.2f}, agrees with expert: "
          f"{cand[np.argmax(p)] == expert} -> {args.out}")


if __name__ == "__main__":
    main()
