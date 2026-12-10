"""The blog's three explanatory figures: an episode GIF, one message-passing step, and the training loop.

    python scripts/cs224w/blog_animations.py --episodes ~/blog_episodes --seed 100089 \
        --bundle ~/colab_bundle --out docs/cs224w/figures

fig0_featured.png         featured image: full graph + G_s on a partly explored floor plan (16:9, no text)
fig9_episode.gif          GNN student vs nearest frontier on one floor plan (record_episodes.py output)
fig10_message_passing.png one GATv2 layer on a real G_s: hop rings + real attention weights into one node
fig11_training_loop.png   expert data -> student -> DAgger loop (schematic)
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

SURFACE, INK, INK2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
RES, UNKNOWN, FREE, OCC = 0.05, -1, 0, 100
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "font.size": 10,
                     "text.color": INK, "axes.labelcolor": INK2})


# ── shared map drawing ────────────────────────────────────────────────────────────────────────────

def map_rgb(belief, gt=None):
    img = np.ones(belief.shape + (3,))
    img[belief == UNKNOWN] = (0.94, 0.94, 0.93)
    if gt is not None:                                    # the hidden floor plan, faintly, where still unknown
        img[(belief == UNKNOWN) & (gt == OCC)] = (0.84, 0.84, 0.83)
    img[belief == OCC] = (0.29, 0.29, 0.29)
    return img


def frontier_cells(b):
    unk = b == UNKNOWN
    nb = np.zeros_like(unk)
    nb[1:] |= unk[:-1]; nb[:-1] |= unk[1:]; nb[:, 1:] |= unk[:, :-1]; nb[:, :-1] |= unk[:, 1:]
    return (b == FREE) & nb


def bare(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def ragged(z, key, i):
    p = z[key + "_ptr"]
    return z[key][p[i]:p[i + 1]]


# ── fig9: the episode GIF ─────────────────────────────────────────────────────────────────────────

def episode_gif(ep_dir, seed, out, fps=4, hold=8):
    runs = {k: np.load(os.path.join(ep_dir, f"{seed}_{k}.npz")) for k in ("gnn", "nearest")}
    meta = {k: json.loads(str(z["meta"])) for k, z in runs.items()}
    gt, goal = runs["gnn"]["gt"], runs["gnn"]["goal"]
    H, W = gt.shape
    n = {k: len(z["robot"]) for k, z in runs.items()}
    frames = max(n.values()) + hold
    free = np.argwhere(gt != OCC) if (gt == FREE).any() else np.argwhere(gt >= 0)
    (r0, c0), (r1, c1) = free.min(0), free.max(0)
    lims = ((c0 - 10) * RES, (c1 + 10) * RES), ((r0 - 10) * RES, (r1 + 10) * RES)
    aspect = (lims[1][1] - lims[1][0]) / (lims[0][1] - lims[0][0])

    fig, axes = plt.subplots(1, 2, figsize=(10, 10 * aspect / 2 + 1.9))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.09, top=0.78, wspace=0.04)
    title = fig.text(0.01, 0.955, "Same floor plan, same start: the GNN student heads for the goal, nearest-frontier "
                     "sweeps the house", fontsize=12, fontweight="bold", color=INK, va="top")
    fig.text(0.01, 0.905, f"One illustrative episode (seed {seed}, oracle VLM noise 0.1). Over 200 floor plans: "
             "mean SPL 0.62 for the student, 0.40 for nearest-frontier.",
             fontsize=9, color=INK2, va="top")
    names = {"gnn": "GNN student (GATv2)", "nearest": "Nearest frontier"}
    colors = {"gnn": BLUE, "nearest": GRAY}

    def draw(f):
        for ax, k in zip(axes, ("gnn", "nearest")):
            z, m = runs[k], meta[k]
            i = min(f, n[k] - 1)
            ax.clear(); bare(ax)
            b = z["belief"][i]
            ax.imshow(map_rgb(b, gt), origin="lower", extent=[0, W * RES, 0, H * RES], interpolation="nearest")
            rr, cc = np.nonzero(frontier_cells(b))
            ax.scatter((cc + 0.5) * RES, (rr + 0.5) * RES, s=0.6, color=AQUA, alpha=0.8, lw=0)
            pos, ei = ragged(z, "pos", i), ragged(z, "ei", i)
            for u, v in ei:
                ax.plot(*pos[[u, v]].T, color="#cfcfcf", lw=0.4, zorder=1)
            reps = ragged(z, "reps", i)
            if len(reps):
                ax.scatter(*reps.T, s=28, facecolor=SURFACE, edgecolor=colors[k], lw=1.3, zorder=3)
            tr = z["robot"][: i + 1]
            ax.plot(*tr.T, color=colors[k] if k == "gnn" else INK2, lw=2, zorder=4)
            t = z["target"][i]
            if np.isfinite(t).all() and f < n[k]:
                ax.scatter(*t, s=170, facecolor="none", edgecolor=INK, lw=1.4, zorder=5)
            ax.scatter(*z["robot"][i], s=60, color=INK, edgecolor=SURFACE, lw=1.5, zorder=6)
            ax.scatter(*goal, s=260, marker="*", color=ORANGE, edgecolor=INK, lw=0.8, zorder=6)
            ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1])
            done = f >= n[k] - 1
            status = (f"reached the goal after {m['travelled']:.0f} m (shortest {m['shortest']:.0f} m)" if done and
                      m["success"] else f"step {i + 1}: {z['travelled'][i]:.0f} m driven")
            ax.set_title(f"{names[k]}\n{status}", loc="left", fontsize=10.5, color=INK)
        return []

    handles = [Line2D([], [], marker="*", ls="", ms=13, color=ORANGE, mec=INK, label="goal (hidden from the robot)"),
               Line2D([], [], marker="o", ls="", ms=8, mfc="none", mec=INK, label="current target"),
               Line2D([], [], marker="o", ls="", ms=6, mfc=SURFACE, mec=INK2, label="frontier groups (G_s)"),
               Line2D([], [], marker="s", ls="", ms=6, color=AQUA, label="frontier cells")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, 0.0), ncol=4, frameon=False, fontsize=9)
    anim = FuncAnimation(fig, draw, frames=frames, blit=False)
    anim.save(out, writer=PillowWriter(fps=fps), dpi=100)
    plt.close(fig)
    print(f"{out}: {frames} frames, student {meta['gnn']['travelled']:.1f} m, nearest {meta['nearest']['travelled']:.1f} m")


# ── fig0: the featured image (16:9, no text) ──────────────────────────────────────────────────────

def featured_image(bundle, out, ex="ex1", width_px=2400):
    """Full navigation graph faint, the rarefied G_s the GNN sees in blue, frontier groups ringed, robot path and
    the hidden goal. Built from one recorded decision in the Colab bundle."""
    z = np.load(os.path.join(bundle, "examples", f"{ex}.npz"))
    gt, b = z["gt"], z["belief"]
    H, W = b.shape
    P, ei = z["full_pos"], z["full_ei"]
    G = P[z["gs_nodes"]]
    cand = np.flatnonzero(z["gs_cand"])
    members = z["members_flat"]
    assert members.max() < len(P), "members_flat should index the full graph"

    # crop to the building, then widen the short side to 16:9
    known = np.argwhere(gt != UNKNOWN) if (gt == UNKNOWN).any() else np.argwhere(np.ones_like(gt, bool))
    (r0, c0), (r1, c1) = known.min(0), known.max(0)
    x0, x1, y0, y1 = (c0 - 8) * RES, (c1 + 8) * RES, (r0 - 8) * RES, (r1 + 8) * RES
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    if w / h < 16 / 9:
        w = h * 16 / 9
    else:
        h = w * 9 / 16

    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_axes([0, 0, 1, 1]); bare(ax)
    ax.set_facecolor((0.94, 0.94, 0.93))
    ax.imshow(map_rgb(b, gt), origin="lower", extent=[0, W * RES, 0, H * RES], interpolation="nearest", zorder=0)
    rr, cc = np.nonzero(frontier_cells(b))
    ax.scatter((cc + 0.5) * RES, (rr + 0.5) * RES, s=2.5, color=AQUA, alpha=0.9, lw=0, zorder=1)
    for u, v in ei.T:                                         # full graph: faint
        ax.plot(*P[[u, v]].T, color="#c9c9c9", lw=0.7, zorder=2)
    ax.scatter(*P.T, s=10, color="#b5b5b5", lw=0, zorder=3)
    ax.scatter(*P[members].T, s=22, color=AQUA, edgecolor=SURFACE, lw=0.6, zorder=4)
    for u, v in z["gs_ei"].T:                                 # G_s: what the GNN sees
        ax.plot(*G[[u, v]].T, color=BLUE, lw=3.2, solid_capstyle="round", zorder=5)
    ax.scatter(*G.T, s=70, color=BLUE, edgecolor=SURFACE, lw=1.5, zorder=6)
    ax.scatter(*G[cand].T, s=330, facecolor=SURFACE, edgecolor=BLUE, lw=3, zorder=7)
    ax.plot(*z["traj"].T, color=INK, lw=2.6, solid_capstyle="round", zorder=8)
    ax.scatter(*z["robot"], s=240, color=INK, edgecolor=SURFACE, lw=2.5, zorder=9)
    ax.scatter(*z["goal"], s=900, marker="*", color=ORANGE, edgecolor=INK, lw=1.2, zorder=9)
    ax.set_xlim(cx - w / 2, cx + w / 2); ax.set_ylim(cy - h / 2, cy + h / 2)
    fig.savefig(out, dpi=width_px / 16)
    plt.close(fig)
    print(f"{out}: {ex}, full graph {len(P)} nodes, G_s {len(G)} nodes, {len(cand)} candidate groups")


# ── fig10: one message-passing step on a real G_s ─────────────────────────────────────────────────

def message_passing(bundle, out):
    import torch
    os.environ["BUNDLE_DIR"] = bundle
    src = open(os.path.join(os.path.dirname(__file__), "..", "..", "docs", "cs224w", "colab",
                            "frontier_gnn_test.py"), encoding="utf-8").read()
    # reuse the notebook's own model and input code rather than a second copy: run only the cells that define
    # what we need (setup, example loader, inputs, model, checkpoint loader, attention inputs), not the training
    wanted = ("BUNDLE_URL =", "def map_rgb", "def load_example", "def build_inputs", "class FrontierGNN",
              "def load_checkpoint", "def decision_inputs")
    ns = {"offline": {}}
    for cell in src.split("\n# %% cell")[1:]:
        if any(w in cell for w in wanted):
            exec(compile(cell.split("\n", 1)[1], "colab", "exec"), ns)
    plt.close("all")
    ex = ns["load_example"](0)
    gat = ns["load_checkpoint"]("gatv2_gs_r1")
    x, e, ea = ns["decision_inputs"](ex)
    with torch.no_grad():
        z, att = gat(x, e, ea, return_attention=True)
    ei_a, alpha = (t.cpu().numpy() for t in att[0])          # first layer
    a = alpha.mean(1)
    P, cand = ex["gs_pos"], np.flatnonzero(ex["gs_cand"])
    v = int(np.argmin(np.linalg.norm(P - ex["robot"], axis=1)))   # the robot's node: every branch of G_s joins here
    # hop distance from v on G_s
    n = len(P)
    adj = [set() for _ in range(n)]
    for s_, t_ in ex["gs_ei"].T:
        adj[s_].add(t_); adj[t_].add(s_)
    hop = np.full(n, 99); hop[v] = 0; frontier = [v]
    for h in range(1, 4):
        nxt = [w for u in frontier for w in adj[u] if hop[w] == 99]
        for w in nxt:
            hop[w] = h
        frontier = nxt
    inc = [(int(s_), float(w)) for s_, t_, w in zip(ei_a[0], ei_a[1], a) if t_ == v]

    fig = plt.figure(figsize=(12.5, 5.6))
    ax = fig.add_axes([0.0, 0.13, 0.5, 0.74]); bare(ax)
    fig.text(0.01, 0.97, "One GATv2 layer: the robot's node weighs a message from every branch of G_s", fontsize=12, fontweight="bold", va="top")
    fig.text(0.01, 0.92, "Real rarefied graph and real first-layer attention of our trained GATv2 (mean over 4 heads). "
             "Image by the authors.", fontsize=9, color=INK2, va="top")
    b = ex["belief"]; H, W = b.shape
    ax.imshow(map_rgb(b), origin="lower", extent=[0, W * RES, 0, H * RES], interpolation="nearest")
    for s_, t_ in ex["gs_ei"].T:
        ax.plot(*P[[s_, t_]].T, color="#bdbdbd", lw=1.0, zorder=1)
    ring = {1: BLUE, 2: "#7fb2ee", 3: "#c4dcf7"}
    for h, c in ring.items():
        m = hop == h
        ax.scatter(*P[m].T, s=55, color=c, edgecolor=SURFACE, lw=1.2, zorder=3)
    ax.scatter(*P[hop > 3].T, s=30, color="#d0d0d0", edgecolor=SURFACE, lw=1, zorder=2)
    for s_, w in inc:
        if s_ == v:
            continue
        ax.add_patch(FancyArrowPatch(P[s_], P[v], arrowstyle="-|>", mutation_scale=14, lw=1 + 7 * w, color=ORANGE,
                                     shrinkA=6, shrinkB=9, zorder=4))
        if w >= sorted(x for _, x in inc)[-3]:                # label the three strongest only
            ax.annotate(f"α = {w:.2f}", P[s_], xytext=(7, 7), textcoords="offset points", fontsize=9.5, color=INK,
                        zorder=6, bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none", alpha=0.85))
    self_w = [w for s_, w in inc if s_ == v]
    ax.scatter(*P[v], s=260, color=ORANGE, edgecolor=INK, lw=1.5, zorder=5)
    ax.annotate("v = robot's node" + (f"\n(self α = {self_w[0]:.2f})" if self_w else ""), P[v], xytext=(12, -24),
                textcoords="offset points", fontsize=10, fontweight="bold", zorder=6,
                bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none", alpha=0.85))
    known = np.argwhere(b != UNKNOWN)
    (r0, c0), (r1, c1) = known.min(0), known.max(0)
    ax.set_xlim(c0 * RES - 1, c1 * RES + 1); ax.set_ylim(r0 * RES - 1, r1 * RES + 1)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=8, color=c, label=f"{h} hop{'s' if h > 1 else ''} from v")
                       for h, c in ring.items()] +
              [Line2D([], [], color=ORANGE, lw=3, label="message into v (width = attention)")],
              loc="upper left", bbox_to_anchor=(0.0, -0.01), ncol=2, frameon=False, fontsize=9)

    # right: the three steps as an equation flow
    bx = fig.add_axes([0.52, 0.04, 0.47, 0.80]); bx.set_xlim(0, 10); bx.set_ylim(0, 10); bx.axis("off")
    steps = [("1  Message", "each neighbour u sends  W_s h_u", "W_s h_u"),
             ("2  Attention", "score each edge, softmax over v's neighbours:\n"
                              "α_vu = softmax_u( aᵀ LeakyReLU(W_s h_u + W_t h_v + W_e e_uv) )", None),
             ("3  Aggregate", "weighted sum of the messages:\nm_v = Σ_u α_vu W_s h_u", None),
             ("4  Update", "keep what v knew, add what it heard:\nh_v ← LayerNorm( h_v + ReLU(m_v) )", None)]
    ys = [8.6, 6.3, 4.0, 1.7]
    for (name, body, _), y in zip(steps, ys):
        bx.add_patch(FancyBboxPatch((0.3, y - 0.95), 9.4, 1.9, boxstyle="round,pad=0.02,rounding_size=0.25",
                                    fc=SURFACE, ec=GRID, lw=1.2))
        bx.text(0.6, y + 0.45, name, fontsize=11, fontweight="bold", va="center", color=INK)
        bx.text(0.6, y - 0.25, body, fontsize=9.5, va="center", color=INK2, family="DejaVu Sans")
    for y0, y1 in zip(ys[:-1], ys[1:]):
        bx.add_patch(FancyArrowPatch((5, y0 - 0.97), (5, y1 + 0.97), arrowstyle="-|>", mutation_scale=12,
                                     color=GRAY, lw=1.2))
    bx.text(0.3, 0.05, "e_uv = edge length. Repeated 3 times: after layer k,\nv has heard from every node within k hops.",
            fontsize=9, color=INK2)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"{out}: v = node {v}, {len(inc)} incoming edges (incl. self loop), hops {np.bincount(hop[hop < 99])}")


# ── fig11: the training loop ──────────────────────────────────────────────────────────────────────

def training_loop(out):
    fig = plt.figure(figsize=(12, 5.4))
    fig.text(0.01, 0.97, "Training: imitate a privileged expert offline, then let the student drive and relabel "
             "its states (DAgger)", fontsize=12, fontweight="bold", va="top")
    fig.text(0.01, 0.915, "All training happens offline on recorded decisions; the simulator only produces data "
             "and evaluates. Image by the authors.", fontsize=9, color=INK2, va="top")
    ax = fig.add_axes([0.0, 0.0, 1.0, 0.86]); ax.set_xlim(0, 24); ax.set_ylim(0, 10); ax.axis("off")

    def box(x, y, w, h, title, body, accent=None):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.3",
                                    fc=accent if accent else SURFACE, ec=BLUE if accent else "#bdbdbd",
                                    lw=1.8 if accent else 1.2, alpha=1))
        ax.text(x + 0.35, y + h - 0.55, title, fontsize=10.5, fontweight="bold", va="center", color=INK)
        ax.text(x + 0.35, y + h - 1.05, body, fontsize=9, va="top", color=INK2, linespacing=1.35)

    def arrow(p, q, label=None, off=(0, 0.3), rad=0.0):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, color=INK2, lw=1.3,
                                     connectionstyle=f"arc3,rad={rad}"))
        if label:
            ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], label, fontsize=8.5, color=INK2,
                    ha="center")

    tint = "#e9f2fc"
    w, h = 6.4, 3.0
    box(0.4, 6.0, w, h, "Expert drives (round 0)", "sees the true floor plan\npicks argmin d_graph + d_geo\n"
        "random group 20% of the time\n3,000 episodes")
    box(8.8, 6.0, w, h, "Recorded decisions", "G_s + node features\n+ expert cost per frontier group\n"
        "57,373 decisions (round 0)")
    box(17.2, 6.0, w, h, "Train the GNN student", "soft-target cross-entropy, τ = 0.5 m\nAdamW, 20 epochs\n"
        "keep the epoch with the lowest\nvalidation regret", accent=tint)
    box(17.2, 0.6, w, h, "Student drives (DAgger)", "closed loop in the simulator\n1,499 episodes\n"
        "reaches states the expert never saw", accent=tint)
    box(8.8, 0.6, w, h, "Expert relabels", "what would the expert pick\nin every state the student visited?\n"
        "64,846 decisions (round 1)")
    box(0.4, 0.6, w, h, "Aggregate", "round 0 + round 1\noptional cap: 30 decisions\nper episode")
    arrow((0.4 + w, 7.5), (8.8, 7.5), "record")
    arrow((8.8 + w, 7.5), (17.2, 7.5), "PyG batches")
    arrow((17.2 + w / 2, 6.0), (17.2 + w / 2, 0.6 + h), "deploy the student", off=(1.7, 0))
    arrow((17.2, 2.1), (8.8 + w, 2.1), "visited states")
    arrow((8.8, 2.1), (0.4 + w, 2.1), "labels")
    arrow((0.4 + w * 0.75, 0.6 + h), (8.8 + 0.5, 6.0), "retrain on the union", off=(-1.2, 0.2))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--seed", type=int, default=100089)
    ap.add_argument("--bundle", required=True, help="the Colab data bundle (for the G_s example + checkpoint)")
    ap.add_argument("--out", default="docs/cs224w/figures")
    ap.add_argument("--featured-only", action="store_true", help="render only fig0_featured.png")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    featured_image(os.path.expanduser(a.bundle), os.path.join(a.out, "fig0_featured.png"))
    if a.featured_only:
        return
    training_loop(os.path.join(a.out, "fig11_training_loop.png"))
    message_passing(os.path.expanduser(a.bundle), os.path.join(a.out, "fig10_message_passing.png"))
    episode_gif(os.path.expanduser(a.episodes), a.seed, os.path.join(a.out, "fig9_episode.gif"))


if __name__ == "__main__":
    main()
