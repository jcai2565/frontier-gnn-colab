#!/usr/bin/env python3
"""Milestone figures (CS224W): nav_graph in HM3D + multi-level graphs.

    PYTHONPATH=. .venv/bin/python scripts/cs224w/milestone_figures.py [--out results/cs224w_milestone]

Inputs are saved runs, nothing is simulated here:
  * HM3D-OVON episode 11164 (scene wcojb4TFT35), sim/hm3d_ovon/scripts/graph_episode.py:
    sim/hm3d_ovon/data/graph_runs/val_seen_wcojb4TFT35_ep11164/{graph_final.npz, frame_200.png}
  * 3-storey Isaac Sim recording + the whole-memory frontier tracker's output (scripts/isaac/record_stairs.py; the
    tracker was removed on 2026-11-11, code in docs/archive/frontier_tracker/):
    results/deploy/isaac_stairs3_20261110_232528/tracker_frames.npz
Fig. 3's graph is a lattice over the scene's known floor surfaces (ground truth), not yet sampled from the live
elevation map; its frontier flags come from the tracker's voxels.
"""
import argparse
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection  # noqa: E402
from PIL import Image  # noqa: E402
from torch_geometric.data import Data  # noqa: E402
from torch_geometric.utils import k_hop_subgraph, subgraph  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "isaac"))
import stairs_scene as S  # noqa: E402

# reference palette (dataviz skill, light mode)
# BLUE: Palette colour; floor-1 colour (via `FLOOR_COLORS`).
# ORANGE: Palette colour; floor-2 colour and the robot path in Fig. 1.
# AQUA: Palette colour; floor-3 colour.
# YELLOW: Palette colour of frontier nodes in Fig. 3.
# MAGENTA: Palette colour; defined but not used in this file.
# GREEN: Palette colour; defined but not used in this file.
# VIOLET: Palette colour of stair nodes and edges with a height change in Fig. 3.
# RED: Palette colour of the goal-object marker in Fig. 1.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
# INK: Main text colour, also the robot marker and its path in Figs. 2 and 3.
# INK2: Secondary text colour (axis labels, arrows, graph nodes without features).
# MUTED: Colour of tick labels, building outlines, plain graph edges and the TARE bar.
# GRID: Colour of grid lines, 3-D pane edges and the text-box border.
# AXIS: Colour of axis spines (set in the global rcParams).
# SURF: Near-white edge colour of the feature-carrying node markers in Fig. 1.
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
# Colours of floors 1, 2 and 3, indexed by the 0-based floor index.
FLOOR_COLORS = (BLUE, ORANGE, AQUA)
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": AXIS, "figure.facecolor": "white",
                     "savefig.facecolor": "white", "font.family": "DejaVu Sans"})

# Directory of the saved HM3D-OVON episode (scene wcojb4TFT35, episode 11164) written by
# `sim/hm3d_ovon/scripts/graph_episode.py`; relative to the working directory, so run from the
# repository root. Not present on this machine at the time of writing.
HM3D = "sim/hm3d_ovon/data/graph_runs/val_seen_wcojb4TFT35_ep11164"
# Directory of the 3-storey Isaac Sim recording holding `scans.npz` and the tracker's
# `tracker_frames.npz`; relative to the working directory.
ISAAC = "results/deploy/isaac_stairs3_20261110_232528"
# Scan index shown in Figs. 2 and 3: the robot is on floor 3 (sensor z 7.15 m per the comment) while
# floors 1 and 2 still hold unexplored rooms. Used both as a pose index and as an index into the
# tracker's frames, which matches only because the tracker ran on every scan.
SCAN = 300                       # robot on floor 3 (sensor z 7.15 m), floors 1-2 hold unexplored rooms


def text_box(ax, lines, title):
    """Why: Figs. 1 and 3 show the PyG `Data` object and some numbers as a monospaced text panel beside
    the drawing.

    What: Turns the axes off, writes a bold title at the top left and below it the given lines in a
    monospaced font inside a rounded light box, in axes coordinates.

    Args:
        ax: Matplotlib axes to use as the text panel.
        lines: List of text lines, joined with newlines.
        title: Bold heading above the box.
    """
    ax.axis("off")
    ax.text(0.0, 1.0, title, fontsize=11, fontweight="bold", va="top", transform=ax.transAxes)
    ax.text(0.0, 0.90, "\n".join(lines), family="DejaVu Sans Mono", fontsize=8.6, va="top", color=INK,
            linespacing=1.45, transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.6", fc="#f9f9f7", ec=GRID))


def arrow(fig, a, b):
    """Why: Fig. 1 links its three panels (scene -> graph -> PyG object) with arrows drawn across
    subplot boundaries.

    What: Adds a filled-head arrow patch from `a` to `b` in figure coordinates to the figure.

    Args:
        fig: Matplotlib figure to draw on.
        a: (x, y) start point in figure fractions.
        b: (x, y) end point in figure fractions.
    """
    fig.add_artist(FancyArrowPatch(a, b, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=16,
                                   color=INK2, lw=1.4))


# ─────────────────────────────────────────────────────────────────────────────
# Fig. 1: HM3D episode -> occupancy + nav graph -> PyG Data
# ─────────────────────────────────────────────────────────────────────────────
def fig_hm3d(out):
    """Why: Fig. 1 of the milestone: shows that the library's graph, built inside a Habitat HM3D
    episode, becomes a PyG graph with semantic node features.

    What: Loads `graph_final.npz`, maps edge endpoints from node IDs to row indices, scatters the
    per-node mean SigLIP image embeddings into a zero-filled feature matrix and scores each node by
    its dot product with the goal's text embedding (both are L2-normalised by `graph_episode.py`, so
    this is the cosine similarity). It builds a `Data` object with both edge directions, edge
    lengths as `edge_attr`, node types, features and a `has_feat` mask, like
    `nav_graph.core.graph_ops.to_pyg` plus the features. The figure has three panels: the left 360
    pixel columns of `frame_200.png`, the cost map (unknown grey, free white, occupied dark) cropped
    to its known part with edges, nodes coloured by similarity, robot path and goal, and the `Data`
    repr with hard-coded per-step timings; arrows join the panels. It saves `fig1_hm3d_to_pyg.png`
    at 170 dpi.

    Args:
        out: Output directory.

    Returns:
        path: Path of the saved PNG.
        data: The `torch_geometric.data.Data` object built from the episode's final graph (CPU
            tensors).
    """
    d = np.load(os.path.join(HM3D, "graph_final.npz"))
    pos, ids, ei, ew = d["node_pos"], d["node_ids"], d["edge_index"], d["edge_weights"]
    idx = {int(i): k for k, i in enumerate(ids)}
    src = np.array([idx[int(i)] for i in ei[:, 0]]); dst = np.array([idx[int(i)] for i in ei[:, 1]])
    # SigLIP: per-node mean image embedding vs the goal category's text embedding
    feat = np.zeros((len(ids), d["feat_mean"].shape[1]), np.float32)
    has = np.zeros(len(ids), bool)
    for nid, f in zip(d["feat_node_ids"], d["feat_mean"]):
        feat[idx[int(nid)]] = f; has[idx[int(nid)]] = True
    cos = feat @ d["text_emb"]

    # the library's own export, nav_graph.core.graph_ops.to_pyg, + the semantic features
    data = Data(pos=torch.from_numpy(pos), edge_index=torch.from_numpy(np.stack([np.r_[src, dst], np.r_[dst, src]])),
                edge_attr=torch.from_numpy(np.r_[ew, ew])[:, None], node_type=torch.from_numpy(d["node_types"]),
                x=torch.from_numpy(feat), has_feat=torch.from_numpy(has))

    fig = plt.figure(figsize=(12.5, 4.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.62, 1.2, 0.95], wspace=0.12, left=0.01, right=0.99, top=0.86,
                          bottom=0.06)
    ax0 = fig.add_subplot(gs[0])
    ax0.imshow(np.asarray(Image.open(os.path.join(HM3D, "frame_200.png")).convert("RGB"))[:, :360])
    ax0.set_axis_off()
    ax0.set_title("HM3D scene (Habitat): RGB-D + pose", fontsize=11, loc="left")

    ax1 = fig.add_subplot(gs[1])
    cm, o, r = d["costmap"], float(d["map_origin"]), float(d["map_res"])
    img = np.full(cm.shape + (3,), 0.86); img[cm == 0] = 1.0; img[cm == 100] = 0.25
    n = cm.shape[0]
    ax1.imshow(img, origin="lower", extent=(o, o + n * r, o, o + n * r), interpolation="nearest")
    segs = np.stack([pos[src, :2], pos[dst, :2]], 1)
    from matplotlib.collections import LineCollection
    ax1.add_collection(LineCollection(segs, colors=MUTED, linewidths=0.8, zorder=2))
    ax1.scatter(*pos[~has, :2].T, s=12, c=INK2, zorder=3, linewidths=0)
    sc = ax1.scatter(*pos[has, :2].T, s=46, c=cos[has], cmap="Blues", vmin=cos[has].min() - 0.02, zorder=4,
                     edgecolors=SURF, linewidths=1.2)
    ax1.plot(*d["traj"].T, color=ORANGE, lw=1.4, zorder=2.5, alpha=0.9)
    ax1.scatter(*d["goal_xy"].T, marker="X", s=70, c=RED, zorder=5, edgecolors="white", linewidths=1)
    known = np.argwhere(cm != -1)
    lo, hi = known.min(0) * r + o - 0.5, known.max(0) * r + o + 0.5
    ax1.set_xlim(lo[1], hi[1]); ax1.set_ylim(lo[0], hi[0]); ax1.set_aspect("equal"); ax1.set_axis_off()
    ax1.set_title(f"GPU occupancy grid → nav graph ({len(ids)} nodes, {len(ew)} edges)", fontsize=11, loc="left")
    cax = ax1.inset_axes([0.03, 0.05, 0.3, 0.025])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal"); cb.outline.set_visible(False)
    cb.set_label("SigLIP sim. to 'desk'", fontsize=8, color=INK2); cb.ax.tick_params(labelsize=7, length=0)
    ax1.legend(handles=[plt.Line2D([], [], color=ORANGE, lw=1.4, label="robot path"),
                        plt.Line2D([], [], ls="", marker="X", color=RED, label="goal object"),
                        plt.Line2D([], [], ls="", marker="o", ms=4, color=INK2, label="graph node")],
               loc="upper right", fontsize=8, frameon=False)

    ax2 = fig.add_subplot(gs[2])
    rep = re.split(r"(?<=\]), ", repr(data)[5:-1])
    text_box(ax2, ["Data("] + [f"  {f}," for f in rep] + [")", "",
                   "pos        node xyz (m)",
                   "edge_attr  edge length (m)",
                   "node_type  free / frontier / ...",
                   "x          SigLIP image embedding",
                   "", "per step: occupancy 6.7 ms",
                   "          graph     20.6 ms",
                   "          SigLIP    18.8 ms"],
             "torch_geometric.data.Data")
    fig.canvas.draw()
    W = fig.get_window_extent().width
    x0r = ax0.transData.transform((ax0.get_xlim()[1], 0))[0] / W
    m0, m1 = ax1.transData.transform([(ax1.get_xlim()[0], 0), (ax1.get_xlim()[1], 0)])[:, 0] / W
    x2 = ax2.get_window_extent().x0 / W
    arrow(fig, (x0r + 0.006, 0.47), (m0 - 0.006, 0.47))
    arrow(fig, (m1 + 0.006, 0.47), (x2 - 0.004, 0.47))
    fig.suptitle("nav_graph inside HM3D-OVON: one episode, graph exported to PyG", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    p = os.path.join(out, "fig1_hm3d_to_pyg.png"); fig.savefig(p, dpi=170); plt.close(fig)
    return p, data


# ─────────────────────────────────────────────────────────────────────────────
# scene drawing helpers (3-storey Isaac world)
# ─────────────────────────────────────────────────────────────────────────────
def draw_scene(ax, alpha=0.10):
    """Why: Figs. 2 and 3 need the 3-storey building as faint context behind the voxels and graph.

    What: Collects the top faces of the slabs, the stair steps and the ground (clipped to the
    building footprint) from `stairs_scene.named_boxes(3)` into one translucent `Poly3DCollection`,
    and draws the building's outline at each floor height plus the four vertical corner edges up to
    the roof.

    Args:
        ax: Matplotlib 3-D axes to draw on.
        alpha: Opacity of the face polygons.
    """
    faces, edges = [], []
    for name, (cx, cy, cz, sx, sy, sz) in S.named_boxes(3):
        x0, x1, y0, y1, z1 = cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2, cz + sz / 2
        if name == "slab" or (name == "ground"):
            if name == "ground":
                x0, x1, y0, y1 = S.X0, S.X1, S.Y0, S.Y1
            faces.append([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)])
        if name == "step":
            faces.append([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)])
    ax.add_collection3d(Poly3DCollection(faces, facecolor="#b9b8b0", edgecolor="#9a998f", linewidths=0.3,
                                         alpha=alpha))
    for z in (0.0, S.H1, S.H2):          # building outline per floor
        xs = [S.X0, S.X1, S.X1, S.X0, S.X0]; ys = [S.Y0, S.Y0, S.Y1, S.Y1, S.Y0]
        c = list(zip(xs, ys, [z] * 5))
        edges += [[c[k], c[k + 1]] for k in range(4)]
    for x, y in ((S.X0, S.Y0), (S.X1, S.Y0), (S.X1, S.Y1), (S.X0, S.Y1)):
        edges.append([(x, y, 0.0), (x, y, S.H3)])
    ax.add_collection3d(Line3DCollection(edges, colors=MUTED, linewidths=0.6))


def style3d(ax, xlim, ylim, zlim, elev=24, azim=-58, zoom=1.0):
    """Why: Gives the 3-D panels of Figs. 2 and 3 the same look and true metric aspect.

    What: Sets the axis limits, a box aspect proportional to the metric extents (with `zoom`), the
    view angle, transparent panes with light grid colour, small ticks and metre labels.

    Args:
        ax: Matplotlib 3-D axes.
        xlim: (min, max) x in metres.
        ylim: (min, max) y in metres.
        zlim: (min, max) z in metres.
        elev: Camera elevation in degrees.
        azim: Camera azimuth in degrees.
        zoom: Box zoom factor passed to `set_box_aspect`.
    """
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_zlim(*zlim)
    ax.set_box_aspect((xlim[1] - xlim[0], ylim[1] - ylim[0], (zlim[1] - zlim[0]) * 1.0), zoom=zoom)
    ax.view_init(elev=elev, azim=azim)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor((1, 1, 1, 0)); a.pane.set_edgecolor(GRID); a._axinfo["grid"]["color"] = GRID
    ax.tick_params(labelsize=7, pad=0)
    ax.set_xlabel("x (m)", fontsize=8, labelpad=-2); ax.set_ylabel("y (m)", fontsize=8, labelpad=-6)
    ax.set_zlabel("z (m)", fontsize=8, labelpad=-6)


def floor_of(z):
    """Why: Colours voxels by floor in Fig. 2 and assigns frontier voxels to floors in Fig. 3.

    What: Returns `floor((z + 0.5) / H1)` clipped to 0..2, so each floor band starts 0.5 m below its
    slab top and anything above floor 3 (roof level) counts as floor 3.

    Args:
        z: Array of heights in metres (world frame of the Isaac scene).

    Returns:
        floor: Integer array, 0 = floor 1, 1 = floor 2, 2 = floor 3.
    """
    return np.clip(np.floor((z + 0.5) / S.H1), 0, 2).astype(int)   # 0..2 = floors 1..3 (roof-level voxels -> 3)


def tracker_frame(s):
    """Why: Reads one saved frame of the archived frontier tracker (`docs/archive/frontier_tracker/`)
    for Figs. 2 and 3.

    What: Loads `tracker_frames.npz` from `ISAAC` and slices frame `s` out of the concatenated
    arrays using the `points_off` offsets.

    Args:
        s: Frame index (equal to the scan index because the tracker ran on every scan).

    Returns:
        points: (P, 3) frontier voxel positions in metres for that frame.
        in_grid: (P,) bool: True if the voxel is inside the active 3-D grid, False if it is kept in
            the stored (rolled-out) memory.
        pose: (S, ...) sensor poses of the whole recording; the first three columns are x, y, z.
        meta: (frames, 5) per-frame rows `(scan, grid z min, grid z max, TARE frontier count,
            reference count)`.
    """
    d = np.load(os.path.join(ISAAC, "tracker_frames.npz"))
    o = d["points_off"]
    return d["points"][o[s]:o[s + 1]], d["in_grid"][o[s]:o[s + 1]], d["pose"], d["meta"]


# ─────────────────────────────────────────────────────────────────────────────
# Fig. 2: voxel frontiers kept on every floor
# ─────────────────────────────────────────────────────────────────────────────
def fig_frontiers(out):
    """Why: Fig. 2 of the milestone: shows that frontiers on floors the robot has left are still known,
    unlike TARE's search box around the robot.

    What: Takes the tracker frame at `SCAN`, draws the building, the robot path up to that scan and
    the robot, and the frontier voxels coloured by floor, filled when in the active grid and hollow
    when in the stored memory. A side bar chart compares the per-floor frontier counts with TARE's
    count for that frame (`meta[SCAN, 3]`). It saves `fig2_multifloor_frontiers.png` at 170 dpi.

    Args:
        out: Output directory.

    Returns:
        path: Path of the saved PNG.
    """
    pts, ing, pose, meta = tracker_frame(SCAN)
    fl = floor_of(pts[:, 2])
    tare = int(meta[SCAN, 3])
    fig = plt.figure(figsize=(12, 6.0))
    ax = fig.add_axes([-0.04, 0.07, 0.84, 0.86], projection="3d", computed_zorder=False)
    draw_scene(ax)
    ax.plot(*pose[:SCAN + 1, :3].T, color=INK, lw=1.2)
    ax.scatter(*pose[SCAN, :3], marker="o", s=70, c=INK, edgecolors="white", linewidths=1.2, depthshade=False)
    for f in range(3):
        m = fl == f
        ax.scatter(*pts[m & ing].T, s=6, c=FLOOR_COLORS[f], depthshade=False, linewidths=0)
        ax.scatter(*pts[m & ~ing].T, s=8, facecolors="none", edgecolors=FLOOR_COLORS[f], linewidths=0.6,
                   depthshade=False)
    style3d(ax, (-25, 9), (-19, 9), (0, 10), elev=26, azim=-50, zoom=1.12)
    ax.text(*pose[SCAN, :3] + np.array([0.0, -1.0, 1.0]), "robot", fontsize=8.5, color=INK)
    names = ("floor 1: yard outside the west door", "floor 2: west room (not entered)", "floor 3: east room (not entered)")
    h = [plt.Line2D([], [], ls="", marker="o", ms=6, color=c, label=n) for c, n in zip(FLOOR_COLORS, names)]
    h += [plt.Line2D([], [], ls="", marker="o", ms=5, color=INK2, label="filled: frontier voxel in the active 3-D grid"),
          plt.Line2D([], [], ls="", marker="o", ms=5, mfc="none", mec=INK2, label="hollow: frontier voxel kept in memory"),
          plt.Line2D([], [], color=INK, lw=1.2, label="robot path (up 2 staircases)")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.01, 0.90), fontsize=8.5, frameon=False)

    # how many frontier voxels each method has right now
    axb = fig.add_axes([0.80, 0.30, 0.18, 0.30])
    cnt = np.bincount(fl, minlength=3)
    left = 0
    for f in range(3):
        axb.barh(1, cnt[f], left=left, color=FLOOR_COLORS[f], height=0.55, edgecolor="white", linewidth=2)
        axb.text(left + cnt[f] / 2, 1, str(cnt[f]), ha="center", va="center", color="white", fontsize=7.5)
        left += cnt[f]
    axb.barh(0, tare, color=MUTED, height=0.55, edgecolor="white", linewidth=2)
    axb.text(tare / 2, 0, str(tare), ha="center", va="center", color="white", fontsize=7.5)
    axb.text(left + 15, 1, f"{left}", va="center", fontsize=8, color=INK)
    axb.set_yticks([0, 1], ["TARE\n(±2 m around\nthe robot)", "ours\n(floors 1/2/3)"], fontsize=8.5, color=INK2)
    axb.set_title("frontier voxels now", fontsize=9.5, loc="left", color=INK)
    for s_ in ("top", "right", "left"):
        axb.spines[s_].set_visible(False)
    axb.tick_params(axis="y", length=0); axb.tick_params(axis="x", labelsize=7.5)
    axb.grid(axis="x", color=GRID, lw=0.6); axb.set_axisbelow(True); axb.set_ylim(-0.6, 1.6)
    axb.set_xlim(0, left * 1.15)
    fig.suptitle("Multi-floor frontiers: robot on floor 3, unexplored places on floors 1–2 are still frontiers",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.025, f"Isaac Sim, 3-storey building, lidar scans, scan {SCAN} of 588. TARE's rolling 3-D occupancy grid "
             "ported to the GPU, plus a frontier memory for voxels that roll out of the grid:\nidentical to a "
             "from-scratch search of the whole map on all 588 scans, ~3 ms per update.", fontsize=8, color=INK2)
    p = os.path.join(out, "fig2_multifloor_frontiers.png"); fig.savefig(p, dpi=170); plt.close(fig)
    return p


# ─────────────────────────────────────────────────────────────────────────────
# Fig. 3: a multi-level navigation graph as one PyG graph
# ─────────────────────────────────────────────────────────────────────────────
def walkable(x, y, f):
    """Lattice point (x, y) on floor f (0..2) is open floor (inside, not over an opening / under a stair).

    Why: `build_multilevel` must not place floor nodes over a stairwell opening or under a
    staircase.

    What: Returns False outside the building footprint. Otherwise floor 1 excludes the stair-1
    footprint, floor 2 excludes both the stair-1 opening and the stair-2 footprint, and floor 3
    excludes the stair-2 opening. The x bounds are literal numbers (-2.7..2.7 m for stair 1,
    -2.7..3.0 m for stair 2) while the y thresholds come from `stairs_scene` with a 0.3 m margin (y
    > `S.STAIR_Y[0]` - 0.3 = 3.0 m for stair 1, y < `S.STAIR2_Y[1]` + 0.3 = -3.0 m for stair 2),
    i.e. the stair geometry of `stairs_scene` with a margin.

    Args:
        x: Lattice x in metres.
        y: Lattice y in metres.
        f: Floor index 0..2.

    Returns:
        ok: True if the point is open floor on that floor.
    """
    if not (S.X0 < x < S.X1 and S.Y0 < y < S.Y1):
        return False
    s1 = (-2.4 - 0.3 < x < 2.4 + 0.3) and y > S.STAIR_Y[0] - 0.3      # stair 1 footprint / floor-2 opening
    s2 = (-2.4 - 0.3 < x < 3.0) and y < S.STAIR2_Y[1] + 0.3            # stair 2 footprint / floor-3 opening
    if f == 0:
        return not s1
    if f == 1:
        return not s1 and not s2
    return not s2


def crosses_wall(a, b, f):
    """Edge a-b crosses floor f's interior wall outside its door.

    Why: Keeps lattice edges from passing through the interior walls of floors 2 and 3 except at
    their doors.

    What: For floor 2 the wall is the line x = -2.9 with a door at y in [-1.0, 0.2], for floor 3 the
    line x = 3.1 with a door at y in [-0.2, 1.0]; floor 1 has none. If the edge's endpoints are on
    opposite sides of the line, it intersects the edge with the line and returns True when the
    crossing is outside the door.

    Args:
        a: First endpoint, x and y in metres (index 0 and 1).
        b: Second endpoint.
        f: Floor index 0..2.

    Returns:
        crosses: True if the edge crosses that floor's interior wall outside the door.
    """
    wx, door = {1: (-2.9, (-1.0, 0.2)), 2: (3.1, (-0.2, 1.0))}.get(f, (None, None))
    if wx is None or (a[0] - wx) * (b[0] - wx) > 0:
        return False
    t = (wx - a[0]) / (b[0] - a[0]); y = a[1] + t * (b[1] - a[1])
    return not (door[0] <= y <= door[1])


def observed_free(scan):
    """FREE test for world points in the voxel map (active grid + stored blocks) after ``scan``. Aligned rolling, the
    grid the figures were made with (the library default is now TARE's rolling arithmetic).

    Why: Fig. 3's lattice should only contain places the robot's sensor has seen free, not the whole
    building.

    What: Loads the recording's `scans.npz` and replays scans 0..`scan` into a `TareOccupancyGrid`
    with `aligned_rolling=True` (the grid the figures were made with; the library default is now
    TARE's own rolling). It collects the FREE voxel centres of the active grid and of the stored
    blocks and stores them as integer voxel keys relative to the grid origin, assuming 0.3 m voxels.
    It returns a closure that tests points against that set.

    Args:
        scan: Last scan index to integrate.

    Returns:
        free: Function mapping points (3,) or (N, 3) in metres to an (N,) bool array, True where the
            containing voxel was observed free.
    """
    from nav_graph.mapping.occupancy3d import FREE, OccupancyConfig, TareOccupancyGrid
    d = np.load(os.path.join(ISAAC, "scans.npz")); st = np.r_[0, np.cumsum(d["n_pts"])]
    g = TareOccupancyGrid(OccupancyConfig(aligned_rolling=True))
    for s in range(scan + 1):
        g.update(d["points"][st[s]:st[s + 1], :3].astype(np.float32), tuple(float(v) for v in d["pose"][s, :3]))
    anc = np.array(g.origin)                                    # a voxel corner: every voxel lies on this lattice
    xyz = [v.cpu().numpy()[sv.cpu().numpy() == FREE] for v, sv in (g.known_voxels(), g.stored_voxels())]
    keys = set(map(tuple, np.round((np.concatenate(xyz).astype(np.float64) - anc) / 0.3 - 0.5).astype(np.int64)))

    def free(p):
        """Why: The test that `build_multilevel` calls for each candidate floor node.

        What: Converts the points to voxel keys with the same rounding as the stored set and looks
        each key up in the set.

        Args:
            p: Point (3,) or points (N, 3), world metres.

        Returns:
            is_free: (N,) bool array.
        """
        k = np.round((np.atleast_2d(p).astype(np.float64) - anc) / 0.3 - 0.5).astype(np.int64)
        return np.array([tuple(r) in keys for r in k])
    return free


def build_multilevel(free, step=1.2):
    """Lattice nodes on each floor where the voxel map has seen free space just above the floor (any of 0.45 / 0.75 /
    1.05 m), 8-neighbour edges that do not cross a wall, stair nodes along the two staircases.

    Why: Prototype of a multi-level navigation graph for Fig. 3: nodes per floor and stairs as edges
    with a height change, built from ground-truth floor heights rather than the live elevation map.

    What: Places a `step`-spaced lattice over the building footprint on each floor (z = 0, `H1`,
    `H2`) and keeps points that are walkable and observed free at 0.45, 0.75 or 1.05 m above the
    floor. It adds two runs of six stair nodes along the two staircases (first three labelled with
    the lower floor, last three with the upper). Floor nodes on the same floor are joined when their
    xy distance is below 1.5 x `step` and the edge does not cross an interior wall; each stair run
    is chained and both its ends are joined to the two nearest floor nodes on their floor. The
    pairwise edge search is a plain O(N^2) Python loop.

    Args:
        free: Point test from `observed_free`.
        step: Lattice spacing in metres.

    Returns:
        P: (N, 3) float array of node positions in metres.
        F: (N,) int array of floor indices 0..2.
        K: (N,) int array of node kinds: 0 floor node, 1 stair node.
        E: (M, 2) int array of undirected edges (i < j, sorted, unique) as row indices into `P`.
    """
    nodes, floor, kind = [], [], []                      # kind 0 = floor node, 1 = stair node
    xs = np.arange(S.X0 + 0.6, S.X1, step); ys = np.arange(S.Y0 + 0.6, S.Y1, step)
    for f, z in enumerate((0.0, S.H1, S.H2)):
        for x in xs:
            for y in ys:
                if walkable(x, y, f) and free(np.array([(x, y, z + h) for h in (0.45, 0.75, 1.05)])).any():
                    nodes.append((x, y, z)); floor.append(f); kind.append(0)
    stair_runs = []
    for (y, f0, xa, xb, z0) in ((4.05, 0, -2.4, 2.4, 0.0), (-4.05, 1, 2.4, -2.4, S.H1)):
        run = []
        for k in range(6):
            x = xa + (xb - xa) * k / 5
            run.append(len(nodes)); nodes.append((x, y, z0 + S.N_STEPS * S.STEP_RISE * k / 5))
            floor.append(f0 + (k >= 3)); kind.append(1)
        stair_runs.append(run)
    P = np.array(nodes); F = np.array(floor); K = np.array(kind)
    E = set()
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            if K[i] or K[j] or F[i] != F[j]:
                continue
            dxy = np.hypot(*(P[i, :2] - P[j, :2]))
            if dxy < step * 1.5 and not crosses_wall(P[i], P[j], F[i]):
                E.add((i, j))
    for run in stair_runs:                               # chain + land on the nearest floor node at each end
        E.update(zip(run[:-1], run[1:]))
        for end, f in ((run[0], F[run[0]]), (run[-1], F[run[-1]])):
            cand = np.where((K == 0) & (F == f))[0]
            dd = np.linalg.norm(P[cand] - P[end], axis=1)
            for c in cand[np.argsort(dd)[:2]]:
                E.add((min(end, c), max(end, c)))
    E = np.array(sorted(E))
    return P, F, K, E


def fig_multilevel(out):
    """Why: Fig. 3 of the milestone: the target representation, one PyG graph across floors, with PyG
    utilities applied to it.

    What: Builds the graph at `SCAN` and flags as frontier every floor node within 1.0 m (xy) of a
    tracker frontier voxel on its own floor. It builds a `Data` object with both edge directions,
    `edge_attr = [length, dz]` (dz negated for the reverse direction), `floor`, `is_frontier` and `x
    = [x, y, z, one-hot floor, frontier]` (7 columns). It finds the node nearest the robot's ground
    point, the 8-hop neighbourhood (`k_hop_subgraph`) and the floor-3 subgraph (`subgraph`), and
    counts stair edges (|dz| > 0.1 m). It draws the graph in 3-D (same-height edges grey, others
    violet, frontier nodes as yellow diamonds) beside a text box with the `Data` repr and those
    counts, and saves `fig3_multilevel_graph_pyg.png` at 170 dpi.

    Args:
        out: Output directory.

    Returns:
        path: Path of the saved PNG.
        data: The `torch_geometric.data.Data` object of the multi-level graph (CPU tensors).
    """
    P, F, K, E = build_multilevel(observed_free(SCAN))
    vox, _, pose, _ = tracker_frame(SCAN)
    vf = floor_of(vox[:, 2])
    # frontier flag: a floor node within 1.0 m (xy) of a frontier voxel on its own floor
    front = np.zeros(len(P), bool)
    for f in range(3):
        m = (F == f) & (K == 0)
        v = vox[vf == f, :2]
        if len(v):
            dd = np.linalg.norm(P[m, None, :2] - v[None], axis=2).min(1)
            front[np.where(m)[0][dd < 1.0]] = True
    dz = P[E[:, 1], 2] - P[E[:, 0], 2]
    length = np.linalg.norm(P[E[:, 1]] - P[E[:, 0]], axis=1)
    ei = torch.from_numpy(np.concatenate([E.T, E[:, ::-1].T], 1)).long()
    data = Data(pos=torch.from_numpy(P).float(), edge_index=ei,
                edge_attr=torch.from_numpy(np.stack([np.r_[length, length], np.r_[dz, -dz]], 1)).float(),
                floor=torch.from_numpy(F), is_frontier=torch.from_numpy(front),
                x=torch.from_numpy(np.c_[P, np.eye(3)[F], front]).float())
    # PyG utilities on it
    robot = int(np.argmin(np.linalg.norm(P - (pose[SCAN, :3] - [0, 0, S.SENSOR_HEIGHT]), axis=1)))
    sub_nodes, _, _, _ = k_hop_subgraph(robot, 8, data.edge_index, num_nodes=data.num_nodes)
    f3_ei, _ = subgraph(data.floor == 2, data.edge_index, relabel_nodes=True)
    stair_e = int((data.edge_attr[:, 1].abs() > 0.1).sum()) // 2

    fig = plt.figure(figsize=(13, 5.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.9, 1.0], wspace=0.0, left=0.0, right=0.99, top=0.88, bottom=0.04)
    ax = fig.add_subplot(gs[0], projection="3d", computed_zorder=False)
    draw_scene(ax, alpha=0.07)
    same = np.abs(dz) < 0.05
    seg = np.stack([P[E[:, 0]], P[E[:, 1]]], 1)
    ax.add_collection3d(Line3DCollection(seg[same], colors=MUTED, linewidths=0.6))
    ax.add_collection3d(Line3DCollection(seg[~same], colors=VIOLET, linewidths=2.0))
    for f in range(3):
        m = (F == f) & (K == 0) & ~front
        ax.scatter(*P[m].T, s=10, c=FLOOR_COLORS[f], depthshade=False, linewidths=0)
    ax.scatter(*P[K == 1].T, s=18, c=VIOLET, depthshade=False, linewidths=0)
    ax.scatter(*P[front].T, s=46, marker="D", c=YELLOW, edgecolors=INK, linewidths=0.6, depthshade=False)
    ax.scatter(*P[robot], s=80, c=INK, edgecolors="white", linewidths=1.2, depthshade=False)
    style3d(ax, (-8.5, 8.5), (-5.5, 5.5), (0, 9.6), elev=16, azim=-72, zoom=1.15)
    h = [plt.Line2D([], [], ls="", marker="o", ms=5, color=c, label=f"floor {i + 1} node") for i, c in enumerate(FLOOR_COLORS)]
    h += [plt.Line2D([], [], color=VIOLET, lw=2, marker="o", ms=4, label="stair edges / nodes (Δz ≠ 0)"),
          plt.Line2D([], [], ls="", marker="D", ms=6, mfc=YELLOW, mec=INK, label="frontier node"),
          plt.Line2D([], [], ls="", marker="o", ms=7, color=INK, label="robot")]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(0.0, 0.97), fontsize=8, frameon=False)

    ax2 = fig.add_subplot(gs[1])
    rep = re.split(r"(?<=\]), ", repr(data)[5:-1])
    text_box(ax2, ["data = Data("] + [f"  {f}," for f in rep] + [")", "",
                   "x          [x, y, z, one-hot floor, frontier]",
                   "edge_attr  [length, Δz]   (stairs: Δz ≠ 0)", "",
                   f"stair edges:          {stair_e}",
                   f"k_hop_subgraph(robot, 8): {len(sub_nodes)} nodes,",
                   f"   floors {sorted(int(v) for v in set(F[sub_nodes.numpy()] + 1))}",
                   f"subgraph(floor == 3): {int((F == 2).sum())} nodes, {f3_ei.shape[1] // 2} edges"],
             "One graph across floors, in PyG")
    fig.suptitle("Target: a multi-level navigation graph (nodes per floor, stairs as Δz edges)", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.text(0.01, 0.015, "Prototype on the 3-storey Isaac scene at the same moment as Fig. 2: nodes on a 1.2 m lattice over the floor surfaces where the voxel map has "
             "seen free space; frontier = node within 1 m of a frontier voxel.\nNext: sample the nodes from the live elevation map instead of the known floor heights.",
             fontsize=8, color=INK2)
    p = os.path.join(out, "fig3_multilevel_graph_pyg.png"); fig.savefig(p, dpi=170); plt.close(fig)
    return p, data


def main():
    """Why: Entry point that makes all three milestone figures.

    What: Parses `--out`, creates the directory, calls `fig_hm3d`, `fig_frontiers` and
    `fig_multilevel` in order and prints each figure's path and, for Figs. 1 and 3, the `Data`
    object.

    Outputs:
        --out directory: `fig1_hm3d_to_pyg.png`, `fig2_multifloor_frontiers.png`,
            `fig3_multilevel_graph_pyg.png`.
    """
    ap = argparse.ArgumentParser()
    # Directory the three PNG figures are written to (created if missing).
    ap.add_argument("--out", default="results/cs224w_milestone")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    p1, d1 = fig_hm3d(a.out); print(p1, d1)
    p2 = fig_frontiers(a.out); print(p2)
    p3, d3 = fig_multilevel(a.out); print(p3, d3)


if __name__ == "__main__":
    main()
