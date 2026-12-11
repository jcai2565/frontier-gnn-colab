"""Render the blog's tables as PNG images (Medium has no tables).

    python scripts/cs224w/render_tables.py --out docs/cs224w/figures/tables

Plain layout: bold header, thin grey rules, text wrapped per column, 300 dpi on white. Add new tables to TABLES.
"""
from __future__ import annotations

import argparse
import os
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, RULE = "#191919", "#444444", "#d4d4d4"

# name -> (column headers, column widths in characters, rows, columns to right-align)
TABLES = {
    "tab1_decision_sets": (
        ["Set", "Episodes", "Who drives", "Decisions", "Used for"],
        [16, 9, 34, 10, 34],
        [["Round 0", "3,000", "The expert (a random group 20% of the time, for variety)", "57,373",
          "Training; every 10th episode held out to pick the best epoch"],
         ["Round 1 (DAgger)", "1,499", "Our round-0 GATv2 student, labelled by the expert", "64,846",
          "Training, round 1"],
         ["Held-out test", "300", "The expert, on fresh maps", "5,047",
          "Offline evaluation only; never used for any choice"]],
        {1, 3},
    ),
    "tab2_node_features": (
        ["Feature", "Meaning"],
        [32, 62],
        [["rel_x, rel_y, rel_dist", "Where the node is, relative to the robot (units of 10 m)"],
         ["is_frontier, is_free", "Node type"],
         ["vlm_best_value, vlm_mean_value", "How likely the goal is, from the best and the average scored view near the node"],
         ["vlm_best_cos, vlm_best_sin", "Direction of the best-scored view"],
         ["vlm_best_conf, vlm_observed", "The scorer's confidence; whether any view near the node was scored"],
         ["exploration", "The graph library's hand-tuned information-gain score"],
         ["vlm_goal", "The graph library's VLM score, spread over the graph"],
         ["graph_dist, reachable", "Path length from the robot along the graph; whether the node is reachable at all"],
         ["is_candidate", "Whether the node can be chosen"]],
        set(),
    ),
    "tab3_parameters": (
        ["Model", "Parameters"],
        [22, 12],
        [["GATv2", "35,393"], ["GraphSAGE", "34,625"], ["GCN", "22,337"], ["MLP (no graph)", "9,473"]],
        {1},
    ),
}


def render(headers, widths, rows, right, path, fontsize=11, dpi=300):
    char_w = fontsize * 0.56 / 72          # inches per character, roughly (DejaVu Sans)
    line_h = fontsize * 1.45 / 72          # inches per line
    pad_x, pad_y = 0.12, 0.09
    col_w = [w * char_w + 2 * pad_x for w in widths]
    wrapped = [[textwrap.wrap(str(c), w) or [""] for c, w in zip(r, widths)] for r in [headers] + rows]
    row_h = [max(len(c) for c in r) * line_h + 2 * pad_y for r in wrapped]
    W, H = sum(col_w), sum(row_h)
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    y = 0.0
    for i, (r, h) in enumerate(zip(wrapped, row_h)):
        x = 0.0
        for j, (lines, w) in enumerate(zip(r, col_w)):
            ha = "right" if j in right else "left"
            tx = x + w - pad_x if ha == "right" else x + pad_x
            for k, line in enumerate(lines):
                ax.text(tx, y + pad_y + (k + 0.78) * line_h, line, ha=ha, va="baseline", fontsize=fontsize,
                        color=INK if i == 0 or j == 0 else INK2, fontweight="bold" if i == 0 else "normal",
                        family="DejaVu Sans")
            x += w
        y += h
        ax.plot([0, W], [y, y], color=INK if i == 0 else RULE, lw=1.2 if i == 0 else 0.8)
    fig.savefig(path, dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="docs/cs224w/figures/tables")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name, (headers, widths, rows, right) in TABLES.items():
        if a.only and name not in a.only:
            continue
        render(headers, widths, rows, right, os.path.join(a.out, f"{name}.png"))
        print(name)


if __name__ == "__main__":
    main()
