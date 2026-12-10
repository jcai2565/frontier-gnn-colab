"""Curated figures for the CS224W blog post, from the slim result rows in docs/cs224w/data.

    python scripts/cs224w/blog_figures.py            # -> docs/cs224w/figures/fig*.png

Colour follows the method everywhere: blue = GNN student (GATv2, DAgger round 1), orange = the library's
hand-tuned frontier score + VLM, aqua = the student without VLM inputs, gray = reference baselines.
Marker shape follows the decision graph: filled circle = rarefied graph G_s, hollow square = full nav-graph.
Every interval is a 95% bootstrap CI over episodes. 2-D episodes are not reproducible run to run (GPU graph
builder), so comparisons are unpaired: gaps under ~0.04 SPL are noise.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "docs", "cs224w")
# reference palette (dataviz skill), light mode; slots 1-3 validate all-pairs for CVD
SURFACE, INK, INK2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "savefig.facecolor": SURFACE,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK})


def load(name: str) -> list[dict]:
    with open(os.path.join(ROOT, "data", name)) as f:
        return [json.loads(l) for l in f if l.strip()]


def ci(x, n: int = 2000, seed: int = 0):
    x = np.asarray(x, float)
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def pick(rows, policy, scorer=None, noise="any"):
    out = [r for r in rows if r["policy"] == policy and (scorer is None or r.get("scorer") == scorer)
           and (noise == "any" or (r.get("noise") is not None and abs(r["noise"] - noise) < 1e-6))]
    assert out, (policy, scorer, noise)
    return [r["spl"] for r in out]


def style(ax, xgrid=True):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, labelsize=9.5)
    ax.xaxis.grid(False)
    ax.yaxis.grid(False)
    if xgrid:
        ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def dot(ax, y, stats, color, marker="o", hollow=False, label=None, ms=8):
    m, lo, hi = stats
    ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
    ax.plot([m], [y], marker, ms=ms, color=SURFACE if hollow else color, mec=color if hollow else SURFACE,
            mew=2 if hollow else 1.5, zorder=3, label=label)


# ──────────────────────────────────────────────────────────────────────────────

def fig_headline(out):
    """2-D and Habitat SPL for every method on both decision graphs (oracle VLM, noise 0.1)."""
    sim = {a: load(f"sim2d_gnn_{a}.jsonl") + load(f"sim2d_baselines_{a}.jsonl") for a in ("gs", "full")}
    hab = {a: load(f"hab_gnn_{a}.jsonl") + load(f"hab_base_{a}.jsonl") for a in ("gs", "full")}
    methods = [  # label, color, policy template, scorer, noise
        ("Expert (sees the map)", GRAY, "expert", "none", "any"),
        ("GNN student (GATv2)", BLUE, "gnn-gatv2_{a}_r1", "mock", 0.1),
        ("GNN student, no VLM inputs", AQUA, "gnn-gatv2novlm_{a}_r1", "mock", 0.1),
        ("Library score + VLM", ORANGE, "frontier+vlm", "mock", 0.1),
        ("Library score, no VLM", GRAY, "frontier", "none", "any"),
        ("Nearest frontier", GRAY, "nearest", "none", "any"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for ax, (title, data) in zip(axes, (("2-D floor plans (200 episodes)", sim),
                                        ("Habitat MP3D, zero-shot from 2-D (250 episodes)", hab))):
        style(ax)
        for i, (lab, c, pol, sc, nz) in enumerate(methods):
            y = len(methods) - 1 - i
            for a, dy, hollow in (("gs", 0.14, False), ("full", -0.14, True)):
                s = ci(pick(data[a], pol.format(a=a), sc, nz))
                dot(ax, y + dy, s, c, "s" if hollow else "o", hollow)
                if c in (BLUE, ORANGE):
                    ax.text(s[2] + 0.012, y + dy, f"{s[0]:.2f}", va="center", fontsize=8.5, color=INK2)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.set_xlim(0.3, 0.92)
        ax.set_xlabel("SPL (success weighted by path length)", fontsize=9)
    axes[0].set_yticks(range(len(methods)))
    axes[0].set_yticklabels([m[0] for m in methods][::-1])
    h = [plt.Line2D([], [], marker="o", ls="", ms=8, color=INK2, mec=SURFACE, label="rarefied graph G_s (~15 nodes)"),
         plt.Line2D([], [], marker="s", ls="", ms=8, mfc=SURFACE, mec=INK2, mew=2, label="full nav-graph (~120-200 nodes)")]
    fig.legend(handles=h, loc="upper left", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.005, 0.905))
    fig.suptitle("A 35k-parameter GNN student beats the hand-tuned score in 2-D and ties it in Habitat on G_s",
                 x=0.01, ha="left", fontsize=12, color=INK, y=0.985)
    fig.text(0.01, 0.915, "Oracle VLM scores with noise 0.1. Dot = mean, bar = 95% bootstrap CI.",
             fontsize=9, color=INK2)
    fig.subplots_adjust(left=0.19, right=0.98, top=0.77, bottom=0.13, wspace=0.08)
    fig.savefig(os.path.join(out, "fig1_headline.png"), dpi=200)
    plt.close(fig)


def fig_noise(out):
    """How SPL degrades as the VLM gets noisier, rarefied graph: 2-D sweep and Habitat."""
    sim = load("sim2d_gnn_gs.jsonl") + load("sim2d_baselines_gs.jsonl")
    hab = load("hab_gnn_gs.jsonl") + load("hab_base_gs.jsonl")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    for ax, (title, rows, levels) in zip(axes, (("2-D floor plans", sim, (0.0, 0.1, 0.2, 0.3)),
                                                ("Habitat MP3D (zero-shot)", hab, (0.1, 0.3)))):
        style(ax, xgrid=False)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        # noise-free references: they never read the VLM, so pool every noise level they ran at
        refs = {p: ci(pick(rows, p))[0] for p in ("gnn-gatv2novlm_gs_r1", "frontier")}
        upper = max(refs, key=refs.get)
        for pol, c, lab in (("gnn-gatv2novlm_gs_r1", AQUA, "student, no VLM"), ("frontier", GRAY, "library, no VLM")):
            m, lo, hi = ci(pick(rows, pol))
            ax.axhspan(lo, hi, color=c, alpha=0.12, lw=0)
            ax.axhline(m, color=c, lw=1.5, ls=(0, (4, 3)))
            up = pol == upper   # the higher reference is labelled above its line, the lower one below
            ax.text(0.31, m + (0.004 if up else -0.004), lab, va="bottom" if up else "top", fontsize=8.5, color=INK2)
        for pol, c, lab, up in (("gnn-gatv2_gs_r1", BLUE, "GNN student", True),
                                ("frontier+vlm", ORANGE, "library + VLM", False)):
            st = [ci(pick(rows, pol, "mock", n)) for n in levels]
            ms = [s[0] for s in st]
            ax.fill_between(levels, [s[1] for s in st], [s[2] for s in st], color=c, alpha=0.15, lw=0)
            ax.plot(levels, ms, "-o", color=c, lw=2, ms=7, mec=SURFACE, mew=1.5)
            ax.text(levels[-1] - 0.005, ms[-1] + (0.008 if up else -0.008), lab, ha="right",
                    va="bottom" if up else "top", fontsize=9, color=INK, fontweight="bold")
        ax.set_xlim(-0.01, 0.42)
        ax.set_xticks([0, 0.1, 0.2, 0.3])
        ax.set_xlabel("noise added to the oracle VLM score (std. dev.)", fontsize=9)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.spines["bottom"].set_visible(True)
    axes[0].set_ylabel("SPL", fontsize=9)
    fig.suptitle("Noisy VLM scores drag the hand-tuned score below its own no-VLM baseline; "
                 "the GNN student never drops below its own", x=0.01, ha="left", fontsize=11.5, color=INK, y=0.985)
    fig.text(0.01, 0.905, "Rarefied graph G_s. Line = mean, band = 95% CI; dashed = the same method without VLM "
             "inputs. In Habitat neither method degrades between noise 0.1 and 0.3.", fontsize=9, color=INK2)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.8, bottom=0.14, wspace=0.1)
    fig.savefig(os.path.join(out, "fig2_noise.png"), dpi=200)
    plt.close(fig)


def fig_vlm_source(out):
    """Habitat SPL by where the VLM scores come from, rarefied graph."""
    rows = load("hab_gnn_gs.jsonl") + load("hab_base_gs.jsonl")
    sources = [("Oracle + noise 0.1\n(upper bound)", "mock", 0.1), ("Claude\n(pre-scored views)", "prescored", "any"),
               ("SigLIP\n(local, free)", "prescored-siglip", "any")]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    style(ax)
    for pol, c, lab in (("gnn-gatv2novlm_gs_r1", AQUA, "student, no VLM"), ("frontier", GRAY, "library, no VLM")):
        m = np.mean(pick(rows, pol))
        ax.axvline(m, color=c, lw=1.5, ls=(0, (4, 3)), zorder=1)
        ax.text(m + 0.002, len(sources) - 0.45, lab, ha="left", fontsize=8.5, color=INK2)
    for i, (lab, sc, nz) in enumerate(sources):
        y = len(sources) - 1 - i
        for pol, c, dy, mk in (("gnn-gatv2_gs_r1", BLUE, 0.12, "o"), ("frontier+vlm", ORANGE, -0.12, "D")):
            s = ci(pick(rows, pol, sc, nz))
            dot(ax, y + dy, s, c, mk)
            ax.text(s[2] + 0.008, y + dy, f"{s[0]:.2f}", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(sources)))
    ax.set_yticklabels([s[0] for s in sources][::-1])
    ax.set_ylim(-0.6, len(sources) - 0.2)
    ax.set_xlim(0.40, 0.66)
    ax.set_xlabel("SPL in Habitat (250 episodes, rarefied graph)", fontsize=9)
    h = [plt.Line2D([], [], marker="o", ls="", ms=8, color=BLUE, mec=SURFACE, label="GNN student"),
         plt.Line2D([], [], marker="D", ls="", ms=7, color=ORANGE, mec=SURFACE, label="library score + VLM")]
    ax.legend(handles=h, loc="lower right", frameon=False, fontsize=9)
    fig.suptitle("Claude's scores are worth 0.06-0.08 SPL more than SigLIP's", x=0.01, ha="left", fontsize=12,
                 color=INK, y=0.985)
    fig.text(0.01, 0.89, "Habitat, rarefied graph. With SigLIP the student does no better than with no VLM at all "
             "(dashed lines).", fontsize=9, color=INK2)
    fig.subplots_adjust(left=0.18, right=0.98, top=0.84, bottom=0.15)
    fig.savefig(os.path.join(out, "fig3_vlm_source.png"), dpi=200)
    plt.close(fig)


def fig_dagger(out):
    """Offline regret on held-out expert states vs closed-loop SPL, GATv2 on the rarefied graph."""
    off = json.load(open(os.path.join(ROOT, "data", "offline_heldout.json")))
    sim = load("sim2d_gnn_gs.jsonl") + load("sim2d_gnn_gs_cap.jsonl")
    variants = [("Round 0: expert data only", "gatv2_gs_r0"),
                ("Round 1: + DAgger, 30 decisions/episode cap", "gatv2_gs_r1cap"),
                ("Round 1: + DAgger", "gatv2_gs_r1")]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3), sharey=True)
    for ax in axes:
        style(ax)
    for i, (lab, key) in enumerate(variants):
        y = len(variants) - 1 - i
        o = off[key]
        dot(axes[0], y, (o["regret"], *o["ci"]), BLUE)
        axes[0].text(o["ci"][1] + 0.01, y, f"{o['regret']:.2f} m", va="center", fontsize=8.5, color=INK2)
        s = ci(pick(sim, "gnn-" + key, "mock", 0.1))
        dot(axes[1], y, s, BLUE)
        axes[1].text(s[2] + 0.006, y, f"{s[0]:.2f}", va="center", fontsize=8.5, color=INK2)
    axes[0].set_yticks(range(len(variants)))
    axes[0].set_yticklabels([v[0] for v in variants][::-1])
    axes[0].set_xlim(0.4, 0.95)
    axes[0].set_xlabel("offline regret on held-out expert states (m)  ← better", fontsize=9)
    axes[0].set_title("What the validation loss sees", loc="left", fontsize=10.5, color=INK)
    axes[1].set_xlim(0.5, 0.7)
    axes[1].set_xticks([0.5, 0.55, 0.6, 0.65, 0.7])
    axes[1].set_xlabel("closed-loop SPL, 2-D (200 episodes)  better →", fontsize=9)
    axes[1].set_title("What happens when the student drives", loc="left", fontsize=10.5, color=INK)
    axes[0].set_ylim(-0.5, len(variants) - 0.5)
    fig.suptitle("Offline regret says DAgger hurt; closed-loop driving says it did not", x=0.01, ha="left",
                 fontsize=12, color=INK, y=0.985)
    fig.text(0.01, 0.875, "GATv2 on the rarefied graph. Held-out set: 300 new expert episodes (5,047 decisions) "
             "that no model trained or validated on.", fontsize=9, color=INK2)
    fig.subplots_adjust(left=0.3, right=0.98, top=0.72, bottom=0.2, wspace=0.08)
    fig.savefig(os.path.join(out, "fig4_dagger.png"), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "figures"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for f in (fig_headline, fig_noise, fig_vlm_source, fig_dagger):
        f(args.out)
        print("wrote", f.__name__)


if __name__ == "__main__":
    main()
