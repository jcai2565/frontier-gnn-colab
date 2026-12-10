"""Tables and figures from the experiment logs (``experiments/run.py`` jsonl rows, ``train_gnn.py`` curves).

    python experiments/summarize.py --runs ~/runs --ckpt ~/ckpt --cache ~/vlm_cache/17DRP5sb8fy --out ~/runs/report

Writes ``results.md`` (success / SPL with 95% bootstrap CIs, same episodes for every policy)
and PNG figures for the blog post.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

# reference palette (dataviz skill), light mode
SURFACE, INK, INK2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GRAY = "#9c9c9c"

NICE = {"nearest": "Nearest frontier", "frontier": "Library frontier score", "frontier+vlm": "Library score + VLM",
        "expert": "Expert (sees the map)", "expert-eps0.2": "Expert, 20% random"}
FAMILY = {"nearest": GRAY, "frontier": GRAY, "frontier+vlm": BLUE, "expert": INK2}


GRAPH_TAG = {"gs": " · rarefied", "full": " · full graph"}


def nice(p: str) -> str:
    p, _, g = p.partition("@")
    tag = GRAPH_TAG.get(g, "")
    if p in NICE:
        return NICE[p] + tag
    if p.startswith("gnn-"):
        parts = p[4:].split("_")          # arch[_arm]_round, e.g. gcn_gs_r1
        arch, rnd = parts[0], parts[-1]
        a = {"gatv2": "GATv2", "gcn": "GCN", "sage": "GraphSAGE", "mlp": "MLP (no graph)",
             "gatv2novlm": "GATv2, no VLM"}.get(arch, arch)
        rl = {"r1": "", "r0": " (round 0)", "r1cap": " (round 1, capped)"}.get(rnd, f" ({rnd})")
        return f"{a}{rl}" + tag
    return p + tag


def color(p: str) -> str:
    p = p.partition("@")[0]
    if p in FAMILY:
        return FAMILY[p]
    if "novlm" in p or "mlp" in p:
        return AQUA
    return ORANGE


def load(path: str, tag_graph: bool = False) -> list[dict]:
    """Rows of a jsonl; with ``tag_graph`` the policy name gets @gs / @full for its decision graph."""
    if not os.path.exists(path):
        return []
    with open(path) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    if tag_graph:
        for r in rows:
            r["policy"] += "@gs" if r.get("graph") == "rarefied" else "@full"
    return rows


def boot_ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def table(rows: list[dict], noise: float | None) -> list[dict]:
    """One line per (scorer, policy) at the given mock noise (non-VLM policies are noise-free)."""
    groups = defaultdict(list)
    for r in rows:
        if noise is not None and r.get("scorer") == "mock" and r.get("noise") is not None and abs(r["noise"] - noise) > 1e-6:
            continue
        groups[(r.get("scorer", "none"), r["policy"])].append(r)
    out = []
    for (scorer, pol), rs in groups.items():
        s = boot_ci([r["success"] for r in rs])
        spl = boot_ci([r["spl"] for r in rs])
        out.append({"scorer": scorer, "policy": pol, "n": len(rs), "success": s, "spl": spl,
                    "travelled": float(np.mean([r["travelled"] for r in rs])),
                    "vlm_requests": float(np.mean([r.get("vlm_requests", 0) for r in rs]))})
    return sorted(out, key=lambda t: -t["spl"][0])


def fmt(t) -> str:
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def md_table(title: str, lines: list[dict]) -> str:
    s = [f"### {title}", "", "| policy | VLM | n | success [95% CI] | SPL [95% CI] | path (m) | VLM calls/ep |",
         "|---|---|---|---|---|---|---|"]
    for t in lines:
        s.append(f"| {nice(t['policy'])} | {t['scorer']} | {t['n']} | {fmt(t['success'])} | {fmt(t['spl'])} | "
                 f"{t['travelled']:.1f} | {t['vlm_requests']:.1f} |")
    return "\n".join(s) + "\n"


# ──────────────────────────────────────────────────────────────────────────────
#  Figures
# ──────────────────────────────────────────────────────────────────────────────

def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_spl_dots(panels: list[tuple[str, list[dict]]], path: str, metric: str = "spl", xlabel: str = "SPL"):
    import matplotlib.pyplot as plt
    n = max(len(p[1]) for p in panels)
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 0.42 * n + 1.3), facecolor=SURFACE,
                             squeeze=False)
    for ax, (title, lines) in zip(axes[0], panels):
        style(ax)
        ax.yaxis.grid(False)
        lines = sorted(lines, key=lambda t: t[metric][0])
        for i, t in enumerate(lines):
            m, lo, hi = t[metric]
            ax.plot([lo, hi], [i, i], color=color(t["policy"]), lw=2, solid_capstyle="round")
            ax.plot([m], [i], "o", ms=8, color=color(t["policy"]), mec=SURFACE, mew=2)
            ax.text(hi + 0.01, i, f"{m:.2f}", va="center", fontsize=8.5, color=INK2)
        ax.set_yticks(range(len(lines)))
        ax.set_yticklabels([nice(t["policy"]) + ("" if t["scorer"] in ("mock", "none") else f" [{t['scorer']}]")
                            for t in lines], color=INK, fontsize=9.5)
        ax.set_xlim(0, 1.08)
        ax.set_xlabel(xlabel + "  (dot = mean, bar = 95% bootstrap CI)", color=INK2, fontsize=9)
        ax.set_title(title, color=INK, fontsize=11, loc="left", pad=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def fig_noise(rows: list[dict], path: str, title: str):
    """SPL vs mock VLM noise for the policies that ran at several noise levels; others as flat reference lines."""
    import matplotlib.pyplot as plt
    by = defaultdict(lambda: defaultdict(list))
    ref = defaultdict(list)
    for r in rows:
        if r.get("scorer") == "mock":
            by[r["policy"]][r["noise"]].append(r["spl"])
        else:
            ref[r["policy"]].append(r["spl"])
    fig, ax = plt.subplots(figsize=(6.4, 3.8), facecolor=SURFACE)
    style(ax)
    n_series = 0
    for pol, d in by.items():
        lv = sorted(d)
        if len(lv) < 2 or pol.startswith("expert"):
            continue
        n_series += 1
        ys = [boot_ci(d[l]) for l in lv]
        c = color(pol)
        ax.fill_between(lv, [y[1] for y in ys], [y[2] for y in ys], color=c, alpha=0.12, lw=0)
        ax.plot(lv, [y[0] for y in ys], "-o", color=c, lw=2, ms=8, mec=SURFACE, mew=2, label=nice(pol))
        ax.text(lv[-1] + 0.008, ys[-1][0], nice(pol), va="center", fontsize=9, color=INK)
    refs = []
    for pol in ("frontier", "nearest"):
        if pol in ref:
            v = float(np.mean(ref[pol]))
            ax.axhline(v, color=GRAY, lw=1.2, ls="--")
            refs.append((pol, v))
    ax.set_xlabel("mock VLM score noise (std. dev.)", color=INK2, fontsize=9)
    ax.set_ylabel("SPL", color=INK2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=11, loc="left", pad=10)
    if n_series >= 2:
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    lv_all = sorted({l for d in by.values() for l in d})
    ax.set_xlim(lv_all[0] - 0.01, lv_all[-1] + 0.12)
    for pol, v in refs:
        ax.text(lv_all[-1] + 0.115, v, nice(pol) + " (no VLM)", fontsize=8, color=INK2, ha="right", va="bottom")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def fig_curves(ckpt_dir: str, rnd: str, path: str, arm: str = ""):
    import matplotlib.pyplot as plt
    order = [("gatv2", ORANGE), ("gcn", BLUE), ("sage", VIOLET), ("mlp", AQUA), ("gatv2novlm", YELLOW)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), facecolor=SURFACE)
    found = False
    for arch, c in order:
        p = os.path.join(ckpt_dir, f"{arch}_{arm + '_' if arm else ''}{rnd}.pt.json")
        if not os.path.exists(p):
            continue
        found = True
        cv = json.load(open(p))["curves"]
        ep = [x["epoch"] + 1 for x in cv]
        for ax, k in zip(axes, ("val_top1", "val_regret")):
            ax.plot(ep, [x[k] for x in cv], color=c, lw=2, label=nice(f"gnn-{arch}_r1"))
    if not found:
        plt.close(fig)
        return
    for ax, (k, lab) in zip(axes, (("val_top1", "agreement with expert (top-1)"),
                                   ("val_regret", "regret: extra expert cost of the pick (m)"))):
        style(ax)
        ax.set_xlabel("epoch", color=INK2, fontsize=9)
        ax.set_title(lab, color=INK, fontsize=10.5, loc="left")
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def fig_claude(cache: str, path: str, scores_file: str = "scores.json", who: str = "Claude") -> list[str]:
    """Claude's best-heading score at each viewpoint vs the true geodesic distance to the goal."""
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr
    vp = json.load(open(os.path.join(cache, "viewpoints.json")))
    sc = json.load(open(os.path.join(cache, scores_file)))["scores"]
    goals = list(sc)
    fig, axes = plt.subplots(1, len(goals), figsize=(2.6 * len(goals), 2.9), facecolor=SURFACE, sharey=True)
    lines = ["| goal | viewpoints | Spearman ρ (score vs distance) |", "|---|---|---|"]
    for ax, g in zip(np.atleast_1d(axes), goals):
        xs, ys = [], []
        for v in vp["viewpoints"]:
            s = sc[g].get(str(v["id"]))
            if s and np.isfinite(v["geodesic"][g]) and any(s):
                xs.append(v["geodesic"][g])
                ys.append(max(x["score"] for x in s if x))
        rho = spearmanr(xs, ys)[0]
        lines.append(f"| {g} | {len(xs)} | {rho:.2f} |")
        style(ax)
        ax.scatter(xs, ys, s=14, color=BLUE, alpha=0.55, lw=0)
        ax.set_title(f"{g.replace('_', ' ')}   ρ = {rho:.2f}", color=INK, fontsize=10, loc="left")
        ax.set_xlabel("geodesic distance to goal (m)", color=INK2, fontsize=8.5)
    np.atleast_1d(axes)[0].set_ylabel(f"{who}'s score (best view)", color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="~/runs")
    ap.add_argument("--ckpt", default="~/ckpt")
    ap.add_argument("--cache", default="~/vlm_cache/17DRP5sb8fy")
    ap.add_argument("--noise", type=float, default=0.1, help="mock noise level for the main tables")
    ap.add_argument("--out", default="~/runs/report")
    ap.add_argument("--v2", action="store_true", help="runs2 layout (full vs rarefied graph, SigLIP)")
    args = ap.parse_args()
    runs, out = os.path.expanduser(args.runs), os.path.expanduser(args.out)
    os.makedirs(out, exist_ok=True)

    hab_siglip = []
    if args.v2:   # runs2 layout: both decision graphs (full, rarefied), Claude and SigLIP pre-scored
        arms = ("gs", "full")
        sim = sum([load(f"{runs}/sim2d_{k}_{a}.jsonl", True) for k in ("baselines", "gnn") for a in arms], [])
        hab = sum([load(f"{runs}/hab_{k}_{a}.jsonl", True) for k in ("base", "gnn") for a in arms], [])
        hab_mock = [r for r in hab if r.get("scorer") in ("mock", "none")]
        hab_pre = [r for r in hab if r.get("scorer") == "prescored"]
        hab_siglip = [r for r in hab if r.get("scorer") == "prescored-siglip"]
    else:
        sim = load(f"{runs}/sim2d_baselines.jsonl") + load(f"{runs}/sim2d_gnn.jsonl")
        hab_mock = load(f"{runs}/habitat_mock.jsonl") + load(f"{runs}/habitat_gnn_mock.jsonl")
        hab_pre = load(f"{runs}/habitat_prescored.jsonl") + load(f"{runs}/habitat_gnn_prescored.jsonl")
    # non-VLM baselines are scorer-independent: show them next to the Claude / SigLIP rows too
    no_vlm = [r for r in hab_mock if r["policy"].partition("@")[0] in ("nearest", "frontier", "expert")]
    hab_claude = hab_pre + no_vlm
    hab_sig = hab_siglip + no_vlm if hab_siglip else []

    md = ["# Results", ""]
    panels = []
    for title, rows in ((f"2-D floor plans, mock VLM (noise {args.noise})", sim),
                        (f"Habitat MP3D, mock VLM (noise {args.noise})", hab_mock),
                        ("Habitat MP3D, Claude scores", hab_claude),
                        ("Habitat MP3D, SigLIP scores", hab_sig)):
        if rows:
            t = table(rows, args.noise)
            md.append(md_table(title, t))
            panels.append((title, t))
    if args.v2:   # robustness check, kept out of the main figure: round 1 retrained with --max-per-episode
        cap = sum([load(f"{runs}/sim2d_gnn_{a}_cap.jsonl", True) for a in arms], [])
        r1 = [r for r in sim if r["policy"].startswith("gnn-") and "_r1@" in r["policy"]]
        if cap:
            md.append(md_table(f"2-D, round 1 with vs without the per-episode cap (noise {args.noise})",
                               table(cap + r1, args.noise)))
    if panels:
        fig_spl_dots(panels, f"{out}/fig_spl.png")
        fig_spl_dots(panels, f"{out}/fig_success.png", "success", "success rate")
    if hab_mock:
        per_goal = defaultdict(list)
        for r in hab_pre + hab_siglip + [r for r in hab_mock
                                          if r.get("noise") is None or abs(r["noise"] - args.noise) < 1e-6]:
            per_goal[r["goal"]].append(r)
        md.append("### Habitat SPL per goal\n")
        pols = sorted({(r.get("scorer"), r["policy"]) for rs in per_goal.values() for r in rs})
        md.append("| goal | " + " | ".join(f"{nice(p)} [{s}]" for s, p in pols) + " |")
        md.append("|---|" + "---|" * len(pols))
        for g, rs in sorted(per_goal.items()):
            cells = []
            for s, p in pols:
                v = [r["spl"] for r in rs if r["policy"] == p and r.get("scorer") == s]
                cells.append(f"{np.mean(v):.2f} (n={len(v)})" if v else "–")
            md.append(f"| {g} | " + " | ".join(cells) + " |")
        md.append("")
    if sim:
        fig_noise(sim, f"{out}/fig_noise_2d.png", "2-D: how much does VLM quality matter?")
    if hab_mock:
        fig_noise(hab_mock, f"{out}/fig_noise_habitat.png", "Habitat: how much does VLM quality matter?")
    ck = os.path.expanduser(args.ckpt)
    for rnd in ("r0", "r1", "r1cap"):
        for arm in (("gs", "full") if args.v2 else ("",)):
            fig_curves(ck, rnd, f"{out}/fig_train_{arm + '_' if arm else ''}{rnd}.png", arm)
        lines = ["| model | params | train decisions | best val regret (m) | best val top-1 |", "|---|---|---|---|---|"]
        for p in sorted(glob.glob(f"{ck}/*_{rnd}.pt.json")):
            j = json.load(open(p))
            b = min(j["curves"], key=lambda c: c["val_regret"])
            lines.append(f"| {nice('gnn-' + os.path.basename(p)[:-8])} | {j['cfg']['params']} | {j['cfg']['n_train']} | "
                         f"{b['val_regret']:.3f} | {b['val_top1']:.3f} |")
        if len(lines) > 2:
            md += [f"### Imitation learning, round {rnd}", ""] + lines + [""]
    cache = os.path.expanduser(args.cache)
    if os.path.exists(os.path.join(cache, "scores.json")):
        md += ["### Does Claude's score track distance to the goal?", ""] + fig_claude(cache, f"{out}/fig_claude.png") + [""]
        if os.path.exists(os.path.join(cache, "scores_siglip.json")):
            md += ["### Does SigLIP's score track distance to the goal?", ""] + fig_claude(
                cache, f"{out}/fig_siglip.png", "scores_siglip.json", "SigLIP") + [""]
        u = os.path.join(cache, "usage.json")
        if os.path.exists(u):
            md.append(f"Pre-scoring cost (Batches API): ~${json.load(open(u))['approx_usd_batch']:.2f}\n")
    with open(f"{out}/results.md", "w") as f:
        f.write("\n".join(md))
    print("\n".join(md))
    print(f"\nfigures in {out}")


if __name__ == "__main__":
    main()
