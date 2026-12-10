"""Offline regret of every G_s student on expert decisions from seeds no model trained or validated on.

    python experiments/run.py --env sim2d --graph rarefied --policies expert-eps0.2 --seeds 200000:200300 \
        --scorer mock --noise-range 0 0.3 --record-dir ~/data/il2/gs/heldout --workers 5 --out heldout.jsonl
    python scripts/cs224w/offline_regret.py --data ~/data/il2/gs/heldout --ckpt ~/ckpt2 --out offline_heldout.json

Why a fresh set: ``train_gnn.py`` splits by file index, and the index of a round-0 file shifts once round-1 files
are added, so each round's validation set overlaps the other rounds' training sets. Regret is the expert cost of
the student's top pick minus the cheapest candidate (m); the CI resamples whole episodes.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from vlm_frontier.gnn import FrontierGNN, load_decisions  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--arm", default="gs")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ck_dir = os.path.expanduser(args.ckpt)
    sets = {v: load_decisions([args.data], use_vlm=v) for v in (True, False)}
    rng = np.random.default_rng(0)
    out = {}
    for path in sorted(glob.glob(f"{ck_dir}/*_{args.arm}_r*.pt")):
        name = os.path.basename(path)[:-3]
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ck["cfg"]
        graphs, names = sets[cfg["use_vlm"]]
        assert names == cfg["input_names"], (name, names, cfg["input_names"])
        m = FrontierGNN(len(names), cfg["hidden"], cfg["layers"], cfg["arch"])
        m.load_state_dict(ck["state_dict"])
        m.eval()
        reg, top1, ep = [], [], []
        with torch.no_grad():
            for g in graphs:
                z = m(g.x, g.edge_index, g.edge_attr)
                cand = g.cand.bool()
                zc = z.masked_fill(~cand, -1e9)
                pick = int(zc.argmax())
                best = float(g.cost[cand].min())
                reg.append(float(g.cost[pick]) - best)
                top1.append(float(g.cost[pick]) <= best + 1e-6)
                ep.append(int(g.episode))
        reg, top1, ep = np.array(reg), np.array(top1), np.array(ep)
        eps = np.unique(ep)
        idx = [np.flatnonzero(ep == e) for e in eps]
        boots = []
        for _ in range(2000):
            sel = np.concatenate([idx[i] for i in rng.integers(0, len(eps), len(eps))])
            boots.append(reg[sel].mean())
        out[name] = {"regret": float(reg.mean()), "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                     "top1": float(top1.mean()), "decisions": int(len(reg)), "episodes": int(len(eps))}
        print(f"{name:22s} regret {reg.mean():.3f} m [{out[name]['ci'][0]:.3f}, {out[name]['ci'][1]:.3f}] "
              f"top-1 {top1.mean():.3f}  ({len(reg)} decisions)", flush=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
