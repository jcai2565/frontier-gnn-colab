"""Score the cached viewpoint renders with SigLIP instead of Claude: a free, local VLM baseline.

Reads the views ``prescore_claude.py prepare`` rendered (``<cache>/views/v####_h#.jpg``) and writes
``<cache>/scores_siglip.json`` in the same format as Claude's ``scores.json``, so the episode runner
replays it with ``--scorer prescored --scores-file scores_siglip.json``.

    python experiments/siglip_scores.py --cache ~/vlm_cache/17DRP5sb8fy

SigLIP's image-text logit says how well a view matches "a photo of a bed", i.e. whether the object
is *visible*; it cannot reason that a doorway probably leads to a bedroom the way Claude can. The
logits are calibrated per goal over the scene's views (min-max onto Claude's observed score range,
0.02-0.98), a per-scene normalisation that uses no ground truth. Confidence is constant (0.73,
Claude's mean). The default model is the ViT-B/16 SigLIP at 256 px, the image tower OVON uses.
"""
from __future__ import annotations

import argparse
import json
import os
import socket

import numpy as np
import torch
from PIL import Image

GOAL_TEXT = {"tv_monitor": "a TV", "bed": "a bed", "toilet": "a toilet", "sofa": "a sofa", "sink": "a sink"}


def prefer_ipv4() -> None:
    """The remote machine's IPv6 route is broken; resolve only IPv4 addresses."""
    orig = socket.getaddrinfo

    def v4(*a, **k):
        return [r for r in orig(*a, **k) if r[0] == socket.AF_INET] or orig(*a, **k)
    socket.getaddrinfo = v4


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="~/vlm_cache/17DRP5sb8fy")
    ap.add_argument("--model", default="google/siglip-base-patch16-256")
    ap.add_argument("--template", default="a photo of {}.")
    ap.add_argument("--out", default="scores_siglip.json")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    prefer_ipv4()
    from transformers import AutoModel, AutoProcessor

    cache = os.path.expanduser(args.cache)
    meta = json.load(open(os.path.join(cache, "viewpoints.json")))
    vps, goals = meta["viewpoints"], meta["goals"]
    n_h = len(vps[0]["yaws"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(args.model).to(dev).eval()
    proc = AutoProcessor.from_pretrained(args.model)

    paths = [os.path.join(cache, "views", f"v{v['id']:04d}_h{k}.jpg") for v in vps for k in range(n_h)]
    feats = []
    with torch.no_grad():
        for i in range(0, len(paths), args.batch):
            ims = [Image.open(p).convert("RGB") for p in paths[i:i + args.batch]]
            x = proc(images=ims, return_tensors="pt").to(dev)
            f = model.get_image_features(**x)
            f = getattr(f, "pooler_output", f)
            feats.append(torch.nn.functional.normalize(f, dim=-1))
        img = torch.cat(feats)
        texts = [args.template.format(GOAL_TEXT.get(g, g.replace("_", " "))) for g in goals]
        t = proc(text=texts, padding="max_length", max_length=64, return_tensors="pt").to(dev)
        tf = model.get_text_features(**t)
        tf = torch.nn.functional.normalize(getattr(tf, "pooler_output", tf), dim=-1)
        logits = (img @ tf.T) * model.logit_scale.exp() + model.logit_bias       # (V*H, G)
    logits = logits.float().cpu().numpy().reshape(len(vps), n_h, len(goals))
    prob = 1.0 / (1.0 + np.exp(-logits))

    scores = {}
    for gi, g in enumerate(goals):
        l = logits[..., gi]
        s = 0.02 + 0.96 * (l - l.min()) / max(l.max() - l.min(), 1e-6)
        scores[g] = {str(v["id"]): [{"score": float(s[i, k]), "confidence": 0.73,
                                     "goal_visible": bool(prob[i, k, gi] > 0.5),
                                     "reason": f"siglip logit {l[i, k]:.2f}"} for k in range(n_h)]
                     for i, v in enumerate(vps)}
    out = os.path.join(cache, args.out)
    with open(out, "w") as f:
        json.dump({"model": args.model, "template": args.template, "scores": scores}, f)
    np.save(os.path.join(cache, args.out.replace(".json", "_logits.npy")), logits)
    print(f"wrote {out}: {len(vps)} viewpoints x {n_h} headings x {len(goals)} goals; "
          f"P(visible) > 0.5 in {(prob > 0.5).mean():.1%} of view-goal pairs")


if __name__ == "__main__":
    main()
