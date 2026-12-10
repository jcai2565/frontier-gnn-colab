#!/usr/bin/env python3
"""Pre-score a Habitat scene with Claude through the Message Batches API.

Every viewpoint on a regular grid over the navigable floor gets 4 views at fixed
compass headings (map yaw 0, 90, 180, 270 degrees), scored once per goal
category. Episodes then look scores up (``vlm_frontier.prescored``) instead of
calling Claude: identical inputs for every policy, simulator speed, half price.

    # 1. render viewpoints (habitat env)
    python experiments/prescore_claude.py prepare --scene .../17DRP5sb8fy.glb --out ~/vlm_cache/17DRP5sb8fy
    # 2. submit (prints the request count and a cost estimate first; needs ANTHROPIC_API_KEY)
    python experiments/prescore_claude.py submit --out ~/vlm_cache/17DRP5sb8fy
    # 3. collect (re-run until every batch has ended)
    python experiments/prescore_claude.py collect --out ~/vlm_cache/17DRP5sb8fy

Files in --out: viewpoints.json, views/v####_h#.jpg, batches.json, scores.json, usage.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vlm_frontier.scorers import CameraObservation, ClaudeScorer, GoalSpec  # noqa: E402

HEADINGS = (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi)
DEFAULT_GOALS = ("bed", "toilet", "sofa", "tv_monitor", "sink")
PRICE_PER_MTOK = {"claude-opus-5-5": (4.0, 20.0)}  # (input, output) USD, standard rate; batch = half


def goal_text(category: str) -> str:
    return f"a {category.replace('_', ' ').replace('tv monitor', 'TV')}"


# ──────────────────────────────────────────────────────────────────────────────

def prepare(args) -> None:
    from PIL import Image

    from vlm_frontier.habitat_world import HabitatWorld
    from vlm_frontier.sim2d import FREE, RES

    w = HabitatWorld(args.scene)
    goals = {g: w.goal_objects(g) for g in args.goals}
    goals = {g: objs for g, objs in goals.items() if objs}
    fields = {g: w.goal_field(g) for g in goals}
    step = int(round(args.spacing / RES))
    rr, cc = np.nonzero(w.gt == FREE)
    keep = (rr % step == step // 2) & (cc % step == step // 2)
    reach = np.all([np.isfinite(f[rr, cc]) for f in fields.values()], axis=0)
    rr, cc = rr[keep & reach], cc[keep & reach]

    os.makedirs(os.path.join(args.out, "views"), exist_ok=True)
    vps = []
    for r, c in zip(rr, cc):
        xy = np.array([(c + 0.5) * RES, (r + 0.5) * RES])
        if not w.pathfinder.is_navigable(w.to_world(xy)):
            continue
        i = len(vps)
        frames = w.render(xy, HEADINGS[0], n_views=len(HEADINGS))
        for k, fr in enumerate(frames):
            Image.fromarray(fr.rgb).save(os.path.join(args.out, "views", f"v{i:04d}_h{k}.jpg"), quality=95)
        vps.append({
            "id": i, "xy": [float(xy[0]), float(xy[1])], "yaws": [fr.yaw for fr in frames],
            # privileged ground truth for the calibration analysis (never sent to Claude)
            "goal_pixels": {g: [w.goal_pixels(fr, objs) for fr in frames] for g, objs in goals.items()},
            "geodesic": {g: float(f[r, c]) for g, f in fields.items()},
        })
    meta = {"scene": os.path.abspath(args.scene), "spacing_m": args.spacing, "hfov_deg": math.degrees(w.hfov),
            "max_depth": w.max_depth, "goals": {g: goal_text(g) for g in goals},
            "goal_instances": {g: len(o) for g, o in goals.items()}, "viewpoints": vps}
    with open(os.path.join(args.out, "viewpoints.json"), "w") as f:
        json.dump(meta, f)
    w.close()
    print(f"{len(vps)} viewpoints x {len(HEADINGS)} views rendered; goals {list(goals)} -> {args.out}")


def _views(out: str, vp: dict, hfov: float, max_depth: float) -> list[CameraObservation]:
    from PIL import Image

    return [CameraObservation(tuple(vp["xy"]), yaw, hfov,
                              np.asarray(Image.open(os.path.join(out, "views", f"v{vp['id']:04d}_h{k}.jpg")).convert("RGB")),
                              max_depth) for k, yaw in enumerate(vp["yaws"])]


def submit(args) -> None:
    with open(os.path.join(args.out, "viewpoints.json")) as f:
        meta = json.load(f)
    path = os.path.join(args.out, "batches.json")
    if os.path.exists(path) and not args.force:
        sys.exit(f"{path} exists: batches already submitted (use --force to submit again)")
    scorer = ClaudeScorer(model=args.model, effort=args.effort)
    hfov = math.radians(meta["hfov_deg"])
    goals = {g: GoalSpec(text=t) for g, t in meta["goals"].items()}
    vps = meta["viewpoints"][: args.limit] if args.limit else meta["viewpoints"]
    n = len(vps) * len(goals)
    est = scorer.approx_input_tokens(_views(args.out, vps[0], hfov, meta["max_depth"]), next(iter(goals.values())))
    pin, pout = PRICE_PER_MTOK.get(args.model, (4.0, 20.0))
    usd = n * (est * pin + 400 * pout) / 1e6 / 2
    print(f"{len(vps)} viewpoints x {len(goals)} goals = {n} requests, ~{est} input tokens each, "
          f"estimated ~${usd:.2f} at batch price")
    if args.dry_run:
        return

    chunks, cur, cur_bytes = [], [], 0
    for vp in vps:
        views = _views(args.out, vp, hfov, meta["max_depth"])
        for g, goal in goals.items():
            (req,) = scorer.batch_requests([(f"{g}__v{vp['id']:04d}", views, goal)])
            size = len(json.dumps(req))
            if cur and cur_bytes + size > args.max_mb * 1e6:
                chunks.append(cur)
                cur, cur_bytes = [], 0
            cur.append(req)
            cur_bytes += size
    chunks.append(cur)

    client = scorer.client
    ids = []
    for i, reqs in enumerate(chunks):
        b = client.messages.batches.create(requests=reqs)
        ids.append(b.id)
        print(f"batch {i + 1}/{len(chunks)}: {b.id}  ({len(reqs)} requests, status {b.processing_status})")
        with open(path, "w") as f:  # written after each so a crash never loses an id
            json.dump({"model": args.model, "effort": args.effort, "batch_ids": ids, "submitted": time.time()}, f)


def collect(args) -> None:
    import anthropic

    with open(os.path.join(args.out, "viewpoints.json")) as f:
        meta = json.load(f)
    with open(os.path.join(args.out, "batches.json")) as f:
        info = json.load(f)
    client = anthropic.Anthropic()
    pending = []
    for bid in info["batch_ids"]:
        b = client.messages.batches.retrieve(bid)
        c = b.request_counts
        print(f"{bid}: {b.processing_status}  succeeded {c.succeeded}, errored {c.errored}, "
              f"processing {c.processing}, expired {c.expired}")
        if b.processing_status != "ended":
            pending.append(bid)
    if pending:
        print(f"{len(pending)} batch(es) still processing; run collect again later")
        return

    scores: dict[str, dict[str, list]] = {g: {} for g in meta["goals"]}
    tok = {"input": 0, "cache_write": 0, "cache_read": 0, "output": 0}
    failed = 0
    for bid in info["batch_ids"]:
        for r in client.messages.batches.results(bid):
            g, v = r.custom_id.split("__v")
            if r.result.type == "succeeded":
                u = r.result.message.usage
                tok["input"] += u.input_tokens
                tok["cache_write"] += u.cache_creation_input_tokens or 0
                tok["cache_read"] += u.cache_read_input_tokens or 0
                tok["output"] += u.output_tokens
                parsed = ClaudeScorer.parse_response(r.result.message, len(meta["viewpoints"][0]["yaws"]))
            else:
                parsed = [None] * len(meta["viewpoints"][0]["yaws"])
            failed += sum(s is None for s in parsed)
            scores[g][str(int(v))] = [None if s is None else
                                      {"score": s.score, "confidence": s.confidence, "goal_visible": s.goal_visible,
                                       "reason": s.reason} for s in parsed]
    pin, pout = PRICE_PER_MTOK.get(info["model"], (4.0, 20.0))
    usd = (tok["input"] * pin + tok["cache_write"] * pin * 1.25 + tok["cache_read"] * pin * 0.05
           + tok["output"] * pout) / 1e6 / 2
    with open(os.path.join(args.out, "scores.json"), "w") as f:
        json.dump({"model": info["model"], "effort": info["effort"], "scores": scores}, f)
    with open(os.path.join(args.out, "usage.json"), "w") as f:
        json.dump({"tokens": tok, "approx_usd_batch": usd}, f, indent=1)
    n = sum(len(v) for v in scores.values())
    print(f"saved {n} scored viewpoint-goal pairs ({failed} unscored views); tokens {tok}; ~${usd:.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["prepare", "submit", "collect"])
    ap.add_argument("--scene")
    ap.add_argument("--out", required=True)
    ap.add_argument("--goals", nargs="+", default=list(DEFAULT_GOALS))
    ap.add_argument("--spacing", type=float, default=0.5, help="viewpoint grid spacing (m)")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--limit", type=int, default=0, help="only the first N viewpoints (0 = all)")
    ap.add_argument("--max-mb", type=float, default=200.0, help="max request bytes per batch (API limit 256 MB)")
    ap.add_argument("--dry-run", action="store_true", help="submit: print the count and estimate only")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    args.out = os.path.expanduser(args.out)
    {"prepare": prepare, "submit": submit, "collect": collect}[args.mode](args)


if __name__ == "__main__":
    main()
