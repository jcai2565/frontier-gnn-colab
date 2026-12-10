#!/usr/bin/env python3
"""Run many exploration episodes in parallel: evaluation and imitation-data collection.

One job = (environment, goal, start seed, policy, VLM noise). Results are
appended to ``--out`` as JSON lines (one per episode); ``--record-dir`` also
saves every decision with the expert's costs (``.npz`` per episode) for training.

Examples (from the repo root):

    # imitation data: expert with 20% random choices, VLM noise drawn per episode
    python experiments/run.py --env sim2d --policies expert-eps0.2 --seeds 0:3000 --scorer mock \\
        --noise-range 0 0.3 --record-dir ~/data/il/round0 --out results/collect_round0.jsonl

    # 2-D baselines on held-out floor plans, VLM noise sweep
    python experiments/run.py --env sim2d --policies nearest frontier frontier+vlm expert \\
        --seeds 100000:100200 --scorer mock --noise 0 0.1 0.2 0.3 --out results/sim2d_baselines.jsonl

    # Habitat (habitat env), mock or pre-scored Claude
    python experiments/run.py --env habitat --scene .../17DRP5sb8fy.glb --goals bed toilet sofa tv_monitor sink \\
        --policies frontier frontier+vlm --seeds 0:50 --scorer prescored --cache ~/vlm_cache/17DRP5sb8fy
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_WORLDS: dict = {}


def make_policy(name: str, seed: int):
    from vlm_frontier.runner import EpsilonGreedy, Expert, NearestFrontier, ScoreFrontier

    if name == "nearest":
        return NearestFrontier()
    if name == "frontier":
        return ScoreFrontier(False)
    if name == "frontier+vlm":
        return ScoreFrontier(True)
    if name == "expert":
        return Expert()
    if name.startswith("expert-eps"):
        return EpsilonGreedy(Expert(), float(name[len("expert-eps"):]), seed)
    if name.startswith("gnn:"):
        from vlm_frontier.gnn import GNNPolicy
        return GNNPolicy.load(os.path.expanduser(name[4:]))
    raise ValueError(f"unknown policy {name}")


def make_env(job: dict):
    from vlm_frontier.envs import HabitatEnv, Sim2DEnv

    if job["env"] == "sim2d":
        return Sim2DEnv(job["seed"])
    from vlm_frontier.habitat_world import HabitatWorld
    if job["scene"] not in _WORLDS:
        _WORLDS[job["scene"]] = HabitatWorld(job["scene"])
    return HabitatEnv(_WORLDS[job["scene"]], job["goal"], job["seed"])


def run_job(job: dict) -> dict:
    import torch

    from vlm_frontier.runner import Recorder, RunConfig, run_episode

    torch.set_num_threads(2)
    logging.disable(logging.CRITICAL)
    t0 = time.perf_counter()
    env = make_env(job)
    policy = make_policy(job["policy"], job["seed"])
    scorer = None
    if policy.uses_vlm or job.get("record_dir"):
        if job["scorer"] == "mock":
            scorer = env.mock_scorer(job["noise"], job["seed"])
        elif job["scorer"] == "prescored":
            from vlm_frontier.prescored import PrescoredScorer
            scorer = PrescoredScorer(job["cache"], job["goal"], scores_file=job.get("scores_file", "scores.json"))
        elif job["scorer"] == "claude":
            from vlm_frontier import ClaudeScorer
            scorer = ClaudeScorer()
    rec = Recorder() if job.get("record_dir") else None
    cfg = RunConfig(steps=job.get("steps"), step_len=job.get("step_len"), vlm_weight=job.get("vlm_weight", 2.0),
                    graph=job.get("graph", "full"))
    row = run_episode(env, policy, scorer=scorer, cfg=cfg, recorder=rec, seed=job["seed"])
    if rec is not None:
        os.makedirs(job["record_dir"], exist_ok=True)
        tag = f"{job['env']}_{job.get('goal') or 'bed'}_{job['policy'].replace(':', '_').replace('/', '_')}_s{job['seed']}"
        rec.save(os.path.join(job["record_dir"], tag + ".npz"), {**job, **row})
        row["recorded"] = len(rec)
    scorer_name = job["scorer"]
    if scorer_name == "prescored" and job.get("scores_file", "scores.json") != "scores.json":
        scorer_name = "prescored-" + job["scores_file"].replace("scores_", "").replace(".json", "")
    row.update({"scorer": scorer_name if scorer is not None else "none", "noise": job["noise"] if scorer is not None
                and job["scorer"] == "mock" else None, "seconds": round(time.perf_counter() - t0, 2)})
    return row


def parse_seeds(spec: str) -> list[int]:
    if ":" in spec:
        a, b = spec.split(":")
        return list(range(int(a), int(b)))
    return [int(s) for s in spec.split(",")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", choices=["sim2d", "habitat"], default="sim2d")
    ap.add_argument("--scene", help="habitat scene .glb")
    ap.add_argument("--goals", nargs="+", default=["bed"])
    ap.add_argument("--policies", nargs="+", required=True)
    ap.add_argument("--seeds", default="0:20", help="a:b range or comma list")
    ap.add_argument("--scorer", choices=["mock", "prescored", "claude"], default="mock")
    ap.add_argument("--cache", default="~/vlm_cache/17DRP5sb8fy", help="pre-scored view cache")
    ap.add_argument("--scores-file", default="scores.json", help="scores in the cache: scores.json (Claude), "
                    "scores_siglip.json (SigLIP)")
    ap.add_argument("--noise", type=float, nargs="+", default=[0.1], help="mock VLM noise levels (grid)")
    ap.add_argument("--noise-range", type=float, nargs=2, help="draw mock noise per episode from [lo, hi]")
    ap.add_argument("--vlm-weight", type=float, default=2.0)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--step-len", type=float)
    ap.add_argument("--record-dir")
    ap.add_argument("--graph", choices=["full", "rarefied"], default="full",
                    help="decision graph: all frontier nodes, or frontier groups on the rarefied graph G_s")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    record_dir = os.path.expanduser(args.record_dir) if args.record_dir else None
    scene = os.path.expanduser(args.scene) if args.scene else None
    goals = args.goals if args.env == "habitat" else ["bed"]
    jobs = []
    for seed in parse_seeds(args.seeds):
        for goal in goals:
            for pol in args.policies:
                uses_vlm = pol in ("frontier+vlm",) or pol.startswith("gnn:")
                if args.noise_range:
                    rng = np.random.default_rng(seed)
                    levels = [float(rng.uniform(*args.noise_range))]
                elif args.scorer == "mock" and (uses_vlm or record_dir):
                    levels = args.noise
                else:
                    levels = [args.noise[0]]
                for noise in levels:
                    jobs.append({"env": args.env, "scene": scene, "goal": goal, "seed": seed, "policy": pol,
                                 "scorer": args.scorer, "cache": args.cache, "noise": noise,
                                 "vlm_weight": args.vlm_weight, "steps": args.steps, "step_len": args.step_len,
                                 "record_dir": record_dir, "graph": args.graph, "scores_file": args.scores_file})
    print(f"{len(jobs)} episodes on {args.workers} workers -> {args.out}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    t0, done = time.perf_counter(), 0
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, maxtasksperchild=50) as pool, open(args.out, "a") as f:
        for row in pool.imap_unordered(run_job, jobs):
            f.write(json.dumps(row) + "\n")
            f.flush()
            done += 1
            if done % max(1, len(jobs) // 20) == 0 or done == len(jobs):
                el = time.perf_counter() - t0
                print(f"{done}/{len(jobs)}  {el / 60:.1f} min elapsed, ~{el / done * (len(jobs) - done) / 60:.1f} min left",
                      flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
