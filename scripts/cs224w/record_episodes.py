"""Record whole 2-D episodes (map, path, graph, rarefied groups, target) for the blog's animations.

    python scripts/cs224w/record_episodes.py --ckpt ~/ckpt2/gatv2_gs_r1.pt --seeds 100156 100053 --out ~/blog_episodes

For every seed, runs the GNN student and nearest-frontier on G_s (oracle VLM, noise 0.1) and writes
<out>/<seed>_<policy>.npz with one entry per simulation step. Episodes are not bit-reproducible (the GPU
mapping library is nondeterministic), so the recorded run can differ from the evaluation run of the same seed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import vlm_frontier.runner as runner  # noqa: E402
from vlm_frontier.envs import Sim2DEnv  # noqa: E402
from vlm_frontier.gnn import GNNPolicy  # noqa: E402
from vlm_frontier.runner import NearestFrontier, RunConfig, edge_index_local, run_episode  # noqa: E402


def record(policy, seed: int, noise: float) -> tuple[dict, dict]:
    orig, last = runner.rarefy, {}

    def spy(*a, **k):
        last["rg"] = orig(*a, **k)
        return last["rg"]

    runner.rarefy = spy
    env, steps = Sim2DEnv(seed), []

    def on_step(s):
        rg, pos = last.get("rg"), s["pos"]
        reps = np.asarray(rg.nodes, np.int64)[np.asarray(rg.reps, np.int64)] if rg is not None else np.zeros(0, np.int64)
        steps.append({"belief": s["belief"].astype(np.int8).copy(), "robot": np.asarray(s["robot"], np.float32),
                      "pos": np.asarray(pos, np.float32), "types": np.asarray(s["types"], np.int8),
                      "ei": edge_index_local(s["result"]).astype(np.int32),
                      "reps": pos[reps].astype(np.float32) if len(reps) else np.zeros((0, 2), np.float32),
                      "target": (np.asarray(pos[s["target"]], np.float32) if s["target"] is not None
                                 else np.full(2, np.nan, np.float32)),
                      "travelled": float(s["travelled"])})

    try:
        row = run_episode(env, policy, scorer=env.mock_scorer(noise, seed), cfg=RunConfig(graph="rarefied"),
                          on_step=on_step, seed=seed)
    finally:
        runner.rarefy = orig
    return row, {"steps": steps, "gt": env.gt.astype(np.int8), "goal": np.asarray(env.goal_xy, np.float32)}


def save(path: str, row: dict, rec: dict):
    st = rec["steps"]
    flat = {"gt": rec["gt"], "goal": rec["goal"], "belief": np.stack([s["belief"] for s in st]),
            "robot": np.stack([s["robot"] for s in st]), "target": np.stack([s["target"] for s in st]),
            "travelled": np.array([s["travelled"] for s in st], np.float32),
            "meta": json.dumps({k: row[k] for k in ("policy", "seed", "success", "spl", "steps", "travelled", "shortest")})}
    for key in ("pos", "types", "ei", "reps"):   # ragged per step: concatenate + offsets
        flat[key] = np.concatenate([s[key].reshape(-1, *s[key].shape[1:]) if key != "ei" else s[key].T for s in st])
        flat[key + "_ptr"] = np.cumsum([0] + [s[key].shape[1] if key == "ei" else len(s[key]) for s in st])
    np.savez_compressed(path, **flat)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.expanduser(args.out), exist_ok=True)
    for seed in args.seeds:
        for name, pol in (("gnn", GNNPolicy.load(os.path.expanduser(args.ckpt))), ("nearest", NearestFrontier())):
            row, rec = record(pol, seed, args.noise)
            save(os.path.join(os.path.expanduser(args.out), f"{seed}_{name}.npz"), row, rec)
            print(f"seed {seed} {name:8s} success {row['success']} spl {row['spl']:.2f} steps {row['steps']} "
                  f"travelled {row['travelled']:.1f} m (shortest {row['shortest']:.1f})", flush=True)


if __name__ == "__main__":
    main()
