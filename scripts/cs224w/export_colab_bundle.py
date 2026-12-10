"""Build the public data bundle for the CS224W Colab (the repo itself stays private).

    python scripts/cs224w/export_colab_bundle.py --data ~/data/il2/gs --ckpt ~/ckpt2 --out ~/colab_bundle

Writes, with no local paths in any file:
  decisions/{round0,round1,heldout}/epNNNNN.npz   recorded G_s decisions (meta stripped of record_dir / cache)
  checkpoints/<arch>_gs_<round>.pt                 G_s students; cfg without the training-data paths
  examples/exN.npz                                 full snapshots of single decisions for the pictures: true map,
                                                   belief, robot path, full nav-graph, G_s with its frontier
                                                   groups, expert costs, raw node features
  examples/frames.npz                              belief + robot path at several steps of one episode
The Colab adds the slim result rows from docs/cs224w/data (zipped alongside by the caller).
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
import vlm_frontier.runner as runner  # noqa: E402
from vlm_frontier.envs import Sim2DEnv  # noqa: E402
from vlm_frontier.gnn import GNNPolicy  # noqa: E402
from vlm_frontier.runner import RunConfig, edge_index_local, expert_costs, run_episode  # noqa: E402

DROP_META = ("record_dir", "cache")


def export_decisions(src: str, dst: str) -> int:
    os.makedirs(dst, exist_ok=True)
    files = sorted(glob.glob(os.path.join(src, "*.npz")))
    for i, f in enumerate(files):
        z = np.load(f)
        meta = {k: v for k, v in json.loads(str(z["meta"])).items() if k not in DROP_META}
        if "/" in meta.get("policy", ""):   # gnn:<path to checkpoint> -> gnn-<checkpoint name>
            meta["policy"] = "gnn-" + os.path.basename(meta["policy"]).replace(".pt", "")
        arrays = {k: z[k] for k in z.files if k != "meta"}
        np.savez_compressed(os.path.join(dst, f"ep{i:05d}.npz"), meta=json.dumps(meta), **arrays)
    return len(files)


def export_checkpoints(ck_dir: str, dst: str) -> list[str]:
    os.makedirs(dst, exist_ok=True)
    out = []
    for p in sorted(glob.glob(os.path.join(ck_dir, "*_gs_r*.pt"))):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        ck["cfg"].pop("data", None)
        torch.save({"cfg": ck["cfg"], "state_dict": ck["state_dict"]}, os.path.join(dst, os.path.basename(p)))
        out.append(os.path.basename(p))
    return out


class Capture:
    """Policy wrapper: keeps every decision with the frontier groups rarefy() built for it."""

    def __init__(self, pol):
        self.pol, self.name, self.uses_vlm, self.log, self.last_rg = pol, pol.name, pol.uses_vlm, {}, None

    def rank(self, d):
        self.log[d.step] = {"d": d, "rg": self.last_rg}
        return self.pol.rank(d)


def export_examples(ckpt: str, seeds: list[int], dst: str, noise: float = 0.1):
    os.makedirs(dst, exist_ok=True)
    orig = runner.rarefy

    for i, seed in enumerate(seeds):
        cap = Capture(GNNPolicy.load(ckpt))

        def spy_rarefy(*a, **k):
            cap.last_rg = orig(*a, **k)
            return cap.last_rg

        runner.rarefy = spy_rarefy
        env, frames = Sim2DEnv(seed), {}

        def on_step(s):
            frames[s["step"]] = {"belief": s["belief"].astype(np.int8).copy(), "robot": s["robot"].copy(),
                                 "traj": np.array(s["traj"]), "pos": s["pos"].copy(), "types": s["types"].copy(),
                                 "ei": edge_index_local(s["result"])}

        row = run_episode(env, cap, scorer=env.mock_scorer(noise, seed), cfg=RunConfig(graph="rarefied"),
                          on_step=on_step, seed=seed)
        runner.rarefy = orig
        steps = sorted(set(cap.log) & set(frames))
        step = max(steps, key=lambda s: (int(cap.log[s]["d"].cand.sum()), -s))
        d, rg, fr = cap.log[step]["d"], cap.log[step]["rg"], frames[step]
        members = [np.asarray(m, np.int64) for m in rg.members]
        np.savez_compressed(
            os.path.join(dst, f"ex{i}.npz"),
            gt=env.gt.astype(np.int8), belief=fr["belief"], robot=fr["robot"], traj=fr["traj"], goal=env.goal_xy,
            full_pos=fr["pos"], full_types=fr["types"], full_ei=fr["ei"],
            gs_nodes=np.asarray(rg.nodes, np.int64), gs_ei=np.asarray(d.edge_index), gs_cand=d.cand,
            gs_cost=expert_costs(d).astype(np.float32), gs_reps=np.asarray(rg.reps, np.int64),
            members_flat=np.concatenate(members) if members else np.zeros(0, np.int64),
            members_ptr=np.cumsum([0] + [len(m) for m in members]),
            x=d.feats.float().cpu().numpy(), layers=d.layer_scores.astype(np.float32),
            meta=json.dumps({"seed": seed, "step": int(step), "feat_names": d.feat_names,
                             "layer_names": d.layer_names, "goal": env.goal_text, "res": 0.05,
                             "episode": {k: row[k] for k in ("success", "spl", "steps", "decisions")}}))
        print(f"ex{i}: seed {seed} step {step}, {len(fr['pos'])} -> {len(d.pos)} nodes, {int(d.cand.sum())} groups",
              flush=True)
        if i == 0:   # one episode as a short film strip
            pick = np.linspace(0, max(frames), 6).astype(int)
            pick = [min(frames, key=lambda s: abs(s - p)) for p in pick]
            np.savez_compressed(os.path.join(dst, "frames.npz"), steps=np.array(pick), gt=env.gt.astype(np.int8),
                                goal=env.goal_xy, **{f"belief_{j}": frames[s]["belief"] for j, s in enumerate(pick)},
                                **{f"traj_{j}": frames[s]["traj"] for j, s in enumerate(pick)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="dir with round0/ round1/ heldout/ (G_s decisions)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[100003, 100027, 100011, 100042])
    args = ap.parse_args()
    out = os.path.expanduser(args.out)
    for split in ("round0", "round1", "heldout"):
        n = export_decisions(os.path.join(os.path.expanduser(args.data), split), os.path.join(out, "decisions", split))
        print(f"decisions/{split}: {n} episodes", flush=True)
    print("checkpoints:", export_checkpoints(os.path.expanduser(args.ckpt), os.path.join(out, "checkpoints")))
    export_examples(os.path.join(os.path.expanduser(args.ckpt), "gatv2_gs_r1.pt"), args.seeds,
                    os.path.join(out, "examples"))


if __name__ == "__main__":
    main()
