"""Train the GNN frontier policy on recorded expert decisions (see vlm_frontier/gnn.py).

    python experiments/train_gnn.py --data ~/data/il/round0 --arch gatv2 --out ~/ckpt/gatv2_r0.pt
    python experiments/train_gnn.py --data ~/data/il/round0 --arch gatv2 --no-vlm --out ~/ckpt/gatv2_novlm_r0.pt
    # DAgger: add the decisions recorded while the GNN was driving
    python experiments/train_gnn.py --data ~/data/il/round0 ~/data/il/round1 --arch gatv2 --out ~/ckpt/gatv2_r1.pt

Episodes are split 90/10 into train/validation (whole episodes, never single decisions).
The checkpoint with the lowest validation regret is kept; ``<out>.json`` holds the curves.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vlm_frontier.gnn import ARCHS, FrontierGNN, choice_metrics, imitation_loss, load_decisions  # noqa: E402


def run_epoch(model, loader, device, opt=None, tau=0.5):
    model.train(opt is not None)
    tot = {"loss": 0.0, "top1": 0.0, "regret": 0.0}
    n = 0
    for b in loader:
        b = b.to(device)
        with torch.set_grad_enabled(opt is not None):
            z = model(b.x, b.edge_index, b.edge_attr)
            loss = imitation_loss(z, b.batch, b.cand, b.cost, b.num_graphs, tau)
        if opt is not None:
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        m = choice_metrics(z.detach(), b.batch, b.cand, b.cost, b.num_graphs)
        tot["loss"] += float(loss) * b.num_graphs
        tot["top1"] += m["top1"] * b.num_graphs
        tot["regret"] += m["regret"] * b.num_graphs
        n += b.num_graphs
    return {k: v / n for k, v in tot.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="directories of recorded .npz episodes")
    ap.add_argument("--arch", choices=ARCHS, default="gatv2")
    ap.add_argument("--no-vlm", action="store_true", help="drop the VLM inputs (ablation)")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tau", type=float, default=0.5, help="soft-target temperature (m of expert cost)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-decisions", type=int, default=0, help="subsample the training set (0 = all)")
    ap.add_argument("--max-per-episode", type=int, default=0,
                    help="keep at most this many decisions per episode, chosen at random (0 = all); "
                         "stops stalled DAgger episodes (up to 200 near-identical decisions) from dominating")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    cache = os.path.join(os.path.expanduser(args.data[-1]), f"_graphs_{'novlm' if args.no_vlm else 'vlm'}"
                         f"_{'+'.join(os.path.basename(os.path.normpath(d)) for d in args.data)}.pt")
    n_files = sum(len([f for f in os.listdir(os.path.expanduser(d)) if f.endswith(".npz")]) for d in args.data)
    c = torch.load(cache, weights_only=False) if os.path.exists(cache) else {"n_files": -1}
    if c["n_files"] == n_files:
        graphs, names = c["graphs"], c["names"]
    else:
        graphs, names = load_decisions(args.data, use_vlm=not args.no_vlm)
        torch.save({"graphs": graphs, "names": names, "n_files": n_files}, cache + f".{os.getpid()}.tmp")
        os.replace(cache + f".{os.getpid()}.tmp", cache)
    if args.max_per_episode:
        by_ep: dict[int, list[int]] = {}
        for i, g in enumerate(graphs):
            by_ep.setdefault(int(g.episode), []).append(i)
        gen = torch.Generator().manual_seed(args.seed)
        keep = []
        for idx in by_ep.values():
            if len(idx) > args.max_per_episode:
                idx = [idx[j] for j in torch.randperm(len(idx), generator=gen)[:args.max_per_episode].tolist()]
            keep += idx
        print(f"--max-per-episode {args.max_per_episode}: {len(graphs)} -> {len(keep)} decisions", flush=True)
        graphs = [graphs[i] for i in sorted(keep)]
    train =[g for g in graphs if int(g.episode) % 10 != 0]
    val = [g for g in graphs if int(g.episode) % 10 == 0]
    if args.max_decisions:
        perm = torch.randperm(len(train), generator=torch.Generator().manual_seed(args.seed))
        train = [train[i] for i in perm[:args.max_decisions]]
    print(f"{len(graphs)} decisions ({len(train)} train / {len(val)} val), {len(names)} inputs, "
          f"loaded in {time.perf_counter() - t0:.0f}s", flush=True)

    model = FrontierGNN(len(names), args.hidden, args.layers, args.arch).to(device)
    x = torch.cat([g.x for g in train])
    model.mean.copy_(x.mean(0))
    model.std.copy_(x.std(0).clamp_min(1e-3))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    tl = DataLoader(train, batch_size=args.batch, shuffle=True)
    vl = DataLoader(val, batch_size=args.batch)

    cfg = {"arch": args.arch, "use_vlm": not args.no_vlm, "hidden": args.hidden, "layers": args.layers,
           "input_names": names, "data": args.data, "tau": args.tau, "seed": args.seed, "max_per_episode": args.max_per_episode,
           "n_train": len(train), "n_val": len(val),
           "params": sum(p.numel() for p in model.parameters())}
    os.makedirs(os.path.dirname(os.path.abspath(os.path.expanduser(args.out))), exist_ok=True)
    out = os.path.expanduser(args.out)
    curves, best = [], float("inf")
    for ep in range(args.epochs):
        tr = run_epoch(model, tl, device, opt, args.tau)
        va = run_epoch(model, vl, device, None, args.tau)
        sched.step()
        curves.append({"epoch": ep, **{f"train_{k}": v for k, v in tr.items()}, **{f"val_{k}": v for k, v in va.items()}})
        flag = ""
        if va["regret"] < best:
            best, flag = va["regret"], " *"
            torch.save({"cfg": cfg, "state_dict": model.state_dict()}, out)
        print(f"ep {ep:2d}  train loss {tr['loss']:.3f} top1 {tr['top1']:.3f} | val loss {va['loss']:.3f} "
              f"top1 {va['top1']:.3f} regret {va['regret']:.2f} m{flag}", flush=True)
        with open(out + ".json", "w") as f:
            json.dump({"cfg": cfg, "curves": curves, "best_val_regret": best}, f, indent=1)
    print(f"saved {out} (best val regret {best:.2f} m), {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
