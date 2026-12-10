# Job scripts for the runs of 2026-12-09 (results in `docs/cs224w/`)

They ran on one machine (16 GB GPU, 30 GB RAM, shared), from a checkout at `~/staging/ng_stable`, in the py3.9
habitat env. Outputs went to `~/runs2` (logs, result rows), `~/ckpt2` (checkpoints) and `~/data/il2` (recorded
decisions). Each lane is its own process. Lanes coordinate through marker files in `~/runs2/mk` (`waitfor` in
`common.sh`), so at most one model trains at a time.

| Script | What it runs |
|---|---|
| `common.sh` | Paths, the `waitfor` / `log` helpers, `best` (lowest validation regret among GATv2 / GCN / SAGE) |
| `lane_cpu.sh` | Expert data (`expert-eps0.2`), the 2-D baselines, the DAgger collection with the best round-0 student, and the 2-D GNN evals, for G_s and then the full graph |
| `lane_train.sh` | Round 0 and round 1 (expert + DAgger data) of GATv2, GCN, SAGE, MLP and GATv2 without VLM, per graph |
| `lane_hab.sh` | Habitat baselines (oracle, Claude, SigLIP scores) and Habitat GNN evals of the validation-regret pick |
| `lane_cap.sh` | Round 1 retrained with `--max-per-episode 30`, plus its 2-D evals (added after round 1 came out worse offline) |
| `lane_gat.sh` | GATv2 round 1 in Habitat and in the 2-D noise sweep, where it was not the validation-regret pick |

Start the first three together with `setsid nohup ./lane_X.sh > lane_X.log 2>&1 &`. The last two wait for them.
The held-out offline set behind `fig4_dagger.png` is described in `scripts/cs224w/offline_regret.py`.
