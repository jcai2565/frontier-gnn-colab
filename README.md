# Frontier exploration with graph neural networks

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jcai2565/frontier-gnn-colab/blob/main/frontier_gnn.ipynb)

CS224W (Stanford, Fall 2026) project by Rohan Garg, Jaagat Prashar and Jeffery Cai.

A robot searching an unseen building for an object ("find a bed") must keep choosing which frontier to explore
next. We cast that choice as node selection on a small navigation graph and train GNN students (GATv2, GCN,
GraphSAGE, and an MLP baseline) by imitating a privileged expert, with one DAgger round. Node features combine
the map's geometry with noisy vision-language-model (VLM) hints. The students are trained in 2-D floor plans and
tested in 2-D and, zero-shot, in a Habitat scan of a real house.

## Start here: the Colab

`frontier_gnn.ipynb` is a self-contained walkthrough that runs on a free Colab GPU in about 10 minutes. It
downloads its data (`frontier_gnn_bundle.zip`, ~65 MB, attached to the v1 release): recorded decisions, our
trained checkpoints, map snapshots and the closed-loop result tables. It trains small models live, but the
reported models were trained offline with the code below.

## The code

| Path | What it is |
|---|---|
| `vlm_frontier/` | The project package: 2-D floor-plan simulator (`sim2d.py`, `envs.py`), graph rarefaction (`rarefied.py`), the closed-loop runner and baselines (`runner.py`), the GNN students and expert (`gnn.py`), VLM scorers (`scorers.py`, `prescored.py`) and the Habitat wrapper (`habitat_world.py`) |
| `nav_graph/` | The GPU navigation-graph builder the simulator uses (the `core` of our lab's graph library) |
| `experiments/` | Data recording and closed-loop evaluation (`run.py`), training (`train_gnn.py`), VLM pre-scoring (`prescore_claude.py`, `siglip_scores.py`), tables (`summarize.py`), attention figures |
| `scripts/cs224w/` | The run scripts behind the reported results (`runs2/`), offline regret, blog figures, and the generators of the Colab notebook and its data bundle |
| `docs/cs224w/` | Blog figures with captions, the full result tables (`report/results.md`) and the per-episode result rows they come from (`data/`) |
| `tests/test_vlm_frontier.py` | Unit tests for the package |
| `examples/09_closed_loop_exploration.py` | A small closed-loop demo with a rendered video |

Install with `pip install -e ".[test]"` (add `vlm` for the Claude scorer, `siglip` for SigLIP). The simulator
and graph builder need an NVIDIA GPU with CUDA 12 (CuPy). Habitat runs additionally need `habitat-sim` and the
Matterport3D example scene `17DRP5sb8fy`, which is distributed with Habitat under the Matterport3D terms of use.
Paths such as `~/data/...` and `~/ckpt2` in the scripts are examples of where we kept data; adjust them to your
machine. The commands we ran, in order, are in `scripts/cs224w/runs2/README.md`.

The simulator is not bit-reproducible (the GPU graph builder is nondeterministic), so the same seed can give a
different trajectory; we compare averages over independent episodes with bootstrap confidence intervals.

## License

MIT (see `LICENSE`). The Matterport3D scene used in the Habitat runs is not part of this repository and has its own terms of use.
