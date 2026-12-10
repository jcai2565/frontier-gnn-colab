# Frontier exploration with graph neural networks

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jcai2565/frontier-gnn-colab/blob/main/frontier_gnn.ipynb)

CS224W (Stanford, Fall 2026) project by Rohan Garg, Jaagat Prashar and Jeffery Cai.

A hands-on introduction to frontier-based exploration for object-goal navigation, treated as a graph-learning
problem: occupancy maps and frontiers, navigation graphs and their rarefied form, imitation learning from a
privileged expert with GATv2 / GCN / MLP students in PyTorch Geometric, DAgger, attention, and closed-loop
results in 2-D floor plans and Habitat.

`frontier_gnn.ipynb` runs on a free Colab GPU in about 10 minutes. It downloads its data
(`frontier_gnn_bundle.zip`, ~65 MB, attached to the v1 release): recorded decisions, trained checkpoints,
map snapshots and our closed-loop result tables. The simulator itself is not included.
