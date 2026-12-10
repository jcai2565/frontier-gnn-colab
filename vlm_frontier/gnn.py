"""GNN frontier policy: imitate the privileged expert's choice of the next frontier node.

Each decision is one graph: the robot's current navigation graph, with candidate
nodes (reachable frontiers) marked. The network scores every node, a softmax over
the candidates gives the policy, and the target is a soft version of the expert's
choice, ``softmax(-(cost - min cost) / tau)`` over the candidates, where the expert
cost is graph path length + true geodesic distance to the goal (see
``runner.expert_costs``). The expert sees the map; the GNN does not.

Node inputs (``build_inputs``, identical at training and run time):
    rel_x, rel_y, rel_dist, is_frontier, is_free     geometry and type (world frame, /10 m)
    vlm_* (6)                                         VLM heading memory (dropped with use_vlm=False)
    exploration, vlm_goal                             the library's score layers (vlm_goal dropped likewise)
    graph_dist, reachable, is_candidate               path length from the robot along graph edges

Architectures: ``gatv2`` (edge length as edge feature), ``gcn``, ``sage`` and ``mlp``
(no message passing: the same network with zero graph layers).
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import torch
import torch.nn as nn
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv, GCNConv, SAGEConv
from torch_geometric.utils import scatter, to_undirected

SCALE = 10.0          # metres per feature unit (matches pipeline.policy_node_features)
UNREACHABLE = 50.0    # metres, graph_dist value for nodes off the robot's component
ARCHS = ("gatv2", "gcn", "sage", "mlp")


# ──────────────────────────────────────────────────────────────────────────────
#  Inputs
# ──────────────────────────────────────────────────────────────────────────────

def graph_dist_from_robot(rel_m: np.ndarray, ei: np.ndarray) -> np.ndarray:
    """Path length (m) from the robot to every node: straight to the nearest node, then along edges."""
    n = len(rel_m)
    if n == 0:
        return np.zeros(0)
    src = int(np.argmin(np.linalg.norm(rel_m, axis=1)))
    if ei.shape[1] == 0:
        d = np.full(n, np.inf)
        d[src] = 0.0
    else:
        w = np.linalg.norm(rel_m[ei[0]] - rel_m[ei[1]], axis=1) + 1e-6
        d = dijkstra(csr_matrix((w, (ei[0], ei[1])), shape=(n, n)), directed=False, indices=src)
    return d + np.linalg.norm(rel_m[src])


def build_inputs(x: np.ndarray, layers: np.ndarray, feat_names: list[str], layer_names: list[str],
                 ei: np.ndarray, cand: np.ndarray, use_vlm: bool = True):
    """Returns (node inputs (N, F) float32, undirected edge_index (2, E'), edge length (E', 1), input names)."""
    keep = [i for i, n in enumerate(feat_names) if use_vlm or not n.startswith("vlm_")]
    lay = ["exploration"] + (["vlm_goal"] if use_vlm else [])
    rel_m = x[:, [feat_names.index("rel_x"), feat_names.index("rel_y")]] * SCALE
    gd = graph_dist_from_robot(rel_m, ei)
    reach = np.isfinite(gd)
    gd = np.where(reach, gd, UNREACHABLE) / SCALE
    inp = np.concatenate([x[:, keep], layers[:, [layer_names.index(n) for n in lay]],
                          gd[:, None], reach[:, None], cand[:, None]], axis=1).astype(np.float32)
    names = [feat_names[i] for i in keep] + lay + ["graph_dist", "reachable", "is_candidate"]
    e = torch.as_tensor(ei, dtype=torch.long)
    if e.numel():
        e = to_undirected(e, num_nodes=len(x))
    length = np.linalg.norm(rel_m[e[0].numpy()] - rel_m[e[1].numpy()], axis=1) / SCALE if e.numel() else np.zeros(0)
    return inp, e, torch.as_tensor(length, dtype=torch.float32).unsqueeze(1), names


def load_decisions(dirs: list[str], use_vlm: bool = True) -> tuple[list[Data], list[str]]:
    """Every recorded decision in ``dirs/*.npz`` as a PyG ``Data`` (x, edge_index, edge_attr, cand, cost, episode)."""
    graphs, names = [], []
    files = sorted(f for d in dirs for f in glob.glob(os.path.join(os.path.expanduser(d), "*.npz")))
    for k, path in enumerate(files):
        z = np.load(path)
        meta = json.loads(str(z["meta"]))
        npt, ept = z["node_ptr"], z["edge_ptr"]
        for i in range(len(npt) - 1):
            a, b = npt[i], npt[i + 1]
            cand = z["cand"][a:b]
            cost = z["cost"][a:b]
            if cand.sum() == 0 or not np.isfinite(cost[cand]).any():
                continue
            inp, e, ea, names = build_inputs(z["x"][a:b], z["layers"][a:b], meta["feat_names"], meta["layer_names"],
                                             z["edge_index"][:, ept[i]:ept[i + 1]], cand, use_vlm)
            graphs.append(Data(x=torch.from_numpy(inp), edge_index=e, edge_attr=ea,
                               cand=torch.from_numpy(cand & np.isfinite(cost)),
                               cost=torch.from_numpy(np.where(np.isfinite(cost), cost, 0.0).astype(np.float32)),
                               episode=torch.tensor([k])))
    return graphs, names


# ──────────────────────────────────────────────────────────────────────────────
#  Model
# ──────────────────────────────────────────────────────────────────────────────

class FrontierGNN(nn.Module):
    """Encoder MLP → K residual graph layers → per-node logit."""

    def __init__(self, in_dim: int, hidden: int = 64, layers: int = 3, arch: str = "gatv2", dropout: float = 0.1):
        super().__init__()
        assert arch in ARCHS, arch
        self.arch = arch
        self.register_buffer("mean", torch.zeros(in_dim))
        self.register_buffer("std", torch.ones(in_dim))
        self.enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.convs, self.norms = nn.ModuleList(), nn.ModuleList()
        for _ in range(0 if arch == "mlp" else layers):
            if arch == "gatv2":
                conv = GATv2Conv(hidden, hidden // 4, heads=4, edge_dim=1)
            elif arch == "gcn":
                conv = GCNConv(hidden, hidden)
            else:
                conv = SAGEConv(hidden, hidden)
            self.convs.append(conv)
            self.norms.append(nn.LayerNorm(hidden))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x, edge_index, edge_attr=None, return_attention: bool = False):
        """Per-node logits; with ``return_attention`` (GATv2 only) also, per layer, the
        (edge_index incl. self-loops, alpha (E, heads)) pairs the attention used."""
        h = self.enc((x - self.mean) / self.std)
        att = []
        for conv, norm in zip(self.convs, self.norms):
            if self.arch == "gatv2" and return_attention:
                m, (ei_a, alpha) = conv(h, edge_index, edge_attr, return_attention_weights=True)
                att.append((ei_a, alpha))
            elif self.arch == "gatv2":
                m = conv(h, edge_index, edge_attr)
            else:
                m = conv(h, edge_index)
            h = norm(h + self.drop(torch.relu(m)))
        z = self.head(h).squeeze(-1)
        return (z, att) if return_attention else z


def group_log_softmax(z: torch.Tensor, group: torch.Tensor, n: int) -> torch.Tensor:
    z = z - scatter(z, group, 0, dim_size=n, reduce="max")[group]
    return z - torch.log(scatter(z.exp(), group, 0, dim_size=n, reduce="sum"))[group]


def imitation_loss(logits, batch, cand, cost, n_graphs: int, tau: float = 0.5):
    """Cross-entropy between softmax(logits) and softmax(-(cost - min)/tau), over each graph's candidates."""
    g, z, c = batch[cand], logits[cand], cost[cand]
    target = group_log_softmax(-c / tau, g, n_graphs).exp()
    return -(target * group_log_softmax(z, g, n_graphs)).sum() / n_graphs


@torch.no_grad()
def choice_metrics(logits, batch, cand, cost, n_graphs: int) -> dict:
    """Top-1 agreement with the expert and regret (extra metres of expert cost) of the argmax candidate."""
    g, z, c = batch[cand], logits[cand], cost[cand]
    zmax = scatter(z, g, 0, dim_size=n_graphs, reduce="max")
    cmin = scatter(c, g, 0, dim_size=n_graphs, reduce="min")
    is_top = z == zmax[g]
    chosen_cost = scatter(torch.where(is_top, c, torch.full_like(c, float("inf"))), g, 0, dim_size=n_graphs,
                          reduce="min")
    regret = chosen_cost - cmin
    return {"top1": float((regret < 1e-4).float().mean()), "regret": float(regret.mean()),
            "n_cand": float(cand.sum()) / n_graphs}


# ──────────────────────────────────────────────────────────────────────────────
#  Policy
# ──────────────────────────────────────────────────────────────────────────────

class GNNPolicy:
    """Ranks candidates by the trained network's logit (``runner`` policy interface)."""

    uses_vlm = True   # keep the VLM running so its features exist; use_vlm=False models ignore them

    def __init__(self, model: FrontierGNN, cfg: dict):
        self.model, self.cfg = model.eval(), cfg
        self.use_vlm = cfg["use_vlm"]
        self.name = cfg.get("name", f"gnn-{cfg['arch']}" + ("" if self.use_vlm else "-novlm"))

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "GNNPolicy":
        ckpt = torch.load(path, map_location=device, weights_only=False)
        cfg = {**ckpt["cfg"], "name": "gnn-" + os.path.splitext(os.path.basename(path))[0]}
        model = FrontierGNN(len(cfg["input_names"]), cfg["hidden"], cfg["layers"], cfg["arch"], 0.0)
        model.load_state_dict(ckpt["state_dict"])
        return cls(model.to(device), cfg)

    @torch.no_grad()
    def rank(self, d) -> np.ndarray:
        inp, e, ea, names = build_inputs(d.feats.float().cpu().numpy(), d.layer_scores.astype(np.float32),
                                         d.feat_names, d.layer_names, d.edge_index, d.cand, self.use_vlm)
        assert names == self.cfg["input_names"], (names, self.cfg["input_names"])
        z = self.model(torch.from_numpy(inp), e, ea).numpy()
        idx = np.flatnonzero(d.cand)
        return idx[np.argsort(-z[idx], kind="stable")]
