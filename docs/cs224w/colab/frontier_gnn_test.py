# Code cells of frontier_gnn.ipynb, for testing outside a notebook (plt.show is non-blocking).
import matplotlib; matplotlib.use('Agg')

# %% cell 2
# Setup: install PyTorch Geometric if it is missing, download and unpack the data bundle (recorded decisions,
# example maps, trained checkpoints and closed-loop results), then import everything the notebook uses.
import importlib.util, os, re, subprocess, sys, urllib.request, zipfile

if importlib.util.find_spec("torch_geometric") is None:              # Colab ships torch but not PyG
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch_geometric"], check=True)

BUNDLE_URL = "https://github.com/jcai2565/frontier-gnn-colab/releases/download/v1/frontier_gnn_bundle.zip"
BUNDLE = os.environ.get("BUNDLE_DIR", "bundle")                      # set BUNDLE_DIR to use a local copy instead
if not os.path.isdir(BUNDLE):                                        # download only once per runtime
    assert BUNDLE_URL.startswith("http"), "set BUNDLE_URL to the bundle's download link"
    url = BUNDLE_URL
    drive_id = re.search(r"/d/([\w-]+)|[?&]id=([\w-]+)", url) if "google.com" in url else None
    if drive_id:                                            # Google Drive share link -> direct download
        url = ("https://drive.usercontent.google.com/download?export=download&confirm=t&id="
               + (drive_id.group(1) or drive_id.group(2)))
    print("downloading the data bundle (~65 MB) ...")
    urllib.request.urlretrieve(url, "bundle.zip")
    if not zipfile.is_zipfile("bundle.zip"):
        raise RuntimeError("the download is not a zip file: is the bundle shared as 'Anyone with the link'?")
    zipfile.ZipFile("bundle.zip").extractall(".")          # unpacks into ./bundle

import glob, json, time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"          # a GPU runtime trains ~5x faster, CPU also works
torch.manual_seed(0)                                             # fixed seeds so reruns give the same numbers
np.random.seed(0)
print("device:", DEVICE, "| bundle:", sorted(os.listdir(BUNDLE)))

# %% cell 3
# Plot styling. Color follows the method throughout: blue = GNN student, orange = hand-tuned library score,
# aqua = student without VLM inputs, gray = reference baselines.
SURFACE, INK, INK2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
GROUP_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "font.size": 10})

RES = 0.05                         # meters per map cell
UNKNOWN, FREE, OCC = -1, 0, 100    # occupancy-grid convention
FRONTIER = 2                       # node type of frontier nodes in the navigation graph


def map_rgb(grid):
    """Turn an occupancy grid (H, W) into an RGB image: free = white, unknown = light gray, occupied = dark gray."""
    img = np.ones(grid.shape + (3,))
    img[grid == UNKNOWN] = (0.94, 0.94, 0.93)
    img[grid == OCC] = (0.29, 0.29, 0.29)
    return img


def frontier_cells(b):
    """Boolean mask of frontier cells in occupancy grid b: free cells with at least one unknown 4-neighbor,
    i.e. the boundary between what the robot has seen and what it has not."""
    unk = b == UNKNOWN
    nb = np.zeros_like(unk)                       # nb[r, c] = some up/down/left/right neighbor is unknown
    nb[1:] |= unk[:-1]; nb[:-1] |= unk[1:]; nb[:, 1:] |= unk[:, :-1]; nb[:, :-1] |= unk[:, 1:]
    return (b == FREE) & nb


def show_map(ax, grid, title=None):
    """Draw an occupancy grid on a matplotlib axis in meters (origin bottom-left), with no ticks or frame."""
    H, W = grid.shape
    ax.imshow(map_rgb(grid), origin="lower", extent=[0, W * RES, 0, H * RES], interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, loc="left", fontsize=10, color=INK)

# %% cell 5
# One recorded episode: the hidden floor plan, then the robot's map (its "belief") at six moments.
fr = np.load(f"{BUNDLE}/examples/frames.npz")
fig, axes = plt.subplots(1, 7, figsize=(17, 3.2))
show_map(axes[0], fr["gt"], "true floor plan (hidden)")
axes[0].scatter(*fr["goal"], s=160, marker="*", color=INK, zorder=5)
for j, ax in enumerate(axes[1:]):
    b, tr = fr[f"belief_{j}"], fr[f"traj_{j}"]        # the map so far and the path driven so far
    show_map(ax, b, f"step {fr['steps'][j]}")
    rr, cc = np.nonzero(frontier_cells(b))             # frontier cells, plotted at their cell centers
    ax.scatter((cc + 0.5) * RES, (rr + 0.5) * RES, s=1, color=BLUE, zorder=2)
    ax.plot(*tr.T, color=INK2, lw=1.2, ls="--", zorder=3)
    ax.scatter(*tr[-1], s=40, color=INK, zorder=4)
    ax.scatter(*fr["goal"], s=160, marker="*", color=INK, zorder=5)
plt.tight_layout(); plt.show()

# %% cell 7
def load_example(i):
    """Load saved decision i as a dict: the robot's map ("belief"), robot and goal positions, the path so far,
    the full navigation graph (full_pos, full_ei, full_types), the rarefied graph G_s (gs_nodes, gs_ei, gs_cand,
    gs_reps, gs_cost) and, per frontier group, the full-graph frontier nodes it merges ("members")."""
    z = np.load(f"{BUNDLE}/examples/ex{i}.npz")
    ex = {k: z[k] for k in z.files if k != "meta"}
    ex["meta"] = json.loads(str(z["meta"]))                 # feature and layer names
    ptr = ex["members_ptr"]                                  # group g's members are members_flat[ptr[g]:ptr[g+1]]
    ex["members"] = [ex["members_flat"][ptr[g]:ptr[g + 1]] for g in range(len(ptr) - 1)]
    ex["gs_pos"] = ex["full_pos"][ex["gs_nodes"]]            # G_s nodes are a subset of the full graph's nodes
    return ex


def crop(ax, ex, m=1.5):
    """Zoom an axis to the explored part of the map plus the goal, with a margin of m meters."""
    known = np.argwhere(ex["belief"] != UNKNOWN)
    (r0, c0), (r1, c1) = known.min(0), known.max(0)
    ax.set_xlim(min(c0 * RES, ex["goal"][0]) - m, max(c1 * RES, ex["goal"][0]) + m)
    ax.set_ylim(min(r0 * RES, ex["goal"][1]) - m, max(r1 * RES, ex["goal"][1]) + m)


ex = load_example(0)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
pos, ei, types = ex["full_pos"], ex["full_ei"], ex["full_types"]

# Left: the full navigation graph, frontier nodes in blue
show_map(axes[0], ex["belief"], f"full navigation graph: {len(pos)} nodes")
for u, v in ei.T:
    axes[0].plot(*pos[[u, v]].T, color="#c9c9c9", lw=0.6, zorder=1)
axes[0].scatter(*pos[types != FRONTIER].T, s=6, color="#a0a0a0", zorder=2)
axes[0].scatter(*pos[types == FRONTIER].T, s=16, color=BLUE, zorder=3)

# Right: G_s; each frontier group's merged nodes share a color, and its representative is the large numbered dot
show_map(axes[1], ex["belief"], f"rarefied graph G_s: {len(ex['gs_nodes'])} nodes, {len(ex['members'])} frontier groups")
for u, v in ex["gs_ei"].T:
    axes[1].plot(*ex["gs_pos"][[u, v]].T, color=INK2, lw=1.4, zorder=2)
for g, m in enumerate(ex["members"]):
    axes[1].scatter(*pos[m].T, s=12, color=GROUP_COLORS[g % 8], zorder=3)
for g, r in enumerate(ex["gs_reps"]):
    axes[1].scatter(*ex["gs_pos"][r], s=120, color=GROUP_COLORS[g % 8], edgecolor=SURFACE, lw=1.5, zorder=4)
    axes[1].annotate(str(g), ex["gs_pos"][r], xytext=(6, 6), textcoords="offset points", fontsize=9, color=INK)

# Both panels: path so far (dashed), robot (dot) and goal (star)
for ax in axes:
    ax.plot(*ex["traj"].T, color=INK2, lw=1.2, ls="--", zorder=3)
    ax.scatter(*ex["robot"], s=70, color=INK, edgecolor=SURFACE, lw=1.5, zorder=5)
    ax.scatter(*ex["goal"], s=200, marker="*", color=INK, zorder=5)
    crop(ax, ex)
plt.tight_layout(); plt.show()

# %% cell 9
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from torch_geometric.data import Data
from torch_geometric.utils import scatter, to_undirected

SCALE, UNREACHABLE = 10.0, 50.0    # positions and lengths are fed in units of 10 m; unreachable nodes get 50 m


def graph_dist_from_robot(rel_m, ei):
    """Path length (m) from the robot to every node: straight to the nearest node, then along edges.

    rel_m: (N, 2) node positions relative to the robot, in meters. ei: (2, E) edge list.
    Returns an (N,) array; nodes not connected to the robot's nearest node get inf."""
    n = len(rel_m)
    src = int(np.argmin(np.linalg.norm(rel_m, axis=1)))               # the node the robot is standing at
    if ei.shape[1] == 0:
        d = np.full(n, np.inf); d[src] = 0.0
    else:
        w = np.linalg.norm(rel_m[ei[0]] - rel_m[ei[1]], axis=1) + 1e-6  # edge weight = length (never exactly 0)
        d = dijkstra(csr_matrix((w, (ei[0], ei[1])), shape=(n, n)), directed=False, indices=src)
    return d + np.linalg.norm(rel_m[src])


def build_inputs(x, layers, feat_names, layer_names, ei, cand, use_vlm=True):
    """Assemble the model inputs for one recorded decision.

    x: (N, F) raw node features, layers: (N, L) per-node scores from the graph library, ei: (2, E) directed edges,
    cand: (N,) bool mask of the frontier-group representatives. With use_vlm=False the VLM inputs are dropped
    (the no-VLM ablation).
    Returns node inputs (N, 16), undirected edge_index (2, E'), edge lengths (E', 1) in units of 10 m,
    the input names, and the raw graph distance from the robot in meters (used by the nearest-frontier baseline)."""
    keep = [i for i, n in enumerate(feat_names) if use_vlm or not n.startswith("vlm_")]
    lay = ["exploration"] + (["vlm_goal"] if use_vlm else [])          # library scores used as inputs
    rel_m = x[:, [feat_names.index("rel_x"), feat_names.index("rel_y")]] * SCALE
    gd = graph_dist_from_robot(rel_m, ei)
    reach = np.isfinite(gd)
    gdn = np.where(reach, gd, UNREACHABLE) / SCALE                     # finite and scaled for the network
    inp = np.concatenate([x[:, keep], layers[:, [layer_names.index(n) for n in lay]],
                          gdn[:, None], reach[:, None], cand[:, None]], axis=1).astype(np.float32)
    names = [feat_names[i] for i in keep] + lay + ["graph_dist", "reachable", "is_candidate"]
    e = torch.as_tensor(ei, dtype=torch.long)
    if e.numel():
        e = to_undirected(e, num_nodes=len(x))                         # messages flow both ways along an edge
    length = np.linalg.norm(rel_m[e[0].numpy()] - rel_m[e[1].numpy()], axis=1) / SCALE if e.numel() else np.zeros(0)
    return inp, e, torch.as_tensor(length, dtype=torch.float32).unsqueeze(1), names, gd


def load_decisions(split, use_vlm=True, max_episodes=None):
    """Every recorded decision of a split ("round0", "round1" or "heldout") as a PyG Data object.

    Each Data holds the model inputs (x, edge_index, edge_attr), the candidate mask (cand), the expert cost of
    every candidate (cost, meters), its episode number, and three extras for the hand-made baselines: the raw
    graph distance (gd), the library's exploration score (lib) and its VLM score (vlm).
    Returns (list of Data, list of input names)."""
    graphs, names = [], None
    files = sorted(glob.glob(f"{BUNDLE}/decisions/{split}/*.npz"))[:max_episodes]
    for k, path in enumerate(files):                       # one file per episode
        z = np.load(path)
        meta = json.loads(str(z["meta"]))
        fn, ln = meta["feat_names"], meta["layer_names"]
        npt, ept = z["node_ptr"], z["edge_ptr"]            # decision i = nodes npt[i]:npt[i+1], edges ept[i]:ept[i+1]
        for i in range(len(npt) - 1):
            a, b = npt[i], npt[i + 1]
            cand, cost = z["cand"][a:b], z["cost"][a:b]
            if cand.sum() == 0 or not np.isfinite(cost[cand]).any():
                continue                                    # no candidate the expert could score: skip
            inp, e, ea, names, gd = build_inputs(z["x"][a:b], z["layers"][a:b], fn, ln,
                                                 z["edge_index"][:, ept[i]:ept[i + 1]], cand, use_vlm)
            ok = cand & np.isfinite(cost)                   # candidates with a finite expert cost
            graphs.append(Data(x=torch.from_numpy(inp), edge_index=e, edge_attr=ea, cand=torch.from_numpy(ok),
                               cost=torch.from_numpy(np.where(np.isfinite(cost), cost, 0).astype(np.float32)),
                               episode=torch.tensor([k]),
                               gd=torch.from_numpy(np.where(np.isfinite(gd), gd, 1e9).astype(np.float32)),
                               lib=torch.from_numpy(z["layers"][a:b, ln.index("combined")].copy()),
                               vlm=torch.from_numpy(z["layers"][a:b, ln.index("vlm_goal")].copy())))
    return graphs, names


# Load the 5,047 held-out test decisions; every offline score in this notebook is measured on them
t0 = time.time()
heldout, input_names = load_decisions("heldout")
print(f"held-out test set: {len(heldout)} decisions from 300 episodes ({time.time() - t0:.0f}s)")
print("inputs:", input_names)
print(heldout[0])

# %% cell 11
# The Section 2 decision as the expert sees it: the cost of every candidate group, and its pick (circled)
fig, ax = plt.subplots(figsize=(7.5, 5.6))
show_map(ax, ex["belief"], "expert cost of each frontier group (m); circled = expert's pick")
for u, v in ex["gs_ei"].T:
    ax.plot(*ex["gs_pos"][[u, v]].T, color=INK2, lw=1.2, zorder=2)
cand = np.flatnonzero(ex["gs_cand"])                # indices of the candidate groups in G_s
best = cand[np.argmin(ex["gs_cost"][cand])]         # the expert picks the cheapest one
for i in cand:
    ax.scatter(*ex["gs_pos"][i], s=90, color=BLUE, edgecolor=SURFACE, lw=1.5, zorder=4)
    ax.annotate(f"{ex['gs_cost'][i]:.1f}", ex["gs_pos"][i], xytext=(12, 9), textcoords="offset points", fontsize=9)
ax.scatter(*ex["gs_pos"][best], s=380, facecolor="none", edgecolor=INK, lw=1.6, zorder=5)
ax.scatter(*ex["robot"], s=70, color=INK, edgecolor=SURFACE, lw=1.5, zorder=5)
ax.scatter(*ex["goal"], s=200, marker="*", color=INK, zorder=5)
crop(ax, ex)
plt.show()

# %% cell 13
def regret_of(pick_fn, graphs):
    """Score a hand-made rule offline.

    pick_fn(g, idx) gets a decision g and the indices idx of its candidates, and returns the chosen node index.
    Returns (mean regret in meters, fraction of decisions where the pick matches the expert's)."""
    reg = []
    for g in graphs:
        c = g.cand.numpy()
        idx = np.flatnonzero(c)
        cost = g.cost.numpy()
        reg.append(cost[pick_fn(g, idx)] - cost[idx].min())   # extra expert cost over the expert's own pick
    reg = np.array(reg)
    return reg.mean(), (reg < 1e-4).mean()


# The four baselines, each a rule "decision -> candidate index"
rng = np.random.default_rng(0)
rules = {
    "random": lambda g, idx: rng.choice(idx),
    "nearest": lambda g, idx: idx[np.argmin(g.gd.numpy()[idx])],
    "library score": lambda g, idx: idx[np.argmax(g.lib.numpy()[idx])],
    "VLM only": lambda g, idx: idx[np.argmax(g.vlm.numpy()[idx])],
}
offline = {}                                    # method name -> (regret, agreement); later cells add to it
for name, fn in rules.items():
    offline[name] = regret_of(fn, heldout)
    print(f"{name:14s} regret {offline[name][0]:.2f} m   agrees with expert {offline[name][1]:.0%}")

# %% cell 16
from torch_geometric.nn import GATv2Conv, GCNConv
from torch_geometric.utils import k_hop_subgraph

# The 16 node inputs and the edges of the Section 2 decision's G_s, exactly as the model will see them
inp, e, ea, _, _ = build_inputs(ex["x"], ex["layers"], ex["meta"]["feat_names"], ex["meta"]["layer_names"],
                                ex["gs_ei"], ex["gs_cand"])
x, n = torch.from_numpy(inp), inp.shape[0]
print(f"G_s of the Section 2 decision: {n} nodes, {e.shape[1]} directed edges (each undirected edge twice)")

# GCN by hand: add self-loops, normalize each entry by sqrt(d_u * d_v), then transform and sum
torch.manual_seed(0)
gcn = GCNConv(x.shape[1], 4, bias=False)
W = gcn.lin.weight                                    # (4, 16): the shared weight matrix
A = torch.zeros(n, n); A[e[1], e[0]] = 1.0            # A[v, u] = 1 when u sends a message to v
A_hat = A + torch.eye(n)                              # self-loops: a node also hears itself
d = A_hat.sum(1)
by_hand = (A_hat / torch.sqrt(d[:, None] * d[None, :])) @ (x @ W.T)
print("GCN by hand vs GCNConv, largest difference:", float((by_hand - gcn(x, e)).abs().max()))

# Receptive field: how much of G_s reaches the robot's node after 1, 2, 3 layers?
robot = int(np.argmin(np.linalg.norm(ex["gs_pos"] - ex["robot"], axis=1)))   # G_s node closest to the robot
for k in (1, 2, 3):
    subset, _, _, _ = k_hop_subgraph(robot, k, e, num_nodes=n)                  # nodes within k hops
    print(f"after {k} layer(s), the robot's node has heard from {len(subset)} of {n} nodes")

# One (untrained) GATv2 layer: the attention over each node's incoming edges sums to 1
gat_layer = GATv2Conv(x.shape[1], 8, heads=1, edge_dim=1)
out, (ei_att, alpha) = gat_layer(x, e, ea, return_attention_weights=True)
into = ei_att[1] == robot
print(f"attention into the robot's node from {int(into.sum())} senders (itself included):",
      np.round(alpha[into, 0].detach().numpy(), 2), " sum =", round(float(alpha[into].sum()), 3))

# %% cell 19
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATv2Conv, GCNConv, SAGEConv


class FrontierGNN(nn.Module):
    """Frontier-selection policy: encoder MLP -> K residual graph layers -> one logit per node.

    arch picks the graph layer: "gatv2" (4 attention heads that also see the edge length), "gcn", "sage"
    (GraphSAGE), or "mlp" (no graph layers: each node is scored from its own inputs only).
    Only the logits of candidate nodes are used; a softmax over them gives the probability of each frontier group."""

    def __init__(self, in_dim, hidden=64, layers=3, arch="gatv2", dropout=0.1):
        """in_dim inputs per node, hidden units per layer, layers graph layers, dropout on each layer's message."""
        super().__init__()
        self.arch = arch
        self.register_buffer("mean", torch.zeros(in_dim))      # input normalization, set from the training set
        self.register_buffer("std", torch.ones(in_dim))
        self.enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.convs, self.norms = nn.ModuleList(), nn.ModuleList()
        for _ in range(0 if arch == "mlp" else layers):
            if arch == "gatv2":
                conv = GATv2Conv(hidden, hidden // 4, heads=4, edge_dim=1)   # attention can use the edge length
            elif arch == "gcn":
                conv = GCNConv(hidden, hidden)
            else:
                conv = SAGEConv(hidden, hidden)
            self.convs.append(conv)
            self.norms.append(nn.LayerNorm(hidden))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x, edge_index, edge_attr=None, return_attention=False):
        """Score every node. x: (N, in_dim), edge_index: (2, E), edge_attr: (E, 1) edge lengths (GATv2 only).

        Returns (N,) logits, plus each layer's (edge_index, attention weights) if return_attention is set."""
        h = self.enc((x - self.mean) / self.std)
        att = []
        for conv, norm in zip(self.convs, self.norms):
            if self.arch == "gatv2" and return_attention:
                m, (ei_a, alpha) = conv(h, edge_index, edge_attr, return_attention_weights=True)
                att.append((ei_a, alpha))
            elif self.arch == "gatv2":
                m = conv(h, edge_index, edge_attr)
            else:
                m = conv(h, edge_index)                          # GCN and GraphSAGE ignore edge features
            h = norm(h + self.drop(torch.relu(m)))               # residual: keep what the node knew, add what it heard
        z = self.head(h).squeeze(-1)
        return (z, att) if return_attention else z


def group_log_softmax(z, group, n):
    """log-softmax of z computed separately within each graph of a PyG batch.

    group[i] is the graph that entry i belongs to (PyG's batch vector), n the number of graphs."""
    z = z - scatter(z, group, 0, dim_size=n, reduce="max")[group]                      # for numerical stability
    return z - torch.log(scatter(z.exp(), group, 0, dim_size=n, reduce="sum"))[group]


def imitation_loss(logits, batch, cand, cost, n_graphs, tau=0.5):
    """Soft-target cross-entropy between the student and the expert, averaged over the graphs in the batch.

    The target puts probability proportional to exp(-cost / tau) on each candidate, so near-ties with the
    expert's pick are "less wrong" than distant ones (tau in meters)."""
    g, z, c = batch[cand], logits[cand], cost[cand]                   # candidates only
    target = group_log_softmax(-c / tau, g, n_graphs).exp()           # soft expert targets
    return -(target * group_log_softmax(z, g, n_graphs)).sum() / n_graphs


@torch.no_grad()
def choice_metrics(logits, batch, cand, cost, n_graphs):
    """Summed regret (m) and number of expert agreements of each graph's highest-scoring candidate in a batch."""
    g, z, c = batch[cand], logits[cand], cost[cand]
    zmax = scatter(z, g, 0, dim_size=n_graphs, reduce="max")            # best logit per graph
    cmin = scatter(c, g, 0, dim_size=n_graphs, reduce="min")            # expert's cost per graph
    chosen = scatter(torch.where(z == zmax[g], c, torch.full_like(c, float("inf"))), g, 0, dim_size=n_graphs,
                     reduce="min")                                      # cost of the student's pick
    regret = chosen - cmin
    return float(regret.sum()), float((regret < 1e-4).float().sum())


def evaluate(model, graphs, batch_size=256):
    """Offline score of a model on a list of decisions: (mean regret in meters, fraction agreeing with the expert)."""
    model.eval()
    reg = top = n = 0.0
    for b in DataLoader(graphs, batch_size=batch_size):
        b = b.to(DEVICE)
        r, t = choice_metrics(model(b.x, b.edge_index, b.edge_attr), b.batch, b.cand, b.cost, b.num_graphs)
        reg, top, n = reg + r, top + t, n + b.num_graphs
    return reg / n, top / n

# %% cell 21
# Load the round-0 expert decisions and split them by episode: every 10th episode is the validation set
t0 = time.time()
round0, _ = load_decisions("round0")
train = [g for g in round0 if int(g.episode) % 10 != 0]
val = [g for g in round0 if int(g.episode) % 10 == 0]
print(f"{len(train)} training / {len(val)} validation decisions ({time.time() - t0:.0f}s)")
print(f"G_s size: {np.mean([g.num_nodes for g in train]):.1f} nodes on average, "
      f"{np.mean([int(g.cand.sum()) for g in train]):.1f} candidate groups")

# %% cell 22
EPOCHS = 8     # our checkpoints: 20 epochs, offline, on the same data. 8 gets most of the way (~1 min/model on a T4)


def train_student(arch, train, val, epochs=EPOCHS, hidden=64, layers=3, lr=1e-3, tau=0.5, seed=0):
    """Train one FrontierGNN by imitating the expert, and keep the epoch with the lowest validation regret.

    AdamW with a cosine learning-rate schedule, batches of 128 decisions, gradient clipping at 1.0.
    Returns (trained model, list of validation regrets per epoch)."""
    torch.manual_seed(seed)
    in_dim = train[0].x.shape[1]
    model = FrontierGNN(in_dim, hidden, layers, arch).to(DEVICE)
    x = torch.cat([g.x for g in train])                                       # normalize inputs with training stats
    model.mean.copy_(x.mean(0)); model.std.copy_(x.std(0).clamp_min(1e-3))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state, curve = float("inf"), None, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        for b in DataLoader(train, batch_size=128, shuffle=True):             # 128 decisions = one disconnected graph
            b = b.to(DEVICE)
            loss = imitation_loss(model(b.x, b.edge_index, b.edge_attr), b.batch, b.cand, b.cost, b.num_graphs, tau)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        reg, top = evaluate(model, val)
        curve.append(reg)
        if reg < best:                                                        # remember the best epoch so far
            best, best_state = reg, {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"  {arch} epoch {ep + 1}/{epochs}: validation regret {reg:.3f} m, top-1 {top:.1%}"
              f"  ({time.time() - t0:.0f}s)")
    model.load_state_dict(best_state)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  {arch}: {n_params:,} parameters, best validation regret {best:.3f} m")
    return model, curve


students = {}                                   # arch -> (model, validation curve)
for arch in ["gatv2", "gcn", "mlp"]:
    students[arch] = train_student(arch, train, val)

# %% cell 23
# Validation regret per epoch for the three students you just trained
fig, ax = plt.subplots(figsize=(6.5, 3.6))
for arch, c in [("gatv2", BLUE), ("gcn", ORANGE), ("mlp", AQUA)]:
    curve = students[arch][1]
    ax.plot(range(1, len(curve) + 1), curve, "-o", color=c, lw=2, ms=5, label=arch.upper())
ax.set_xlabel("epoch"); ax.set_ylabel("validation regret (m)")
ax.grid(True, color=GRID); ax.legend(frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.show()

# Score your students on the held-out test set and print them next to the hand-made rules
for arch in students:
    offline[f"your {arch.upper()}"] = evaluate(students[arch][0], heldout)
for k, (r, t) in offline.items():
    print(f"{k:16s} held-out regret {r:.2f} m   agrees with expert {t:.0%}")

# %% cell 26
def load_checkpoint(name):
    """Load one of our trained checkpoints from the bundle (e.g. "gatv2_gs_r1") as a FrontierGNN in eval mode."""
    ck = torch.load(f"{BUNDLE}/checkpoints/{name}.pt", map_location="cpu", weights_only=False)
    cfg = ck["cfg"]                                           # architecture and the input names it was trained on
    model = FrontierGNN(len(cfg["input_names"]), cfg["hidden"], cfg["layers"], cfg["arch"], 0.0)
    model.load_state_dict(ck["state_dict"])
    assert cfg["input_names"] == input_names                  # same 16 inputs, in the same order, as this notebook
    return model.to(DEVICE).eval()


# Notebook label -> checkpoint name: round 0, round 1 with the 30-decision cap, and round 1
ours = {"round 0 (expert data)": "gatv2_gs_r0", "round 1 + DAgger, capped": "gatv2_gs_r1cap",
        "round 1 + DAgger": "gatv2_gs_r1"}
for label, name in ours.items():
    r, t = evaluate(load_checkpoint(name), heldout)
    offline[f"our GATv2, {label}"] = (r, t)
    print(f"GATv2 {label:26s} held-out regret {r:.2f} m   agrees with expert {t:.0%}")

# %% cell 28
def load_rows(name):
    """Read a closed-loop results file from the bundle: one dict per episode (policy, scorer, noise, spl, ...)."""
    with open(f"{BUNDLE}/results/{name}") as f:
        return [json.loads(l) for l in f if l.strip()]


def boot_ci(x, n=2000, seed=0):
    """Mean of x and its 95% bootstrap confidence interval (n resamples): returns (mean, low, high)."""
    x = np.asarray(x, float)
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)   # means of n resamples
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def spl(rows, policy, scorer=None, noise=None):
    """Mean SPL with 95% CI over the episodes of one policy, optionally only those with a given VLM scorer
    ("mock" = oracle with noise, "prescored" = Claude, "prescored-siglip" = SigLIP) and noise level."""
    v = [r["spl"] for r in rows if r["policy"] == policy and (scorer is None or r.get("scorer") == scorer)
         and (noise is None or (r.get("noise") is not None and abs(r["noise"] - noise) < 1e-6))]
    return boot_ci(v)


# Left: offline regret of each checkpoint (from the previous cell). Right: its closed-loop SPL in the 2-D simulator.
sim_gs = load_rows("sim2d_gnn_gs.jsonl") + load_rows("sim2d_gnn_gs_cap.jsonl") + load_rows("sim2d_baselines_gs.jsonl")
fig, axes = plt.subplots(1, 2, figsize=(11, 2.9), sharey=True)
labels = list(ours)
for i, label in enumerate(labels):
    y = len(labels) - 1 - i                                   # first label at the top
    r, _ = offline[f"our GATv2, {label}"]
    axes[0].scatter(r, y, s=70, color=BLUE)
    axes[0].annotate(f"{r:.2f} m", (r, y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9)
    m, lo, hi = spl(sim_gs, "gnn-" + ours[label], "mock", 0.1)    # oracle VLM, noise 0.1
    axes[1].plot([lo, hi], [y, y], color=BLUE, lw=2)
    axes[1].scatter(m, y, s=70, color=BLUE, zorder=3)
    axes[1].annotate(f"{m:.2f}", (hi, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
axes[0].set_yticks(range(len(labels))); axes[0].set_yticklabels(labels[::-1])
axes[0].set_xlabel("offline regret on expert states (m), lower is better")
axes[1].set_xlabel("closed-loop SPL, higher is better (dot = mean, bar = 95% CI)")
axes[0].set_xlim(0.4, 0.9); axes[1].set_xlim(0.5, 0.7)
for ax in axes:
    ax.grid(True, axis="x", color=GRID)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
plt.tight_layout(); plt.show()

# %% cell 31
def decision_inputs(ex):
    """Model inputs (x, edge_index, edge_attr) for the G_s of a saved example, already on DEVICE."""
    m = ex["meta"]
    inp, e, ea, names, _ = build_inputs(ex["x"], ex["layers"], m["feat_names"], m["layer_names"], ex["gs_ei"],
                                        ex["gs_cand"])
    return torch.from_numpy(inp).to(DEVICE), e.to(DEVICE), ea.to(DEVICE)


def show_attention(ex, model, ax):
    """Draw one decision with the model's last-layer GATv2 attention and its choice.

    Orange edge width = attention relative to chance (weight x in-degree, so 1 = uniform), the larger of the two
    directions; blue dot size and label = the policy's probability for each frontier group; black circle = the
    expert's pick; star = goal."""
    x, e, ea = decision_inputs(ex)
    with torch.no_grad():
        z, att = model(x, e, ea, return_attention=True)
    z = z.cpu().numpy()
    ei_a, alpha = (t.cpu().numpy() for t in att[-1])        # last layer's edges and attention, (E, heads)
    a = alpha.mean(1)                                         # average over the 4 heads
    indeg = np.bincount(ei_a[1], minlength=len(z))
    ratio = a * indeg[ei_a[1]]                                # 1 = what uniform attention would give
    pair = {}                                                 # undirected edge -> larger of its two directions
    for u, v, w in zip(ei_a[0], ei_a[1], ratio):
        if u != v:                                            # skip self-loops
            k = (min(u, v), max(u, v)); pair[k] = max(pair.get(k, 0.0), float(w))
    cand = np.flatnonzero(ex["gs_cand"])
    p = np.exp(z[cand] - z[cand].max()); p /= p.sum()         # softmax over the candidate groups
    expert = cand[np.argmin(ex["gs_cost"][cand])]
    P = ex["gs_pos"]
    show_map(ax, ex["belief"])
    for u, v in ex["full_ei"].T:                              # full graph faintly in the background
        ax.plot(*ex["full_pos"][[u, v]].T, color="#d4d4d4", lw=0.5, zorder=1)
    amax = max(max(pair.values(), default=1.0), 1.0 + 1e-6)
    for (u, v), w in pair.items():                            # width grows from chance (1) to the strongest edge
        ax.plot(*P[[u, v]].T, color=ORANGE, lw=0.8 + 7 * np.clip((w - 1) / (amax - 1), 0, 1), alpha=0.9,
                solid_capstyle="round", zorder=2)
    for i, pi in zip(cand, p):
        ax.scatter(*P[i], s=60 + 900 * pi, color=BLUE, alpha=0.85, edgecolor=SURFACE, lw=2, zorder=4)
        ax.annotate(f"{pi:.2f}", P[i], xytext=(9, 7), textcoords="offset points", fontsize=9, zorder=6)
    ax.scatter(*P[expert], s=420, facecolor="none", edgecolor=INK, lw=1.6, zorder=5)
    ax.plot(*ex["traj"].T, color=INK2, lw=1.2, ls="--", zorder=2)
    ax.scatter(*ex["robot"], s=80, color=INK, edgecolor=SURFACE, lw=2, zorder=6)
    ax.scatter(*ex["goal"], s=220, marker="*", color=INK, zorder=6)
    crop(ax, ex)
    agree = "agrees" if cand[np.argmax(p)] == expert else "disagrees"
    ax.set_title(f"{len(ex['full_pos'])} nodes -> {len(P)} in G_s, {len(cand)} groups; top pick p={p.max():.2f}, "
                 f"{agree} with the expert", loc="left", fontsize=9.5)


# Our final GATv2 (round 1 + DAgger) on two saved decisions: a confident one and an uncertain one
gat = load_checkpoint("gatv2_gs_r1")
fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
for ax, i in zip(axes, [0, 1]):
    show_attention(load_example(i), gat, ax)
plt.tight_layout(); plt.show()

# %% cell 34
# Closed-loop episodes per graph ("gs" = rarefied G_s, "full" = full navigation graph): R = 2-D, H = Habitat
R = {a: load_rows(f"sim2d_gnn_{a}.jsonl") + load_rows(f"sim2d_baselines_{a}.jsonl") for a in ("gs", "full")}
H = {a: load_rows(f"hab_gnn_{a}.jsonl") + load_rows(f"hab_base_{a}.jsonl") for a in ("gs", "full")}
# (label, color, policy name in the results files with {a} = graph, VLM scorer, VLM noise)
methods = [("expert (sees the map)", GRAY, "expert", None, None),
           ("GNN student (GATv2)", BLUE, "gnn-gatv2_{a}_r1", "mock", 0.1),
           ("GNN student, no VLM", AQUA, "gnn-gatv2novlm_{a}_r1", "mock", 0.1),
           ("library score + VLM", ORANGE, "frontier+vlm", "mock", 0.1),
           ("library score, no VLM", GRAY, "frontier", None, None),
           ("nearest frontier", GRAY, "nearest", None, None)]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, (title, D) in zip(axes, [("2-D floor plans", R), ("Habitat, zero-shot from 2-D", H)]):
    for i, (lab, c, pol, sc, nz) in enumerate(methods):
        y = len(methods) - 1 - i
        for a, dy, hollow in (("gs", 0.14, False), ("full", -0.14, True)):     # G_s filled dot, full graph hollow square
            m, lo, hi = spl(D[a], pol.format(a=a), sc, nz)
            ax.plot([lo, hi], [y + dy, y + dy], color=c, lw=2)
            ax.plot([m], [y + dy], "s" if hollow else "o", ms=8, color=SURFACE if hollow else c, mec=c, mew=2)
    ax.set_title(title, loc="left", fontsize=10.5)
    ax.set_xlabel("SPL (oracle VLM, noise 0.1)")
    ax.grid(True, axis="x", color=GRID)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
axes[0].set_yticks(range(len(methods))); axes[0].set_yticklabels([m[0] for m in methods][::-1])
axes[1].legend(handles=[Line2D([], [], marker="o", ls="", color=INK2, label="rarefied graph G_s"),
                        Line2D([], [], marker="s", ls="", mfc=SURFACE, mec=INK2, mew=2, label="full graph")],
               frameon=False, loc="lower right")
plt.tight_layout(); plt.show()

# %% cell 36
# SPL against the oracle VLM's noise level (2-D, G_s): solid lines use the VLM, dashed lines are the no-VLM versions
levels = [0.0, 0.1, 0.2, 0.3]
fig, ax = plt.subplots(figsize=(7, 4))
for pol, c, lab in [("gnn-gatv2_gs_r1", BLUE, "GNN student"), ("frontier+vlm", ORANGE, "library + VLM")]:
    st = [spl(R["gs"], pol, "mock", n) for n in levels]
    ax.fill_between(levels, [s[1] for s in st], [s[2] for s in st], color=c, alpha=0.15, lw=0)
    ax.plot(levels, [s[0] for s in st], "-o", color=c, lw=2, label=lab)
for pol, c, lab in [("gnn-gatv2novlm_gs_r1", AQUA, "student, no VLM"), ("frontier", GRAY, "library, no VLM")]:
    ax.axhline(spl(R["gs"], pol)[0], color=c, ls="--", lw=1.5, label=lab)
ax.set_xlabel("noise added to the oracle VLM score (std. dev.)"); ax.set_ylabel("SPL")
ax.set_xticks(levels); ax.grid(True, axis="y", color=GRID); ax.legend(frameon=False, fontsize=9)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.show()

# %% cell 38
# Mean Habitat SPL on G_s for each source of VLM scores, student vs the library score
rows = H["gs"]
print(f"{'VLM scores':22s} {'GNN student':>14s} {'library + VLM':>14s}")
for lab, sc, nz in [("oracle + noise 0.1", "mock", 0.1), ("Claude", "prescored", None),
                    ("SigLIP", "prescored-siglip", None)]:
    s = spl(rows, "gnn-gatv2_gs_r1", sc, nz)[0]
    l = spl(rows, "frontier+vlm", sc, nz)[0]
    print(f"{lab:22s} {s:14.2f} {l:14.2f}")
print(f"{'no VLM':22s} {spl(rows, 'gnn-gatv2novlm_gs_r1')[0]:14.2f} {spl(rows, 'frontier')[0]:14.2f}")
