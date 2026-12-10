"""Per-node, per-heading memory of VLM readings, stored as GPU tensors indexed by node ID.

For node i and heading bin k the memory keeps a confidence-weighted running
mean of the scores written there:

    value[i, k] = sum_j(w_j * v_j) / sum_j(w_j)

where w_j is the reading's weight (scorer confidence x angular falloff). With
``decay < 1`` older evidence is down-weighted each time a cell is rewritten,
turning the mean into a moving average.

Like ``ExternalLayer``, storage is indexed by the graph's stable node IDs
(never array positions), so it survives node merges/removals: removed IDs are
simply never read again.
"""

from __future__ import annotations

import math

import torch


class NodeHeadingMemory:
    FEATURE_NAMES = (
        "vlm_best_value",   # max over observed heading bins
        "vlm_best_cos",     # heading of that bin, as cos/sin
        "vlm_best_sin",
        "vlm_best_conf",    # evidence at that bin, 1 - exp(-sum of weights)
        "vlm_observed",     # 1 if any bin has a reading
        "vlm_mean_value",   # mean over observed bins
    )

    def __init__(self, n_bins: int = 8, device: str | torch.device = "cuda", decay: float = 1.0):
        if not 0.0 < decay <= 1.0:
            raise ValueError("decay must be in (0, 1]")
        self.K = n_bins
        self.device = torch.device(device)
        self.decay = decay
        self._w = torch.zeros(0, n_bins, device=self.device)    # sum of weights
        self._wv = torch.zeros(0, n_bins, device=self.device)   # sum of weight * value
        self._n = torch.zeros(0, n_bins, device=self.device)    # number of readings

    # ── helpers ──────────────────────────────────────────────────────────────

    def heading_bin(self, yaw: torch.Tensor | float) -> torch.Tensor:
        yaw = torch.as_tensor(yaw, dtype=torch.float32, device=self.device)
        frac = torch.remainder(yaw, 2 * math.pi) / (2 * math.pi)
        return (frac * self.K).floor().long() % self.K

    def bin_center(self, bins: torch.Tensor) -> torch.Tensor:
        return (bins.float() + 0.5) * (2 * math.pi / self.K)

    def _grow(self, max_id: int):
        cap = self._w.shape[0]
        if max_id < cap:
            return
        new = max(max_id + 1, 2 * cap, 64)
        for name in ("_w", "_wv", "_n"):
            old = getattr(self, name)
            buf = torch.zeros(new, self.K, device=self.device)
            buf[:cap] = old
            setattr(self, name, buf)

    @property
    def capacity(self) -> int:
        return self._w.shape[0]

    # ── write / read ─────────────────────────────────────────────────────────

    def write(self, node_ids: torch.Tensor, bins: torch.Tensor, values: torch.Tensor, weights: torch.Tensor):
        """Add readings. All args are (M,); duplicate (node, bin) pairs accumulate."""
        node_ids = torch.as_tensor(node_ids, device=self.device).long()
        bins = torch.as_tensor(bins, device=self.device).long() % self.K
        values = torch.as_tensor(values, dtype=torch.float32, device=self.device)
        weights = torch.as_tensor(weights, dtype=torch.float32, device=self.device)
        keep = (node_ids >= 0) & (weights > 0)
        node_ids, bins, values, weights = node_ids[keep], bins[keep], values[keep], weights[keep]
        if node_ids.numel() == 0:
            return
        self._grow(int(node_ids.max()))
        flat = node_ids * self.K + bins
        w, wv, n = self._w.view(-1), self._wv.view(-1), self._n.view(-1)
        if self.decay < 1.0:
            touched = flat.unique()
            w[touched] *= self.decay
            wv[touched] *= self.decay
        w.index_add_(0, flat, weights)
        wv.index_add_(0, flat, weights * values)
        n.index_add_(0, flat, torch.ones_like(weights))

    def read(self, node_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(N, K) value, confidence and reading count. Unobserved cells are 0."""
        node_ids = torch.as_tensor(node_ids, device=self.device).long()
        N = node_ids.shape[0]
        value = torch.zeros(N, self.K, device=self.device)
        conf = torch.zeros(N, self.K, device=self.device)
        count = torch.zeros(N, self.K, device=self.device)
        inside = (node_ids >= 0) & (node_ids < self.capacity)
        if inside.any():
            ids = node_ids[inside]
            w, wv = self._w[ids], self._wv[ids]
            value[inside] = torch.where(w > 0, wv / w.clamp_min(1e-9), torch.zeros_like(w))
            conf[inside] = 1.0 - torch.exp(-w)
            count[inside] = self._n[ids]
        return value, conf, count

    def node_value(self, node_ids: torch.Tensor) -> torch.Tensor:
        """(N,) best value over observed headings (0 if the node has no readings)."""
        value, _, count = self.read(node_ids)
        return torch.where(count > 0, value, torch.full_like(value, -1.0)).max(dim=1).values.clamp_min(0.0)

    def node_features(self, node_ids: torch.Tensor) -> torch.Tensor:
        """(N, 6) policy features, columns as in ``FEATURE_NAMES``."""
        value, conf, count = self.read(node_ids)
        observed = count > 0
        masked = torch.where(observed, value, torch.full_like(value, -1.0))
        best_val, best_bin = masked.max(dim=1)
        any_obs = observed.any(dim=1)
        heading = self.bin_center(best_bin)
        best_conf = conf.gather(1, best_bin.unsqueeze(1)).squeeze(1)
        mean_val = (value * observed).sum(1) / observed.sum(1).clamp_min(1)
        z = torch.zeros_like(best_val)
        return torch.stack([
            torch.where(any_obs, best_val, z),
            torch.where(any_obs, torch.cos(heading), z),
            torch.where(any_obs, torch.sin(heading), z),
            torch.where(any_obs, best_conf, z),
            any_obs.float(),
            mean_val,
        ], dim=1)
