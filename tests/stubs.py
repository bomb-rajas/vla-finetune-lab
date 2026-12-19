"""Offline stand-ins for the data and model packages so the run layer is tested without real data."""
import numpy as np
import torch
from torch import nn

from vla_ft_lab.runs.trainer import masked_sq_err

EMB_DIMS = {0: 6, 1: 14}  # two fake embodiments, 6-D and 14-D


class StubDataset:
    def __init__(self, n=64, horizon=16, seed=0):
        rng = np.random.default_rng(seed)
        self.emb = np.arange(n) % 2
        mask = np.zeros((n, 14), dtype=bool)
        for i, e in enumerate(self.emb):
            mask[i, : EMB_DIMS[int(e)]] = True
        self.mask = mask
        self.state = rng.normal(size=(n, 4)).astype(np.float32)
        w = rng.normal(size=(4, 14))
        act = np.tanh(self.state @ w)[:, None, :].repeat(horizon, 1)
        self.action = (act * mask[:, None, :]).astype(np.float32)

    def __len__(self):
        return len(self.emb)

    def __getitem__(self, i):
        return {"state": self.state[i], "action": self.action[i], "action_mask": self.mask[i],
                "embodiment_id": int(self.emb[i]), "task": "stub"}


class StubPolicy(nn.Module):
    """Has a 'vision' submodule so the separate vision learning-rate group is exercised."""

    def __init__(self, horizon=16):
        super().__init__()
        self.h = horizon
        self.vision = nn.Linear(4, 8)
        self.head = nn.Linear(8, horizon * 14)

    def _predict(self, batch):
        x = torch.tanh(self.vision(batch["state"]))
        return self.head(x).view(-1, self.h, 14)

    def loss(self, batch):
        se, n = masked_sq_err(self._predict(batch), batch["action"], batch["action_mask"])
        return se.sum() / n.sum()

    def act(self, batch, steps=None):  # stochastic like a flow head; steps is accepted and ignored
        return self._predict(batch) + 0.01 * torch.randn(len(batch["state"]), self.h, 14)


