"""Flow-matching and L2 action heads.

Copied and adapted from fastflow-wam (src/fastflow_wam/models/heads.py and velocity.py):
same OT path, logit-normal t, masked explicit-Euler sampler, same ChunkMLP layout and
masking. Changes: the embodiment table is replaced by a projection of the embodiment
vector `emb`, and the action dimension is fixed to D_MAX = 14 with a per-sample mask.
The sinusoidal time embedding is copied from fastflow_wam/primitives/embeddings.py.
"""
import math

import torch
from torch import nn

D_MAX = 14


def _sin_emb(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=t.dtype, device=t.device) / half)
    args = t[:, None] * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


def _masked_mean(se: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    return (se * m).sum() / m.expand_as(se).sum().clamp_min(1)


class ChunkMLP(nn.Module):
    """Conditional MLP over a flattened action chunk; inactive dims are zeroed on input and output."""

    def __init__(self, feat_dim: int, emb_dim: int, horizon: int, hidden: int = 256, t_dim: int = 32):
        super().__init__()
        self.H, self.t_dim = horizon, t_dim
        self.x_enc = nn.Linear(horizon * D_MAX, hidden)
        self.t_enc = nn.Linear(t_dim, hidden)
        self.obs_enc = nn.Linear(feat_dim, hidden)
        self.emb_enc = nn.Linear(emb_dim, hidden)
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, horizon * D_MAX))

    def forward(self, x, t, feat, emb, mask):
        """x [B,H,D], t [B], feat [B,F], emb [B,E], mask [B,D] bool -> [B,H,D]."""
        m = mask[:, None, :].to(x.dtype)
        h = (self.x_enc((x * m).flatten(1)) + self.t_enc(_sin_emb(t, self.t_dim))
             + self.obs_enc(feat) + self.emb_enc(emb))
        return self.out(h).view(-1, self.H, D_MAX) * m


class FlowHead(nn.Module):
    def __init__(self, feat_dim: int, emb_dim: int, horizon: int, hidden: int = 256):
        super().__init__()
        self.H = horizon
        self.net = ChunkMLP(feat_dim, emb_dim, horizon, hidden)

    def forward(self, feat, emb, x_t, t, mask=None):
        """Predicted velocity for x_t at time t in [0,1]."""
        if mask is None:
            mask = torch.ones(x_t.shape[0], D_MAX, dtype=torch.bool, device=x_t.device)
        return self.net(x_t, t, feat, emb, mask)

    def loss(self, feat, emb, action, action_mask, embodiment_id):
        """embodiment_id is unused: `emb` already encodes the embodiment. Kept to match VLAPolicy.loss."""
        m = action_mask[:, None, :].to(action.dtype)
        x1 = action * m
        x0 = torch.randn_like(x1) * m
        t = torch.sigmoid(torch.randn(x1.shape[0], device=action.device))  # logit-normal t
        x_t = (1 - t.view(-1, 1, 1)) * x0 + t.view(-1, 1, 1) * x1
        u = x1 - x0
        v = self.forward(feat, emb, x_t, t, action_mask)
        return _masked_mean((v - u) ** 2, m)

    @torch.no_grad()
    def sample(self, feat, emb, action_mask, steps: int = 16):
        m = action_mask[:, None, :].to(feat.dtype)
        x = torch.randn(feat.shape[0], self.H, D_MAX, dtype=feat.dtype, device=feat.device) * m
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((feat.shape[0],), i * dt, dtype=feat.dtype, device=feat.device)
            x = x + dt * self.forward(feat, emb, x, t, action_mask)  # explicit Euler
        return x * m


class L2Head(nn.Module):
    """Direct regression of the action chunk; the network is called with zero x and t."""

    def __init__(self, feat_dim: int, emb_dim: int, horizon: int, hidden: int = 256):
        super().__init__()
        self.H = horizon
        self.net = ChunkMLP(feat_dim, emb_dim, horizon, hidden)

    def _pred(self, feat, emb, mask):
        z = torch.zeros(feat.shape[0], self.H, D_MAX, dtype=feat.dtype, device=feat.device)
        return self.net(z, torch.zeros(feat.shape[0], dtype=feat.dtype, device=feat.device), feat, emb, mask)

    def loss(self, feat, emb, action, action_mask, embodiment_id):
        """embodiment_id is unused: `emb` already encodes the embodiment. Kept to match VLAPolicy.loss."""
        m = action_mask[:, None, :].to(action.dtype)
        return _masked_mean((self._pred(feat, emb, action_mask) - action * m) ** 2, m)

    @torch.no_grad()
    def sample(self, feat, emb, action_mask, steps: int = 1):
        """steps is ignored (single forward pass); kept for a common sampler signature."""
        return self._pred(feat, emb, action_mask)
