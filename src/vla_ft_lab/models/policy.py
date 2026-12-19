"""VLAPolicy: backbone + embodiment embedding + action head (flow or L2)."""
import torch
from torch import nn

from vla_ft_lab.models.heads import L2Head, FlowHead


class EmbodimentEmbedding(nn.Module):
    def __init__(self, n_embodiments: int, dim: int):
        super().__init__()
        self.table = nn.Embedding(n_embodiments, dim)

    def forward(self, embodiment_id: torch.Tensor) -> torch.Tensor:
        return self.table(embodiment_id)


class VLAPolicy(nn.Module):
    def __init__(self, backbone: nn.Module, n_embodiments: int, emb_dim: int, horizon: int,
                 state_dim: int, head: str = "flow", hidden: int = 256):
        super().__init__()
        self.backbone = backbone
        self.embodiment = EmbodimentEmbedding(n_embodiments, emb_dim)
        cls = {"flow": FlowHead, "l2": L2Head}[head]
        self.head = cls(backbone.feat_dim + state_dim, emb_dim, horizon, hidden)

    def _context(self, batch):
        feat = self.backbone(batch["image"], batch["tokens"])
        return torch.cat([feat, batch["state"]], -1), self.embodiment(batch["embodiment_id"])

    def loss(self, batch):
        feat, emb = self._context(batch)
        return self.head.loss(feat, emb, batch["action"], batch["action_mask"], batch["embodiment_id"])

    @torch.no_grad()
    def act(self, batch, steps: int = 16):
        feat, emb = self._context(batch)
        return self.head.sample(feat, emb, batch["action_mask"], steps=steps)


def set_trainable(policy: VLAPolicy, vision: bool, backbone: bool, lora: bool) -> None:
    """Head and embodiment stay trainable. Backbone params whose name contains 'vision' follow
    `vision`, other backbone params follow `backbone`, LoRA adapters ('lora_' in name) follow `lora`."""
    for name, p in policy.named_parameters():
        if "lora_" in name:
            p.requires_grad_(lora)
        elif name.startswith("backbone."):
            p.requires_grad_(vision if "vision" in name else backbone)
        else:
            p.requires_grad_(True)
