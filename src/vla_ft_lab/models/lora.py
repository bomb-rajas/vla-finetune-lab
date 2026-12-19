"""Minimal LoRA: own implementation, no peft dependency."""
import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    """y = base(x) + scale * x A^T B^T, with B zero-initialised so the output starts equal to base."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scale = alpha / r
        self.merged = False

    def forward(self, x):
        if self.merged:
            return self.base(x)
        return self.base(x) + (x @ self.lora_A.t() @ self.lora_B.t()) * self.scale

    @torch.no_grad()
    def merge(self):
        if not self.merged:
            self.base.weight += self.scale * (self.lora_B @ self.lora_A)
            self.merged = True


def apply_lora(module: nn.Module, r: int = 8, alpha: float = 16.0, target_names=("q_proj", "v_proj")):
    """Freeze every parameter, then wrap nn.Linear children whose attribute name is in target_names."""
    for p in module.parameters():
        p.requires_grad_(False)
    for _, parent in list(module.named_modules()):
        for leaf, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and leaf in target_names:
                setattr(parent, leaf, LoRALinear(child, r, alpha))
    return module


def merge_lora(module: nn.Module) -> nn.Module:
    for m in module.modules():
        if isinstance(m, LoRALinear):
            m.merge()
    return module


def n_trainable(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
