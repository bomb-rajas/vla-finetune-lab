"""Backbones with the shared interface forward(image[B,3,H,W], tokens[B,L] long) -> feat[B,F]."""
import torch
from torch import nn

HF_DEFAULT_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"  # Apache-2.0, not gated, 256.48M params (verified via hf models info)


class TinyVLM(nn.Module):
    """Offline stand-in: small conv image encoder plus mean-pooled token embedding. Used by tests."""

    def __init__(self, feat_dim: int = 64, vocab_size: int = 256, text_dim: int = 32):
        super().__init__()
        self.feat_dim = feat_dim
        self.vision = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.text = nn.Embedding(vocab_size, text_dim)
        self.proj = nn.Linear(32 + text_dim, feat_dim)

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, image: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.proj(torch.cat([self.vision(image), self.text(tokens).mean(1)], -1)))


class HFBackbone(nn.Module):
    """Optional wrapper around a small HF image-text model (needs the `hf` extra: transformers).

    transformers is imported and weights are downloaded only when this class is constructed.
    Unverified: not run here. Idefics3 expects `<image>` placeholder tokens in `tokens` (from its
    own processor) and images at its own resolution; feature = mean over the last hidden state.
    """

    def __init__(self, model_id: str = HF_DEFAULT_ID, revision: str | None = None):
        super().__init__()
        try:
            from transformers import AutoModelForImageTextToText
        except ImportError as e:  # pragma: no cover - depends on optional extra
            raise ImportError("HFBackbone needs the optional extra: pip install transformers") from e
        self.hf = AutoModelForImageTextToText.from_pretrained(model_id, revision=revision)
        self.feat_dim = self.hf.config.text_config.hidden_size

    def forward(self, image: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        out = self.hf(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                      pixel_values=image[:, None], output_hidden_states=True)
        return out.hidden_states[-1].mean(1)
