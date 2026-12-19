"""Backbones with the shared interface forward(image[B,3,H,W], tokens[B,L] long) -> feat[B,F]."""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HF_DEFAULT_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"  # Apache-2.0, not gated, 256.48M params (verified via the HF API)
HF_DEFAULT_REVISION = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"
IMAGE_TOKEN = "<image>"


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

    def forward(self, image: torch.Tensor, tokens: torch.Tensor, keys=None) -> torch.Tensor:  # keys: unused
        return torch.tanh(self.proj(torch.cat([self.vision(image), self.text(tokens).mean(1)], -1)))


class HFBackbone(nn.Module):
    """SmolVLM / Idefics3 inner model (`hf.model`, no lm_head). Needs the `vlm` extra (transformers).

    Feature = masked mean over `last_hidden_state`. Images are resized to `image_size` and normalised with the
    processor's mean/std. `tokenize(task)` returns processor-expanded ids (one `<image>` run of image_seq_len tokens),
    cached per task string, right-padded with the pad id to `max_len`. Weights load only when constructed.
    """

    def __init__(self, model_id: str = HF_DEFAULT_ID, revision: str | None = HF_DEFAULT_REVISION,
                 image_size: int = 512, max_len: int = 128, feature_cache: bool = False,
                 local_files_only: bool = False):
        super().__init__()
        try:
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as e:  # pragma: no cover - depends on optional extra
            raise ImportError("HFBackbone needs the optional extra: pip install transformers") from e
        kw = {"revision": revision, "local_files_only": local_files_only}
        full = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.float32, **kw)
        self.hf = full.model  # inner Idefics3Model: no lm_head, so its (tied) weights are not counted as trainable
        del full
        self.processor = AutoProcessor.from_pretrained(model_id, **kw)
        self.processor.image_processor.do_image_splitting = False
        vc, sf = self.hf.config.vision_config, self.hf.config.scale_factor
        n_img = (image_size // vc.patch_size // sf) ** 2  # pixel-shuffle output tokens per image
        if n_img != self.processor.image_seq_len:
            raise ValueError(f"image_size {image_size} gives {n_img} image tokens, processor expects "
                             f"{self.processor.image_seq_len}")
        self.image_size, self.max_len, self.n_img = image_size, max_len, n_img
        ip = self.processor.image_processor
        self.register_buffer("mean", torch.tensor(ip.image_mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(ip.image_std).view(1, 3, 1, 1), persistent=False)
        self.pad_id = self.processor.tokenizer.pad_token_id
        self.feat_dim = self.hf.config.text_config.hidden_size
        self._cache: dict[str, torch.Tensor] = {}
        # post-connector features per frame key; only valid while vision and connector are frozen (config enforces)
        self.feature_cache, self._feats = feature_cache, {}

    def tokenize(self, task: str) -> torch.Tensor:
        if task not in self._cache:
            # the image content is irrelevant: expansion depends only on image_seq_len (no splitting)
            ids = self.processor(text=f"{IMAGE_TOKEN}{task}", images=[np.zeros((8, 8, 3), np.uint8)],
                                 return_tensors="pt")["input_ids"][0]
            if int((ids == self.hf.config.image_token_id).sum()) != self.n_img:
                raise ValueError("processor did not expand <image> to image_seq_len tokens")
            if len(ids) > self.max_len:
                raise ValueError(f"task tokenises to {len(ids)} > max_len {self.max_len}: {task!r}")
            self._cache[task] = F.pad(ids, (0, self.max_len - len(ids)), value=self.pad_id)
        return self._cache[task]

    def forward(self, image: torch.Tensor, tokens: torch.Tensor, keys=None) -> torch.Tensor:
        x = (F.interpolate(image, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
             - self.mean) / self.std
        mask = (tokens != self.pad_id).long()
        if self.feature_cache and keys is not None:
            from transformers.modeling_outputs import BaseModelOutputWithPooling
            miss = [i for i, k in enumerate(keys) if k not in self._feats]
            if miss:
                with torch.no_grad():
                    out = self.hf.get_image_features(pixel_values=x[miss][:, None], return_dict=True)
                for j, i in enumerate(miss):
                    self._feats[keys[i]] = out.pooler_output[j]  # [n_img, text_hidden], post-connector
            mm = {"image": BaseModelOutputWithPooling(pooler_output=[self._feats[k] for k in keys])}
            h = self.hf(input_ids=tokens, attention_mask=mask, mm_encoder_outputs=mm, use_cache=False,
                        return_dict=True).last_hidden_state
        else:
            h = self.hf(input_ids=tokens, attention_mask=mask, pixel_values=x[:, None], use_cache=False,
                        return_dict=True).last_hidden_state
        m = mask[..., None].to(h.dtype)
        return (h * m).sum(1) / m.sum(1).clamp_min(1)
