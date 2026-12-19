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
        return self.act_k(batch, 1, steps)[0]

    def act_k(self, batch, k, steps=None):  # one backbone pass, k sequential draws
        pred = self._predict(batch)
        return torch.stack([pred + 0.01 * torch.randn(len(batch["state"]), self.h, 14) for _ in range(k)])




def make_tiny_idefics3_dir(path) -> str:
    """Random-weight Idefics3 (SmolVLM architecture) plus a word-level tokenizer and processor, saved offline to `path`.
    Image size 64 with patch 16 and scale 2 gives 4 image tokens. Needs transformers; no download."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (Idefics3Config, Idefics3ForConditionalGeneration, Idefics3ImageProcessor,
                              Idefics3Processor, Idefics3VisionConfig, LlamaConfig, PreTrainedTokenizerFast)
    words = ["<unk>", "<pad>", "<image>", "<fake_token_around_image>", "<global-img>", "<end_of_utterance>",
             "pick", "the", "cube", "place", "bin", "red", "blue", "arm"]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", pad_token="<pad>")
    ip = Idefics3ImageProcessor(do_image_splitting=False, size={"longest_edge": 64}, max_image_size={"longest_edge": 64})
    Idefics3Processor(image_processor=ip, tokenizer=tokenizer, image_seq_len=4).save_pretrained(path)
    vision = Idefics3VisionConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
                                  image_size=64, patch_size=16)
    text = LlamaConfig(vocab_size=len(words), hidden_size=24, intermediate_size=48, num_hidden_layers=2,
                       num_attention_heads=2, num_key_value_heads=2, pad_token_id=1)
    cfg = Idefics3Config(vision_config=vision, text_config=text, scale_factor=2, image_token_id=2)
    Idefics3ForConditionalGeneration(cfg).save_pretrained(path)
    return str(path)
