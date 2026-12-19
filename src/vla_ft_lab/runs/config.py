"""Typed run config, loaded from YAML. Hashed into manifests."""
import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "run"
    seed: int = 0
    datasets: list[str] = Field(min_length=1)
    data_root: str = "data"  # relative paths resolve against the cwd; excluded from config_hash (dataset files are hashed in the manifest)
    split_seed: int = 0  # episode split and normalisation stats; separate from `seed` so the val set is fixed across train seeds
    horizon: int = Field(16, gt=0)
    head: Literal["flow", "l2"] = "flow"
    flow_samples: int = Field(4, gt=0)  # K draws averaged / oracle best-of at eval for the flow head
    flow_steps: int = Field(16, gt=0)  # Euler steps per flow sample
    backbone: Literal["tiny", "hf"] = "tiny"
    hf_model_id: str = "HuggingFaceTB/SmolVLM-256M-Instruct"  # used when backbone: hf
    hf_revision: str = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"  # pinned commit; recorded in the manifest
    image_size: int = Field(512, gt=0)  # hf: frames are resized to this; must give the processor's image_seq_len tokens
    lora: bool = False
    lora_r: int = Field(8, gt=0)
    lora_alpha: float = Field(16.0, gt=0)
    lora_targets: Literal["text_qv", "proj"] | None = None  # None: text_qv for hf (q_proj/v_proj of text_model), proj for tiny
    text_frozen: bool = False  # hf cells: freeze the text decoder (head-only, vision-only); LoRA already freezes it
    feature_cache: bool = False  # hf only: cache post-connector features per frame; needs vision_frozen
    vision_frozen: bool = True
    embodiment_conditioning: bool = True
    lr: float = Field(1e-3, gt=0)
    lr_vision: float = Field(1e-4, gt=0)
    steps: int = Field(100, gt=0)
    batch_size: int = Field(8, gt=0)  # samples per micro-batch
    val_max_windows: int | None = Field(None, gt=0)  # None: evaluate all val windows; else an even stride of this many
    grad_accum: int = Field(1, gt=0)  # micro-batches per optimizer step
    sampling_alpha: float = Field(1.0, ge=0)  # dataset i gets mass ∝ N_i^alpha * w_i; N_i counts windows
    dataset_weights: list[float] | None = None  # w_i, one per entry of `datasets`; None means all 1
    blind_ablation: bool = False  # needs embodiment_conditioning=false: shared task text, zeroed state
    checkpoint_every: int = Field(50, gt=0)
    device: Literal["auto", "cpu", "cuda", "mps"] = "cpu"
    amp: bool = False  # honoured only on cuda

    @model_validator(mode="after")
    def _check_cross_fields(self):
        if self.dataset_weights is not None:
            if len(self.dataset_weights) != len(self.datasets):
                raise ValueError("dataset_weights needs one entry per dataset")
            if min(self.dataset_weights) <= 0:
                raise ValueError("dataset_weights must be positive")
        if (self.backbone, self.lora_targets) in {("hf", "proj"), ("tiny", "text_qv")}:
            raise ValueError("lora_targets does not exist for this backbone")
        if self.feature_cache and (self.backbone != "hf" or not self.vision_frozen):
            raise ValueError("feature_cache needs backbone: hf and vision_frozen: true")
        if self.blind_ablation and self.embodiment_conditioning:
            raise ValueError("blind_ablation needs embodiment_conditioning: false")
        return self

    def config_hash(self) -> str:
        # fields added later are left out while at default, so older run hashes still replay
        new = {f for f in (*HF_FIELDS, "val_max_windows") if getattr(self, f) == type(self).model_fields[f].default}
        payload = self.model_dump(exclude={"data_root"} | new)
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


HF_FIELDS = ("hf_model_id", "hf_revision", "image_size", "lora_r", "lora_alpha", "lora_targets", "text_frozen",
             "feature_cache")


def load_config(path: str | Path) -> RunConfig:
    return RunConfig.model_validate(yaml.safe_load(Path(path).read_text()))
