"""Typed run config, loaded from YAML. Hashed into manifests."""
import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "run"
    seed: int = 0
    datasets: list[str] = Field(min_length=1)
    data_root: str = "data"  # location only; excluded from config_hash, dataset identity is pinned by info.json hash
    horizon: int = Field(16, gt=0)
    head: Literal["flow", "l2"] = "flow"
    flow_samples: int = Field(4, gt=0)  # K draws averaged / best-of at eval for the flow head
    backbone: Literal["tiny", "hf"] = "tiny"
    lora: bool = False
    vision_frozen: bool = True
    embodiment_conditioning: bool = True
    lr: float = Field(1e-3, gt=0)
    lr_vision: float = Field(1e-4, gt=0)
    steps: int = Field(100, gt=0)
    batch_size: int = Field(8, gt=0)
    checkpoint_every: int = Field(50, gt=0)
    device: Literal["auto", "cpu", "cuda", "mps"] = "cpu"
    amp: bool = False  # honoured only on cuda

    def config_hash(self) -> str:
        payload = self.model_dump(exclude={"data_root"})
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def load_config(path: str | Path) -> RunConfig:
    return RunConfig.model_validate(yaml.safe_load(Path(path).read_text()))
