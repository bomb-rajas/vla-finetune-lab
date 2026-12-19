"""Per-dataset normalisation statistics (fit on train episodes only, see lerobot.fit_stats)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


def safe_std(std: np.ndarray) -> np.ndarray:
    # zero-variance dims would divide by zero; map them to identity scaling
    return np.where(std < 1e-6, 1.0, std)


@dataclass
class NormStats:
    action_mean: list[float]
    action_std: list[float]
    state_mean: list[float]
    state_std: list[float]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "NormStats":
        return cls(**d)
