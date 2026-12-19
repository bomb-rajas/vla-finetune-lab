import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vla_ft_lab.data import video  # noqa: E402
from vla_ft_lab.data.lerobot import ChunkDataset  # noqa: E402

DATASETS = Path(os.environ.get("VLA_DATASETS", str(Path(__file__).resolve().parents[2] / "datasets")))
pytestmark = pytest.mark.skipif(not DATASETS.exists(), reason=f"no datasets at {DATASETS}")


@pytest.mark.parametrize("name,dim", [
    ("svla_so101_pickplace", 6),
    ("aloha_sim_insertion_human", 14),
    ("xarm_lift_medium", 4),
    ("pusht", 2),
])
def test_real_dataset_items(name, dim, tmp_path, monkeypatch):
    monkeypatch.setattr(video, "CACHE_DIR", tmp_path / "cache")
    ds = ChunkDataset(str(DATASETS / name), "train", horizon=8, image_size=64, max_episodes=2)
    assert len(ds) > 0
    item = ds[0]
    assert item["image"].shape == (3, 64, 64)
    assert item["action"].shape == (8, 14)
    assert item["action_mask"].sum().item() == dim
    assert item["action"][:, dim:].abs().sum().item() == 0
