import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vla_ft_lab.data import video  # noqa: E402
from vla_ft_lab.data.collate import collate  # noqa: E402
from vla_ft_lab.data.fixture import fixture_actions, fixture_rgb, fixture_states, make_fixture  # noqa: E402
from vla_ft_lab.data.lerobot import D_MAX, ChunkDataset, fit_stats, split_episodes  # noqa: E402
from vla_ft_lab.data.norm import NormStats  # noqa: E402

LENGTHS = (12, 10, 14)


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "CACHE_DIR", tmp_path / "cache")
    return make_fixture(tmp_path / "fx", lengths=LENGTHS)


def test_split_episodes_disjoint_deterministic_and_sized():
    s = split_episodes(50, 0.2, seed=3)
    assert len(s.val_eps) == 10 and len(s.train_eps) == 40
    assert sorted(s.train_eps + s.val_eps) == list(range(50))
    assert split_episodes(50, 0.2, seed=3) == s
    assert split_episodes(50, 0.2, seed=4) != s
    with pytest.raises(ValueError):
        split_episodes(10, 1.0, seed=0)


def test_item_contract(root):
    ds = ChunkDataset(str(root), "train", horizon=4, image_size=16, val_frac=0.34)
    item = ds[0]
    assert item["image"].shape == (3, 16, 16) and item["image"].dtype == torch.float32
    assert 0.0 <= item["image"].min() and item["image"].max() <= 1.0
    assert item["state"].shape == (D_MAX,) and item["state"].dtype == torch.float32
    assert item["action"].shape == (4, D_MAX) and item["action"].dtype == torch.float32
    assert item["action_mask"].dtype == torch.bool
    assert item["action_mask"].tolist() == [True] * 6 + [False] * 8
    assert item["action"][:, 6:].abs().sum() == 0  # padding is zero
    assert item["embodiment_id"].dtype == torch.int64 and item["embodiment_id"].item() == 0
    assert isinstance(item["task"], str) and item["task"].startswith("fixture task")


def test_windows_never_cross_episode_end_and_counts(root):
    ds = ChunkDataset(str(root), "train", horizon=4, image_size=16, val_frac=0.0)
    assert len(ds) == sum(L - 4 + 1 for L in LENGTHS)
    for ep, t in ds.windows:
        assert t + 4 <= LENGTHS[ep]


def test_values_are_normalised_with_train_stats(root):
    ds = ChunkDataset(str(root), "train", horizon=4, image_size=16, val_frac=0.34)
    ep, t = ds.windows[0]
    st = fit_stats(root, train_eps=[0, 1])  # seed 0, val_frac 0.34 -> train [0, 1], val [2]
    assert ds.stats == st
    raw = fixture_actions(ep, LENGTHS[ep], 6)[t:t + 4]
    expect = (raw - np.asarray(st.action_mean)) / np.asarray(st.action_std)
    np.testing.assert_allclose(ds[0]["action"][:, :6].numpy(), expect, rtol=1e-5, atol=1e-5)
    rs = fixture_states(ep, LENGTHS[ep], 6)[t]
    np.testing.assert_allclose(ds[0]["state"][:6].numpy(), (rs - np.asarray(st.state_mean)) / np.asarray(st.state_std), rtol=1e-5, atol=1e-5)


def test_val_split_shares_train_stats_and_image_matches_frame(root):
    tr = ChunkDataset(str(root), "train", horizon=4, image_size=16, val_frac=0.34)
    va = ChunkDataset(str(root), "val", horizon=4, image_size=16, val_frac=0.34, stats=tr.stats)
    assert {ep for ep, _ in va.windows} == {2}
    ep, t = va.windows[2]
    g = sum(LENGTHS[:ep]) + t
    item = va[2]
    assert abs(item["image"][0].mean().item() - fixture_rgb(g, 64, 80)[..., 0].mean() / 255) < 0.06


def test_max_episodes_and_unknown_dataset_name(root, tmp_path):
    ds = ChunkDataset(str(root), "train", horizon=2, image_size=16, val_frac=0.0, max_episodes=1)
    assert {ep for ep, _ in ds.windows} == {0}
    other = make_fixture(tmp_path / "other", name="not_a_known_dataset")
    with pytest.raises(ValueError):
        ChunkDataset(str(other), "train", horizon=2, image_size=16, val_frac=0.0)


def test_frames_cached_as_uint8_npy(root, tmp_path):
    ChunkDataset(str(root), "train", horizon=2, image_size=16, val_frac=0.0)
    files = list((tmp_path / "cache").rglob("*.npy"))
    assert len(files) == 3 and all(np.load(f, mmap_mode="r").dtype == np.uint8 for f in files)


def test_collate_stacks_and_keeps_tasks(root):
    ds = ChunkDataset(str(root), "train", horizon=4, image_size=16, val_frac=0.0)
    b = collate([ds[0], ds[1], ds[2]])
    assert b["action"].shape == (3, 4, D_MAX) and b["image"].shape == (3, 3, 16, 16)
    assert len(b["task"]) == 3 and all(isinstance(x, str) for x in b["task"])
