"""LeRobot v3.0 chunk dataset: episode-level split, padded/normalised actions, decoded video frames."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from vla_ft_lab.data.norm import NormStats, safe_std
from vla_ft_lab.data.video import cached_episode_frames, resolve_camera

D_MAX = 14
# Embodiment ids are per dataset (not per action dim): Koch and SO101 are both 6-D but different robots.
EMBODIMENT_IDS = {
    "svla_so101_pickplace": 0,
    "aloha_sim_insertion_human": 1,
    "xarm_lift_medium": 2,
    "pusht": 3,
    "koch_pick_place_1_lego": 4,
}


@dataclass
class EpisodeSplit:
    train_eps: list[int]
    val_eps: list[int]


def split_episodes(n_episodes: int, val_frac: float, seed: int) -> EpisodeSplit:
    if not 0.0 <= val_frac < 1.0:
        raise ValueError("val_frac must be in [0, 1)")
    perm = np.random.default_rng(seed).permutation(n_episodes)
    n_val = int(round(n_episodes * val_frac))
    return EpisodeSplit(sorted(perm[n_val:].tolist()), sorted(perm[:n_val].tolist()))


def _load_info(root) -> dict:
    return json.loads((Path(root) / "meta/info.json").read_text())


def _episode_rows(root) -> list[dict]:
    rows = []
    for f in sorted(Path(root).glob("meta/episodes/**/*.parquet")):
        rows += pq.read_table(f).to_pylist()
    return sorted(rows, key=lambda r: r["episode_index"])


def _load_data(root, info: dict, rows: list[dict]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """episode -> (actions [T,D], states [T,D]) float32, ordered by frame_index."""
    out = {}
    for c, f in sorted({(r["data/chunk_index"], r["data/file_index"]) for r in rows}):
        t = pq.read_table(Path(root) / info["data_path"].format(chunk_index=c, file_index=f))
        ep = np.asarray(t.column("episode_index"))
        fi = np.asarray(t.column("frame_index"))
        act = np.asarray(t.column("action").to_pylist(), np.float32)
        st = np.asarray(t.column("observation.state").to_pylist(), np.float32)
        for e in np.unique(ep):
            m = np.where(ep == e)[0]
            m = m[np.argsort(fi[m])]
            out[int(e)] = (act[m], st[m])
    return out


def fit_stats(root, train_eps: list[int]) -> NormStats:
    info, rows = _load_info(root), _episode_rows(root)
    data = _load_data(root, info, rows)
    a = np.concatenate([data[e][0] for e in train_eps])
    s = np.concatenate([data[e][1] for e in train_eps])
    return NormStats(a.mean(0).tolist(), safe_std(a.std(0)).tolist(),
                     s.mean(0).tolist(), safe_std(s.std(0)).tolist())


class ChunkDataset(Dataset):
    def __init__(self, root: str, split: str, horizon: int, image_size: int = 64, camera: str | None = None,
                 seed: int = 0, val_frac: float = 0.2, stats: NormStats | None = None,
                 max_episodes: int | None = None):
        if split not in ("train", "val"):
            raise ValueError("split must be 'train' or 'val'")
        name = Path(root).name
        if name not in EMBODIMENT_IDS:
            raise ValueError(f"unknown dataset {name!r}; add it to EMBODIMENT_IDS")
        self.embodiment_id = EMBODIMENT_IDS[name]
        self.horizon = horizon

        info, rows = _load_info(root), _episode_rows(root)
        ids = [r["episode_index"] for r in rows]
        sp = split_episodes(len(rows), val_frac, seed)
        train_ids = [ids[i] for i in sp.train_eps]
        eps = train_ids if split == "train" else [ids[i] for i in sp.val_eps]
        if max_episodes is not None:
            eps = eps[:max_episodes]
        self.stats = stats if stats is not None else fit_stats(root, train_ids)

        data = _load_data(root, info, rows)
        st = self.stats
        a_mu, a_sd = np.asarray(st.action_mean, np.float32), np.asarray(st.action_std, np.float32)
        s_mu, s_sd = np.asarray(st.state_mean, np.float32), np.asarray(st.state_std, np.float32)
        camera_key = resolve_camera(info, camera)
        by_ep = {r["episode_index"]: r for r in rows}
        self._frames, self._act, self._state, self._mask, self._task = {}, {}, {}, {}, {}
        self.windows = []
        self._prefix = str(root)  # frame_key must be unique across datasets in one run (episode ids repeat)
        for ep in eps:
            row = by_ep[ep]
            a, s = data[ep]
            dim = a.shape[1]
            if dim > D_MAX or s.shape[1] > D_MAX:
                raise ValueError(f"dataset dims exceed D_MAX={D_MAX}")
            pad_a = np.zeros((len(a), D_MAX), np.float32)
            pad_a[:, :dim] = (a - a_mu[:dim]) / a_sd[:dim]
            pad_s = np.zeros((len(s), D_MAX), np.float32)
            pad_s[:, : s.shape[1]] = (s - s_mu[: s.shape[1]]) / s_sd[: s.shape[1]]
            self._act[ep], self._state[ep] = pad_a, pad_s
            self._mask[ep] = np.arange(D_MAX) < dim
            self._task[ep] = row["tasks"][0]
            self._frames[ep] = cached_episode_frames(root, info, camera_key, row, image_size)
            self.windows += [(ep, t) for t in range(row["length"] - horizon + 1)]

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, i: int) -> dict:
        ep, t = self.windows[i]
        img = torch.from_numpy(np.array(self._frames[ep][t])).permute(2, 0, 1).float() / 255.0
        return {
            "image": img,
            "state": torch.from_numpy(self._state[ep][t].copy()),
            "action": torch.from_numpy(self._act[ep][t: t + self.horizon].copy()),
            "action_mask": torch.from_numpy(self._mask[ep].copy()),
            "embodiment_id": torch.tensor(self.embodiment_id, dtype=torch.int64),
            "task": self._task[ep],
            "frame_key": f"{self._prefix}|{ep}|{t}",
        }
