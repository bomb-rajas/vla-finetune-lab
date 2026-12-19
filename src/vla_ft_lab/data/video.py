"""Decode LeRobot v3 episode frames from concatenated mp4 files and cache them as uint8 npy."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import av
import numpy as np

CACHE_DIR = Path(__file__).resolve().parents[3] / "data" / "cache"


def resolve_camera(info: dict, camera: str | None) -> str:
    keys = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    if not keys:
        raise ValueError("dataset has no video features")
    if camera is None:
        return keys[0]
    for k in keys:
        if k == camera or k.endswith("." + camera):
            return k
    raise ValueError(f"camera {camera!r} not in {keys}")


def decode_span(path, t0: float, t1: float, fps: int, size: int) -> np.ndarray:
    """Frames with timestamps in [t0, t1), resized to size x size, as uint8 [N,size,size,3]."""
    tol = 0.5 / fps  # half a frame: timestamps are float, frame k sits at t0 + k/fps
    out = []
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        c.seek(int(max(t0, 0.0) * 1e6))  # no stream given: offset is in microseconds; seeks to a keyframe before t0
        for f in c.decode(s):
            t = float(f.time)
            if t >= t1 - tol:
                break
            if t >= t0 - tol:
                out.append(f.to_ndarray(width=size, height=size, format="rgb24"))
    return np.stack(out)


def episode_frames(root, info: dict, camera_key: str, row: dict, size: int) -> np.ndarray:
    key = camera_key
    path = Path(root) / info["video_path"].format(
        video_key=key, chunk_index=row[f"videos/{key}/chunk_index"], file_index=row[f"videos/{key}/file_index"])
    frames = decode_span(path, row[f"videos/{key}/from_timestamp"], row[f"videos/{key}/to_timestamp"],
                         info["fps"], size)
    if len(frames) < row["length"]:
        raise ValueError(f"episode {row['episode_index']}: decoded {len(frames)} frames, expected {row['length']}")
    return frames[: row["length"]]


def cached_episode_frames(root, info: dict, camera_key: str, row: dict, size: int) -> np.ndarray:
    """Decode once per (dataset path, camera, size, episode); later calls memory-map the npy file."""
    h = hashlib.sha1(str(Path(root).resolve()).encode()).hexdigest()[:10]
    p = CACHE_DIR / f"{Path(root).name}-{h}" / f"{camera_key}_s{size}_ep{row['episode_index']:05d}.npy"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.stem + ".tmp.npy")
        np.save(tmp, episode_frames(root, info, camera_key, row, size))
        os.replace(tmp, p)
    return np.load(p, mmap_mode="r")
