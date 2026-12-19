"""Tiny synthetic LeRobot-v3-style dataset (parquet + one mp4 holding all episodes) for offline tests."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

CAMERA = "observation.images.up"


def fixture_actions(ep: int, length: int, dim: int) -> np.ndarray:
    t = np.arange(length)[:, None]
    d = np.arange(dim)[None, :]
    return (ep + 0.1 * t + 0.01 * d).astype(np.float32)


def fixture_states(ep: int, length: int, dim: int) -> np.ndarray:
    return (0.5 * fixture_actions(ep, length, dim) + 1.0).astype(np.float32)


def fixture_rgb(g: int, h: int, w: int) -> np.ndarray:
    """Solid frame for global frame index g; red channel encodes g."""
    frame = np.empty((h, w, 3), np.uint8)
    frame[..., 0] = 16 * (g % 16) + 8
    frame[..., 1] = 128
    frame[..., 2] = 64
    return frame


def make_fixture(tmp_path, name: str = "svla_so101_pickplace", dim: int = 6,
                 lengths=(12, 10, 14), fps: int = 10, hw=(64, 80)) -> Path:
    root = Path(tmp_path) / name
    h, w = hw
    for sub in ("meta/episodes/chunk-000", "data/chunk-000", f"videos/{CAMERA}/chunk-000"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    offsets = np.cumsum([0, *lengths])[:-1]
    cols = {k: [] for k in ("episode_index", "frame_index", "index", "action", "observation.state")}
    for e, (L, off) in enumerate(zip(lengths, offsets)):
        cols["episode_index"] += [e] * L
        cols["frame_index"] += list(range(L))
        cols["index"] += list(range(off, off + L))
        cols["action"] += fixture_actions(e, L, dim).tolist()
        cols["observation.state"] += fixture_states(e, L, dim).tolist()
    n = sum(lengths)
    data = pa.table({
        "action": pa.array(cols["action"], pa.list_(pa.float32())),
        "observation.state": pa.array(cols["observation.state"], pa.list_(pa.float32())),
        "timestamp": pa.array(np.asarray(cols["frame_index"], np.float32) / fps),
        "frame_index": pa.array(cols["frame_index"], pa.int64()),
        "episode_index": pa.array(cols["episode_index"], pa.int64()),
        "index": pa.array(cols["index"], pa.int64()),
        "task_index": pa.array([0] * n, pa.int64()),
    })
    pq.write_table(data, root / "data/chunk-000/file-000.parquet")

    ep_rows = {
        "episode_index": list(range(len(lengths))),
        "data/chunk_index": [0] * len(lengths),
        "data/file_index": [0] * len(lengths),
        "dataset_from_index": [int(o) for o in offsets],
        "dataset_to_index": [int(o + L) for o, L in zip(offsets, lengths)],
        f"videos/{CAMERA}/chunk_index": [0] * len(lengths),
        f"videos/{CAMERA}/file_index": [0] * len(lengths),
        f"videos/{CAMERA}/from_timestamp": [float(o) / fps for o in offsets],
        f"videos/{CAMERA}/to_timestamp": [float(o + L) / fps for o, L in zip(offsets, lengths)],
        "tasks": [[f"fixture task {e}"] for e in range(len(lengths))],
        "length": list(lengths),
    }
    pq.write_table(pa.table({k: v for k, v in ep_rows.items()}), root / "meta/episodes/chunk-000/file-000.parquet")

    c = av.open(str(root / f"videos/{CAMERA}/chunk-000/file-000.mp4"), "w")
    s = c.add_stream("mpeg4", rate=fps)
    cc = s.codec_context
    cc.width, cc.height, cc.pix_fmt = w, h, "yuv420p"
    for g in range(n):
        f = av.VideoFrame.from_ndarray(fixture_rgb(g, h, w), format="rgb24")
        f.pts, f.time_base = g, Fraction(1, fps)
        for p in s.encode(f):
            c.mux(p)
    for p in s.encode():
        c.mux(p)
    c.close()

    info = {
        "codebase_version": "v3.0", "robot_type": "fixture", "total_episodes": len(lengths),
        "total_frames": n, "total_tasks": len(lengths), "fps": fps,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            "action": {"dtype": "float32", "shape": [dim]},
            "observation.state": {"dtype": "float32", "shape": [dim]},
            CAMERA: {"dtype": "video", "shape": [h, w, 3],
                     "info": {"video.height": h, "video.width": w, "video.fps": fps}},
        },
    }
    (root / "meta/info.json").write_text(json.dumps(info, indent=2))
    return root
