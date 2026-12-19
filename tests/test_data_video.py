import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vla_ft_lab.data import video  # noqa: E402
from vla_ft_lab.data.fixture import CAMERA, fixture_rgb, make_fixture  # noqa: E402


def test_resolve_camera_default_short_and_unknown(tmp_path):
    info = {"features": {"action": {"dtype": "float32"}, CAMERA: {"dtype": "video"},
                         "observation.images.side": {"dtype": "video"}}}
    assert video.resolve_camera(info, None) == CAMERA
    assert video.resolve_camera(info, "side") == "observation.images.side"
    with pytest.raises(ValueError):
        video.resolve_camera(info, "wrist")


def test_decode_span_returns_resized_frames_of_window(tmp_path):
    root = make_fixture(tmp_path)  # fps 10, episode 1 = global frames 12..21
    path = root / f"videos/{CAMERA}/chunk-000/file-000.mp4"
    frames = video.decode_span(path, t0=1.2, t1=2.2, fps=10, size=16)
    assert frames.shape == (10, 16, 16, 3) and frames.dtype == np.uint8
    for k in range(10):
        expect = fixture_rgb(12 + k, 64, 80)[..., 0].mean()
        assert abs(frames[k, ..., 0].mean() - expect) < 12  # lossy mpeg4 tolerance


def test_cached_episode_frames_written_once(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "CACHE_DIR", tmp_path / "cache")
    root = make_fixture(tmp_path / "fx")
    info = {"fps": 10, "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"}
    row = {"episode_index": 2, "length": 14, f"videos/{CAMERA}/chunk_index": 0,
           f"videos/{CAMERA}/file_index": 0, f"videos/{CAMERA}/from_timestamp": 2.2,
           f"videos/{CAMERA}/to_timestamp": 3.6}
    a = video.cached_episode_frames(root, info, CAMERA, row, size=16)
    assert a.shape == (14, 16, 16, 3)
    files = list((tmp_path / "cache").rglob("*.npy"))
    assert len(files) == 1
    b = video.cached_episode_frames(root, info, CAMERA, row, size=16)
    assert list((tmp_path / "cache").rglob("*.npy")) == files and np.array_equal(a, b)
