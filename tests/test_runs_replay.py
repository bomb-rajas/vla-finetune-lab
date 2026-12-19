import json

import pytest

from vla_ft_lab.runs.config import RunConfig
from vla_ft_lab.runs.manifest import read_manifest, write_manifest
from vla_ft_lab.runs.replay import compare_metrics, replay
from vla_ft_lab.runs.trainer import run_experiment


@pytest.fixture
def run_dir(tmp_path, monkeypatch, stub_builder):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "stub" / "meta").mkdir(parents=True)
    (tmp_path / "data" / "stub" / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v3.0"}))
    (tmp_path / "data" / "stub" / "data" / "chunk-000").mkdir(parents=True)
    (tmp_path / "data" / "stub" / "data" / "chunk-000" / "file-000.parquet").write_bytes(b"frames-v1")
    cfg = RunConfig.model_validate({"datasets": ["stub"], "steps": 4, "batch_size": 8, "checkpoint_every": 2, "lr": 1e-2, "head": "l2"})
    run_experiment(cfg, tmp_path / "out", builder=stub_builder)
    return tmp_path / "out" / "manifest.json"


def test_replay_reproduces_within_tolerance(run_dir, stub_builder):
    report = replay(run_dir, builder=stub_builder)
    assert report.ok, report.issues


def test_replay_detects_tampered_metric(run_dir, stub_builder):
    m = read_manifest(run_dir)
    m["final_metrics"]["val_rmse"] += 0.01
    write_manifest(run_dir, m)
    report = replay(run_dir, builder=stub_builder)
    assert not report.ok and any("val_rmse" in i for i in report.issues)


def test_replay_detects_config_edit(run_dir, stub_builder):
    m = read_manifest(run_dir)
    m["config"]["seed"] = 5
    write_manifest(run_dir, m)
    report = replay(run_dir, builder=stub_builder)
    assert not report.ok and any("config hash" in i for i in report.issues)


def test_replay_detects_dataset_change(run_dir, stub_builder, tmp_path):
    (tmp_path / "data" / "stub" / "meta" / "info.json").write_text('{"codebase_version": "v3.1"}')
    report = replay(run_dir, builder=stub_builder)
    assert not report.ok and any("dataset" in i for i in report.issues)


def test_replay_detects_parquet_change(run_dir, stub_builder, tmp_path):
    (tmp_path / "data" / "stub" / "data" / "chunk-000" / "file-000.parquet").write_bytes(b"frames-v2")
    report = replay(run_dir, builder=stub_builder)
    assert not report.ok and any("files changed" in i for i in report.issues)


def test_compare_metrics_tolerance():
    assert compare_metrics({"a": {"b": 1.0}}, {"a": {"b": 1.0 + 1e-7}}, 1e-5) == []
    assert compare_metrics({"a": 1.0}, {"a": 1.1}, 1e-5) != []
    assert compare_metrics({"a": 1.0}, {"a": 1.0, "c": 2.0}, 1e-5) != []
