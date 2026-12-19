import json

from vla_ft_lab.runs.config import RunConfig
from vla_ft_lab.runs.manifest import dataset_info, git_info, package_versions, replay_tolerance, sha256_file


def test_git_info_without_repo_does_not_crash(tmp_path):
    assert git_info(tmp_path) == {"commit": None, "dirty": None}


def test_git_info_repo_without_commits(tmp_path):
    import subprocess
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    assert git_info(tmp_path) == {"commit": None, "dirty": False}
    (tmp_path / "x").write_text("1")
    assert git_info(tmp_path)["dirty"] is True


def test_dataset_info_hashes_info_json(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "ds" / "meta").mkdir(parents=True)
    info = tmp_path / "data" / "ds" / "meta" / "info.json"
    info.write_text(json.dumps({"codebase_version": "v3.0"}))
    cfg = RunConfig.model_validate({"datasets": ["ds"]})
    (d,) = dataset_info(cfg)
    assert d["info_sha256"] == sha256_file(info) and d["codebase_version"] == "v3.0"


def test_dataset_info_missing_is_error(tmp_path, monkeypatch):
    import pytest
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        dataset_info(RunConfig.model_validate({"datasets": ["nope"]}))


def test_package_versions_has_core_packages():
    v = package_versions()
    assert v["torch"] and v["pyyaml"] and v["numpy"]


def test_tolerance_tighter_on_cpu():
    assert replay_tolerance("cpu") < replay_tolerance("mps")
