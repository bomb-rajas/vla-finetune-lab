import json

import pytest
import torch

from vla_ft_lab.runs.config import RunConfig
from vla_ft_lab.runs.trainer import amp_enabled, evaluate, mean_action_table, resolve_device, run_experiment, train
from stubs import StubDataset, StubPolicy


def cfg(**kw):
    base = {"datasets": ["stub"], "horizon": 16, "steps": 6, "batch_size": 8, "checkpoint_every": 2, "lr": 1e-2, "seed": 0}
    return RunConfig.model_validate({**base, **kw})


def make_policy():
    torch.manual_seed(0)  # same init for every run, as run_experiment does via the seed
    return StubPolicy(16)


def params(p):
    return {k: v.detach().clone() for k, v in p.state_dict().items()}


def test_loss_decreases_on_stub(tmp_path):
    torch.manual_seed(0)
    c = cfg(steps=60)
    out = train(StubPolicy(16), StubDataset(64), c, tmp_path, torch.device("cpu"))
    losses = out["losses"]
    k = 10
    assert sum(losses[-k:]) / k < sum(losses[:k]) / k


def test_resume_matches_straight_run(tmp_path):
    straight = make_policy()
    train(straight, StubDataset(64), cfg(steps=4), tmp_path / "a", torch.device("cpu"))
    half = make_policy()
    train(half, StubDataset(64), cfg(steps=2), tmp_path / "b", torch.device("cpu"))
    resumed = make_policy()  # state must come from the checkpoint, not from construction
    train(resumed, StubDataset(64), cfg(steps=4), tmp_path / "b", torch.device("cpu"), resume=True)
    a, b = params(straight), params(resumed)
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_checkpoint_written(tmp_path):
    train(StubPolicy(16), StubDataset(64), cfg(steps=4), tmp_path, torch.device("cpu"))
    ck = torch.load(tmp_path / "checkpoint.pt")
    assert ck["step"] == 4 and len(ck["losses"]) == 4


def test_amp_off_on_cpu():
    assert amp_enabled(cfg(amp=True), torch.device("cpu")) is False
    assert amp_enabled(cfg(amp=True), torch.device("cuda")) is True
    assert amp_enabled(cfg(amp=False), torch.device("cuda")) is False


def test_resolve_device_explicit_cpu():
    assert resolve_device("cpu") == torch.device("cpu")


def test_mean_table_is_masked_per_embodiment():
    ds = StubDataset(64, horizon=16)
    table = mean_action_table(ds)
    assert set(table) == {0, 1} and table[0].shape == (16, 14)
    assert torch.all(table[0][:, 6:] == 0)  # padded dims of the 6-D embodiment stay zero


def test_evaluate_reports_metrics_and_baseline():
    c = cfg(head="flow", flow_samples=3)
    torch.manual_seed(0)
    m = evaluate(StubPolicy(16), StubDataset(16), c, torch.device("cpu"), mean_action_table(StubDataset(64)))
    assert set(m) == {"val_rmse", "val_rmse_best_of_k", "val_rmse_by_embodiment", "baseline_rmse", "baseline_rmse_by_embodiment"}
    assert set(m["val_rmse_by_embodiment"]) == {"0", "1"}


def test_best_of_one_equals_mean_of_one():
    c = cfg(head="flow", flow_samples=1)
    torch.manual_seed(0)
    m = evaluate(StubPolicy(16), StubDataset(16), c, torch.device("cpu"), mean_action_table(StubDataset(64)))
    assert m["val_rmse_best_of_k"] == pytest.approx(m["val_rmse"])


def test_run_experiment_writes_manifest(tmp_path, stub_builder, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "stub" / "meta").mkdir(parents=True)
    (tmp_path / "data" / "stub" / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v3.0"}))
    man = run_experiment(cfg(), tmp_path / "out", builder=stub_builder)
    on_disk = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert on_disk == json.loads(json.dumps(man))
    assert man["config_hash"] == cfg().config_hash() and man["seed"] == 0
    assert man["datasets"][0]["codebase_version"] == "v3.0"
    assert "torch" in man["packages"] and man["replay_tolerance"] > 0
    assert "train_loss_last_k" in man["final_metrics"]
