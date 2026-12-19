import json

import pytest
import torch

from vla_ft_lab.runs.config import RunConfig
from vla_ft_lab.runs.trainer import (amp_enabled, evaluate, mean_action_table, param_stats, peak_rss_mb,
                                     resolve_device, run_experiment, train, window_probs)
from stubs import StubDataset, StubPolicy


def cfg(**kw):
    base = {"datasets": ["stub"], "horizon": 16, "steps": 6, "batch_size": 8, "checkpoint_every": 2, "lr": 1e-2, "seed": 0}
    return RunConfig.model_validate({**base, **kw})


def make_policy():
    torch.manual_seed(0)  # same init for every run, as run_experiment does via the seed
    return StubPolicy(16)


def params(p):
    return {k: v.detach().clone() for k, v in p.state_dict().items()}


def read_log(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class CountingPolicy(StubPolicy):
    def __init__(self, horizon=16):
        super().__init__(horizon)
        self.calls = 0

    def loss(self, batch):
        self.calls += 1
        return super().loss(batch)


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
    assert [r["step"] for r in read_log(tmp_path / "b" / "metrics.jsonl")] == [1, 2, 3, 4]


def test_jsonl_log_has_one_line_per_step(tmp_path):
    out = train(StubPolicy(16), StubDataset(64), cfg(steps=3), tmp_path, torch.device("cpu"))
    rows = read_log(tmp_path / "metrics.jsonl")
    assert [r["step"] for r in rows] == [1, 2, 3]
    assert [r["loss"] for r in rows] == pytest.approx(out["losses"])


def test_grad_accum_draws_micro_batches_per_step(tmp_path):
    p = CountingPolicy(16)
    out = train(p, StubDataset(64), cfg(steps=3, grad_accum=2), tmp_path, torch.device("cpu"))
    assert p.calls == 6 and len(out["losses"]) == 3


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
    assert set(m) == {"val_rmse", "val_rmse_oracle_best_of_k", "val_rmse_single_draw", "val_rmse_by_embodiment",
                      "baseline_rmse", "baseline_rmse_by_embodiment"}
    assert set(m["val_rmse_by_embodiment"]) == {"0", "1"}


def test_oracle_best_of_k_not_above_mean_single_draw():
    c = cfg(head="flow", flow_samples=4)
    torch.manual_seed(0)
    m = evaluate(StubPolicy(16), StubDataset(16), c, torch.device("cpu"), mean_action_table(StubDataset(64)))
    assert m["val_rmse_oracle_best_of_k"] <= m["val_rmse_single_draw"] + 1e-12
    assert m["val_rmse_single_draw"] > 0


def test_oracle_equals_single_draw_when_k_is_one():
    c = cfg(head="flow", flow_samples=1)
    torch.manual_seed(0)
    m = evaluate(StubPolicy(16), StubDataset(16), c, torch.device("cpu"), mean_action_table(StubDataset(64)))
    assert m["val_rmse_oracle_best_of_k"] == pytest.approx(m["val_rmse_single_draw"])
    assert m["val_rmse_single_draw"] == pytest.approx(m["val_rmse"])


def test_window_probs_default_is_uniform_path():
    assert window_probs([5, 7], 1.0, None) is None


def test_window_probs_alpha_zero_gives_equal_dataset_mass():
    p = window_probs([2, 8], 0.0, None)
    assert p.sum() == pytest.approx(1.0) and p[:2].sum() == pytest.approx(0.5)


def test_window_probs_weights_set_dataset_mass_ratio():
    p = window_probs([2, 8], 0.0, [1.0, 3.0])
    assert p[:2].sum() == pytest.approx(0.25) and p[2:].sum() == pytest.approx(0.75)


def test_window_probs_rejects_empty_dataset():
    with pytest.raises(ValueError):
        window_probs([0, 4], 0.5, None)


def test_param_stats_counts_trainable():
    s = param_stats(StubPolicy(16))
    assert s["trainable"] == s["total"] and s["trainable_pct"] == pytest.approx(100.0)


def test_peak_rss_is_positive():
    assert peak_rss_mb() > 0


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
    assert man["runtime"]["model"]["trainable_pct"] == pytest.approx(100.0)
    assert man["runtime"]["resources"]["peak_rss_mb"] > 0
    assert man["runtime"]["deterministic"]["torch_use_deterministic_algorithms"] is True


def test_run_experiment_restores_deterministic_flag(tmp_path, stub_builder, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "stub" / "meta").mkdir(parents=True)
    (tmp_path / "data" / "stub" / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v3.0"}))
    torch.use_deterministic_algorithms(False)
    run_experiment(cfg(), tmp_path / "out", builder=stub_builder)
    assert torch.are_deterministic_algorithms_enabled() is False
    torch.use_deterministic_algorithms(True, warn_only=True)
    run_experiment(cfg(), tmp_path / "out2", builder=stub_builder)
    assert torch.are_deterministic_algorithms_enabled() is True
    assert torch.is_deterministic_algorithms_warn_only_enabled() is True
    torch.use_deterministic_algorithms(False)


def test_stub_act_k_equals_sequential_acts():
    p, b = make_policy(), {"state": torch.rand(4, 4)}
    torch.manual_seed(3)
    seq = torch.stack([p.act(b) for _ in range(3)])
    torch.manual_seed(3)
    assert torch.equal(p.act_k(b, 3), seq)


def test_val_subset_strided_deterministic_and_sized():
    from vla_ft_lab.runs.trainer import val_subset
    ds = StubDataset(100)
    assert val_subset(ds, None) is ds and val_subset(ds, 100) is ds and val_subset(ds, 500) is ds
    a = val_subset(ds, 7)
    assert len(a) == 7 and a.indices[0] == 0 and a.indices[-1] == 99
    assert list(a.indices) == list(val_subset(StubDataset(100, seed=1), 7).indices)
    assert len(val_subset(ds, 1)) == 1
