import pytest
import torch

from vla_ft_lab.data.fixture import make_fixture
from vla_ft_lab.runs.config import RunConfig
from vla_ft_lab.runs.trainer import build_from_config, evaluate, mean_action_table


@pytest.fixture
def fixture_root(tmp_path, monkeypatch):
    make_fixture(tmp_path, "svla_so101_pickplace", dim=6)
    make_fixture(tmp_path, "aloha_sim_insertion_human", dim=14)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def cfg(root, **kw):
    base = {"datasets": ["svla_so101_pickplace", "aloha_sim_insertion_human"], "data_root": str(root), "horizon": 4, "batch_size": 4}
    return RunConfig.model_validate({**base, **kw})


def test_build_items_have_model_inputs(fixture_root):
    policy, train_ds, val_ds = build_from_config(cfg(fixture_root))
    item = train_ds[0]
    assert {"image", "state", "action", "action_mask", "embodiment_id", "tokens"} <= set(item)
    assert item["action"].shape == (4, 14) and item["tokens"].dtype == torch.long
    assert len(train_ds) > 0 and len(val_ds) > 0


def test_embodiment_conditioning_off_uses_single_id(fixture_root):
    _, train_ds, _ = build_from_config(cfg(fixture_root, embodiment_conditioning=False))
    ids = {int(train_ds[i]["embodiment_id"]) for i in range(len(train_ds))}
    assert ids == {0}


def test_lora_freezes_backbone_except_adapters(fixture_root):
    policy, _, _ = build_from_config(cfg(fixture_root, lora=True, vision_frozen=True))
    trainable = [n for n, p in policy.named_parameters() if p.requires_grad]
    assert any("lora_" in n for n in trainable)
    assert all(("lora_" in n) or n.startswith(("head.", "embodiment.")) for n in trainable)


def test_conditioning_off_keeps_per_embodiment_metrics(fixture_root):
    on = cfg(fixture_root)
    off = cfg(fixture_root, embodiment_conditioning=False)
    pol, tr_on, va_on = build_from_config(on)
    _, tr_off, va_off = build_from_config(off)
    m_on = evaluate(pol, va_on, on, torch.device("cpu"), mean_action_table(tr_on))
    m_off = evaluate(pol, va_off, off, torch.device("cpu"), mean_action_table(tr_off))
    assert set(m_off["baseline_rmse_by_embodiment"]) == {"0", "1"}
    assert m_off["baseline_rmse"] == pytest.approx(m_on["baseline_rmse"])


def test_full_finetune_with_frozen_vision(fixture_root):
    policy, _, _ = build_from_config(cfg(fixture_root, lora=False, vision_frozen=True))
    names = {n for n, p in policy.named_parameters() if p.requires_grad}
    assert not any("backbone.vision" in n for n in names)
    assert any(n.startswith("backbone.text") for n in names)


def test_flow_and_l2_evaluate_end_to_end(fixture_root):
    for head in ("flow", "l2"):
        c = cfg(fixture_root, head=head, flow_samples=2)
        policy, train_ds, val_ds = build_from_config(c)
        m = evaluate(policy, val_ds, c, torch.device("cpu"), mean_action_table(train_ds))
        assert m["val_rmse"] >= 0 and set(m["val_rmse_by_embodiment"]) == {"0", "1"}


def episodes_per_part(ds):
    """Episode ids that have at least one window, per underlying dataset (episode ids repeat across datasets)."""
    return [{ep for ep, _ in part.windows} for part in ds.ds.datasets]


def test_train_and_val_windows_come_from_disjoint_episodes(fixture_root):
    _, train_ds, val_ds = build_from_config(cfg(fixture_root))
    for tr, va in zip(episodes_per_part(train_ds), episodes_per_part(val_ds)):
        assert tr and va and not (tr & va)


def test_val_episodes_do_not_depend_on_train_seed(fixture_root):
    _, _, val_a = build_from_config(cfg(fixture_root, seed=0))
    _, _, val_b = build_from_config(cfg(fixture_root, seed=7))
    assert episodes_per_part(val_a) == episodes_per_part(val_b)


def test_blind_ablation_removes_task_and_state_cues(fixture_root):
    off = cfg(fixture_root, embodiment_conditioning=False)
    blind = cfg(fixture_root, embodiment_conditioning=False, blind_ablation=True)
    _, plain_ds, _ = build_from_config(off)
    _, ds, _ = build_from_config(blind)
    items = [ds[i] for i in range(len(ds))]
    assert all(torch.equal(items[0]["tokens"], it["tokens"]) for it in items)
    assert all(int(torch.count_nonzero(it["state"])) == 0 for it in items)
    assert {int(it["embodiment"]) for it in items} == {0, 1}  # true embodiment kept for metric grouping
    assert int(plain_ds[0]["state"].abs().sum()) > 0
    assert len({tuple(plain_ds[i]["tokens"].tolist()) for i in range(len(plain_ds))}) > 1  # task text leaks without blind


def test_dataset_sizes_exposed_for_sampler(fixture_root):
    _, train_ds, _ = build_from_config(cfg(fixture_root))
    assert train_ds.sizes == [len(p) for p in train_ds.ds.datasets] and all(s > 0 for s in train_ds.sizes)
