"""End-to-end HF path on fixture data and a random-weight tiny Idefics3: builder, one loss, a short run, manifest."""
import pytest

pytest.importorskip("transformers")

from stubs import make_tiny_idefics3_dir  # noqa: E402
from vla_ft_lab.data.fixture import make_fixture  # noqa: E402
from vla_ft_lab.runs.config import RunConfig  # noqa: E402
from vla_ft_lab.runs.manifest import read_manifest  # noqa: E402
from vla_ft_lab.runs.trainer import build_from_config, run_experiment  # noqa: E402


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    base = tmp_path_factory.mktemp("hf_env")
    data = base / "data"
    make_fixture(data, "svla_so101_pickplace", dim=6, lengths=(12, 10, 14, 12))
    return data, make_tiny_idefics3_dir(base / "model")


def hf_cfg(env, **kw):
    data, model = env
    base = {"name": "hf_t", "datasets": ["svla_so101_pickplace"], "data_root": str(data), "backbone": "hf",
            "hf_model_id": model, "hf_revision": "main", "image_size": 64, "horizon": 4, "flow_steps": 2,
            "flow_samples": 1, "steps": 2, "batch_size": 2, "checkpoint_every": 1, "device": "cpu"}
    return RunConfig.model_validate({**base, **kw})


def test_builder_tokens_and_one_loss(env):
    import torch
    from torch.utils.data import default_collate
    policy, train_ds, _ = build_from_config(hf_cfg(env, lora=True))
    batch = default_collate([train_ds[i] for i in range(2)])
    assert batch["tokens"].shape == (2, 128) and batch["tokens"].dtype == torch.long
    loss = policy.loss(batch)
    loss.backward()
    assert torch.isfinite(loss)


def test_run_experiment_records_hf_source_and_cell_trainable_share(env, tmp_path):
    out = {}
    for cell, kw in {"head_only": {"text_frozen": True}, "lora": {"lora": True}}.items():
        out[cell] = run_experiment(hf_cfg(env, **kw), tmp_path / cell)
    assert out["head_only"]["runtime"]["model"]["trainable"] < out["lora"]["runtime"]["model"]["trainable"]
    assert out["head_only"]["runtime"]["model"]["trainable_pct"] < out["lora"]["runtime"]["model"]["trainable_pct"] < 100
    m = read_manifest(tmp_path / "lora" / "manifest.json")
    assert m["hf"] == {"model_id": env[1], "revision": "main"}


def test_feature_cache_run_fills_cache_and_trains(env, tmp_path):
    out = run_experiment(hf_cfg(env, lora=True, feature_cache=True), tmp_path / "fc")
    assert out["runtime"]["model"]["trainable"] > 0
    import json, math
    rows = [json.loads(l) for l in (tmp_path / "fc" / "metrics.jsonl").read_text().splitlines()]
    assert rows and all(math.isfinite(r["loss"]) for r in rows if "loss" in r)
