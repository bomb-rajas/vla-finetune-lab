import pytest
from pydantic import ValidationError

from vla_ft_lab.runs.config import HF_FIELDS, RunConfig, load_config

BASE = {"datasets": ["svla_so101_pickplace", "aloha_sim_insertion_human"]}


def test_defaults_and_literals():
    cfg = RunConfig.model_validate(BASE)
    assert cfg.head == "flow" and cfg.backbone == "tiny" and cfg.device == "cpu"


def test_rejects_unknown_key():
    with pytest.raises(ValidationError):
        RunConfig.model_validate({**BASE, "learning_rate": 1e-3})


@pytest.mark.parametrize("field,value", [("head", "diffusion"), ("backbone", "big"), ("steps", 0), ("batch_size", -1), ("lr", 0.0), ("datasets", [])])
def test_rejects_invalid_values(field, value):
    with pytest.raises(ValidationError):
        RunConfig.model_validate({**BASE, field: value})


def test_hash_is_stable_and_ignores_data_root():
    a = RunConfig.model_validate({**BASE, "data_root": "/a"})
    b = RunConfig.model_validate({**BASE, "data_root": "/elsewhere"})
    assert a.config_hash() == b.config_hash()
    assert a.config_hash() == RunConfig.model_validate(BASE).config_hash()


def test_hash_changes_with_seed():
    assert RunConfig.model_validate({**BASE, "seed": 1}).config_hash() != RunConfig.model_validate(BASE).config_hash()


def test_load_yaml(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("datasets: [svla_so101_pickplace]\nhead: l2\nseed: 3\n")
    cfg = load_config(p)
    assert cfg.head == "l2" and cfg.seed == 3


def test_new_fields_defaults_keep_old_behaviour():
    cfg = RunConfig.model_validate(BASE)
    assert cfg.split_seed == 0 and cfg.grad_accum == 1 and cfg.flow_steps == 16
    assert cfg.sampling_alpha == 1.0 and cfg.dataset_weights is None and cfg.blind_ablation is False


def test_blind_ablation_requires_conditioning_off():
    with pytest.raises(ValidationError):
        RunConfig.model_validate({**BASE, "blind_ablation": True})
    assert RunConfig.model_validate({**BASE, "blind_ablation": True, "embodiment_conditioning": False}).blind_ablation


@pytest.mark.parametrize("weights", [[1.0], [1.0, 0.0], [1.0, -2.0], [1.0, 2.0, 3.0]])
def test_dataset_weights_must_match_datasets_and_be_positive(weights):
    with pytest.raises(ValidationError):
        RunConfig.model_validate({**BASE, "dataset_weights": weights})


@pytest.mark.parametrize("field,value", [("sampling_alpha", -0.5), ("grad_accum", 0), ("flow_steps", 0)])
def test_new_numeric_fields_validated(field, value):
    with pytest.raises(ValidationError):
        RunConfig.model_validate({**BASE, field: value})


def test_hf_fields_defaults_and_pins():
    cfg = RunConfig.model_validate({**BASE, "backbone": "hf"})
    assert cfg.hf_model_id == "HuggingFaceTB/SmolVLM-256M-Instruct"
    assert cfg.hf_revision == "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"
    assert cfg.image_size == 512 and cfg.lora_r == 8 and cfg.lora_alpha == 16.0 and cfg.lora_targets is None
    assert cfg.text_frozen is False


@pytest.mark.parametrize("bad", [{"backbone": "hf", "lora_targets": "proj"}, {"backbone": "tiny", "lora_targets": "text_qv"}])
def test_lora_targets_must_fit_backbone(bad):
    with pytest.raises(ValidationError):
        RunConfig.model_validate({**BASE, **bad})


@pytest.mark.parametrize("cell", ["head_only", "lora", "full", "vision_unfrozen"])
def test_ablation_cells_load_and_are_hf(cell):
    from pathlib import Path
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "hf" / f"{cell}.yaml")
    assert cfg.backbone == "hf" and cfg.hf_revision == BASE_REV
    flags = (cfg.lora, cfg.text_frozen, cfg.vision_frozen)
    expected = {"head_only": (False, True, True), "lora": (True, False, True),
                "full": (False, False, True), "vision_unfrozen": (False, True, False)}[cell]
    assert flags == expected


BASE_REV = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"


def test_feature_cache_needs_hf_and_frozen_vision():
    with pytest.raises(ValidationError):
        RunConfig.model_validate({**BASE, "backbone": "hf", "feature_cache": True, "vision_frozen": False})
    with pytest.raises(ValidationError):
        RunConfig.model_validate({**BASE, "feature_cache": True})
    assert RunConfig.model_validate({**BASE, "backbone": "hf", "feature_cache": True}).feature_cache


def test_hash_ignores_hf_fields_at_defaults():
    # a pre-HF config dict must hash as before: the new fields are excluded while at default
    cfg = RunConfig.model_validate(BASE)
    assert cfg.config_hash() == RunConfig.model_validate({**BASE, "image_size": 512}).config_hash()
    assert cfg.config_hash() != RunConfig.model_validate({**BASE, "image_size": 64}).config_hash()


def test_hash_unchanged_while_val_max_windows_is_none():
    # pinned from the pre-change code: an existing manifest must still replay
    assert RunConfig.model_validate(BASE).config_hash() == "7c9b66d9a7d274ab8e901b32db1d2599a519fd80d2d2d3acc31cabef3c862852"
    assert RunConfig.model_validate({**BASE, "val_max_windows": 512}).config_hash() != RunConfig.model_validate(BASE).config_hash()
