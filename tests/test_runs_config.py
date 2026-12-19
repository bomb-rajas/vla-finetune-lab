import pytest
from pydantic import ValidationError

from vla_ft_lab.runs.config import RunConfig, load_config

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
