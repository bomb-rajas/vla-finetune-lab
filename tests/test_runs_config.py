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
