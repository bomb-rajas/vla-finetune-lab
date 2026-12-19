from vla_ft_lab.runs.compare import config_diff, format_compare


def man(name, **cfg):
    base = {"seed": 0, "head": "flow", "datasets": ["a"], "lr": 1e-3}
    return {"name": name, "config": {**base, **cfg}, "final_metrics": {"val_rmse": 0.5}, "runtime": {"model": {"trainable_pct": 100.0}}}


def test_config_diff_lists_only_changed_keys():
    d = config_diff([man("a"), man("b", seed=1, head="l2")])
    assert d == {"head": ["flow", "l2"], "seed": [0, 1]}


def test_config_diff_identical_is_empty():
    assert config_diff([man("a"), man("b")]) == {}


def test_format_compare_has_each_run_and_diff():
    text = format_compare([man("a"), man("b", seed=1)])
    assert "a" in text and "b" in text and "seed" in text and "val_rmse" in text
