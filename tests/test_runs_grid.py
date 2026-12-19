from vla_ft_lab.runs.grid import aggregate_table, mean_std


def man(cell, seed, val, base=0.9):
    head = cell.split("_")[1]
    fm = {"val_rmse": val, "val_rmse_single_draw": val + 0.1, "val_rmse_oracle_best_of_k": val - 0.1,
          "baseline_rmse": base, "val_rmse_by_embodiment": {"0": val, "1": val + 1.0},
          "baseline_rmse_by_embodiment": {"0": base, "1": base}}
    return {"name": f"{cell}_s{seed}", "config": {"seed": seed, "head": head}, "final_metrics": fm}


def test_mean_std_formats_sample_std_and_handles_single_value():
    assert mean_std([1.0, 2.0, 3.0]) == "2.0000 ± 1.0000 (n=3)"
    assert mean_std([2.0]) == "2.0000 ± n/a (n=1)"


def test_aggregate_reports_main_effects_and_seeds_beating_baseline():
    vals = {"emb_flow": 0.5, "off_flow": 0.6, "emb_l2": 0.7, "off_l2": 0.8}
    ms = [man(c, s, v + 0.01 * s, base=0.65) for c, v in vals.items() for s in range(3)]
    text = aggregate_table(ms)
    assert "emb_flow | 3 |" in text
    assert "conditioning: embedding minus off" in text and "-0.1000" in text  # mean of (0.5-0.6, 0.7-0.8)
    assert "head: flow minus l2" in text and "-0.2000" in text  # mean of (0.5-0.7, 0.6-0.8)
    rows = {r.split(" | ")[0]: r for r in text.splitlines()}
    assert rows["emb_flow"].endswith("| 3/3")  # all seeds below the 0.65 baseline
    assert rows["off_l2"].endswith("| 0/3")
    assert "oracle best-of-K (uses targets)" in text


def test_aggregate_single_seed_has_no_ci_or_effects():
    text = aggregate_table([man("emb_flow", 0, 0.5)])
    assert "n/a" in text and "main effects" not in text
