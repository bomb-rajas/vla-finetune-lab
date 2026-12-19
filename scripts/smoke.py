"""Offline smoke (<90 s CPU): fixture data for two embodiments (6-D and 14-D), tiny policy, flow head.
Asserts: loss decreases, replay reproduces the manifest within tolerance. Prints a table."""
import tempfile
import time
from pathlib import Path

from vla_ft_lab.data.fixture import make_fixture
from vla_ft_lab.runs.config import RunConfig
from vla_ft_lab.runs.replay import replay
from vla_ft_lab.runs.trainer import run_experiment


def main() -> None:
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "data"
        eps = (24,) * 8  # 8 episodes -> 6 train / 2 val; a 3-episode fixture leaves one val episode
        make_fixture(data, "svla_so101_pickplace", dim=6, lengths=eps)
        make_fixture(data, "aloha_sim_insertion_human", dim=14, lengths=eps)
        cfg = RunConfig(name="smoke", seed=0, datasets=["svla_so101_pickplace", "aloha_sim_insertion_human"],
                        data_root=str(data), horizon=8, head="flow", flow_samples=4, steps=60,
                        batch_size=8, checkpoint_every=20, lr=1e-3, device="cpu")
        out = Path(tmp) / "run"
        m = run_experiment(cfg, out)
        mt, rt = m["final_metrics"], m["runtime"]
        pm = rt["model"]
        assert mt["train_loss_last_k"] < mt["train_loss_first_k"], "loss did not decrease"
        report = replay(out / "manifest.json")
        assert report.ok, report.issues
        rows = [
            ("train loss (first k / last k)", f"{mt['train_loss_first_k']:.4f} / {mt['train_loss_last_k']:.4f}"),
            ("val RMSE, flow mean-of-4", f"{mt['val_rmse']:.4f}"),
            ("val RMSE, flow single draw (mean of 4)", f"{mt['val_rmse_single_draw']:.4f}"),
            ("val RMSE, flow oracle best-of-4 (uses targets)", f"{mt['val_rmse_oracle_best_of_k']:.4f}"),
            ("mean-action baseline RMSE", f"{mt['baseline_rmse']:.4f}"),
            ("val RMSE by embodiment (0=6-D, 1=14-D)", ", ".join(f"{k}: {v:.4f}" for k, v in mt["val_rmse_by_embodiment"].items())),
            ("trainable params (share of total)", f"{pm['trainable']:,} of {pm['total']:,} ({pm['trainable_pct']:.1f}%)"),
            ("peak RSS of this process (MB)", f"{rt['resources']['peak_rss_mb']:.0f}"),
            ("replay", "reproduced within " + f"{m['replay_tolerance']:g}"),
        ]
    w = max(len(r[0]) for r in rows)
    print(f"{'metric':<{w}}  value")
    for k, v in rows:
        print(f"{k:<{w}}  {v}")
    print(f"elapsed {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
