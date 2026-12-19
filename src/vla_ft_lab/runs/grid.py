"""Grid runner: one training process per (config cell, seed), manifests under runs/, aggregate table with bootstrap CIs.

Cell = config file stem (e.g. `emb_flow`, `off_l2`). Cell names are `<conditioning>_<head>`; `off` is the blind ablation.
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from vla_ft_lab.runs.compare import format_compare
from vla_ft_lab.runs.config import load_config
from vla_ft_lab.runs.manifest import read_manifest
from vla_ft_lab.runs.stats import bootstrap_ci

REPO_ROOT = Path(__file__).resolve().parents[3]
EMB_LABEL = {"0": "6-D svla", "1": "14-D aloha"}  # embodiment ids from data/lerobot.py EMBODIMENT_IDS


def run_one(cell_path: str, seed: int, out: str, data_root: str, threads: int) -> Path:
    """Train one cell at one seed in a subprocess (scripts/train.py). Skips it if its manifest already exists."""
    stem = Path(cell_path).stem
    d = (Path(out) / f"{stem}_s{seed}").resolve()
    if (d / "manifest.json").exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    cfg = load_config(cell_path).model_copy(update={"seed": seed, "name": d.name})
    (d / "config.yaml").write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
    with open(d / "train.log", "w") as log:
        subprocess.run([sys.executable, str(REPO_ROOT / "scripts/train.py"), str(d / "config.yaml"), "--out", str(d),
                        "--data-root", data_root], check=True, env=env, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT)
    return d


def run_grid(cells: list[str], seeds: list[int], out: str, data_root: str, jobs: int, threads: int) -> list[Path]:
    work = [(c, s) for s in seeds for c in cells]
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        return list(ex.map(lambda j: run_one(j[0], j[1], out, data_root, threads), work))


def mean_std(vals) -> str:
    x = np.asarray(vals, dtype=float)
    if x.size == 0:
        return "n/a"
    sd = f"{x.std(ddof=1):.4f}" if x.size > 1 else "n/a"
    return f"{x.mean():.4f} ± {sd} (n={x.size})"


def _cell(m: dict) -> str:
    return m["name"].rsplit("_s", 1)[0]


def _cell_rows(manifests: list[dict]) -> dict[str, list[dict]]:
    cells: dict[str, list[dict]] = {}
    for m in sorted(manifests, key=lambda m: m["config"]["seed"]):
        cells.setdefault(_cell(m), []).append(m)
    return cells


def _metric(ms: list[dict], key: str) -> list[float]:
    return [m["final_metrics"][key] for m in ms]


def main_effects(cells: dict[str, list[dict]]) -> list[str]:
    """Paired-by-seed main effects on val RMSE for the 2x2 (conditioning x head) design. Positive = second level is worse.
    Conditioning effect = learned embedding minus off; head effect = flow minus l2. Needs all four cells with equal seeds."""
    need = ["emb_flow", "emb_l2", "off_flow", "off_l2"]
    if not all(c in cells for c in need):
        return []
    seeds = [m["config"]["seed"] for m in cells["emb_flow"]]
    by = {c: {m["config"]["seed"]: m["final_metrics"]["val_rmse"] for m in cells[c]} for c in need}
    if not all(set(by[c]) == set(seeds) for c in need):
        return []
    cond = [np.mean([by["emb_flow"][s] - by["off_flow"][s], by["emb_l2"][s] - by["off_l2"][s]]) for s in seeds]
    head = [np.mean([by["emb_flow"][s] - by["emb_l2"][s], by["off_flow"][s] - by["off_l2"][s]]) for s in seeds]
    lines = ["main effects (val RMSE, paired by seed; 95% percentile bootstrap CI over seeds):"]
    for name, vals in [("conditioning: embedding minus off", cond), ("head: flow minus l2", head)]:
        lo, hi = bootstrap_ci(vals) if len(vals) > 1 else (float("nan"), float("nan"))
        lines.append(f"  {name:<34} mean {np.mean(vals):+.4f}  CI [{lo:+.4f}, {hi:+.4f}]  per seed {[round(float(v), 4) for v in vals]}")
    return lines


def aggregate_table(manifests: list[dict]) -> str:
    cells = _cell_rows(manifests)
    rows = ["cell | seeds | val RMSE mean ± std | 95% bootstrap CI of mean | flow single-draw | oracle best-of-K (uses targets) "
            "| mean-action baseline | per-embodiment val RMSE | per-embodiment baseline | seeds beating baseline"]
    for cell, ms in cells.items():
        v = _metric(ms, "val_rmse")
        ci = f"[{bootstrap_ci(v)[0]:.4f}, {bootstrap_ci(v)[1]:.4f}]" if len(v) > 1 else "n/a"
        single = mean_std(_metric(ms, "val_rmse_single_draw")) if ms[0]["config"]["head"] == "flow" else "same as val (1 draw)"
        oracle = mean_std(_metric(ms, "val_rmse_oracle_best_of_k")) if ms[0]["config"]["head"] == "flow" else "n/a"
        emb = "; ".join(f"{EMB_LABEL[e]} {mean_std([m['final_metrics']['val_rmse_by_embodiment'][e] for m in ms])}"
                        for e in EMB_LABEL)
        base = "; ".join(f"{EMB_LABEL[e]} {np.mean([m['final_metrics']['baseline_rmse_by_embodiment'][e] for m in ms]):.4f}"
                         for e in EMB_LABEL)
        beat = sum(m["final_metrics"]["val_rmse"] < m["final_metrics"]["baseline_rmse"] for m in ms)
        rows.append(f"{cell} | {len(ms)} | {mean_std(v)} | {ci} | {single} | {oracle} | "
                    f"{mean_std(_metric(ms, 'baseline_rmse'))} | {emb} | {base} | {beat}/{len(ms)}")
    return "\n".join(rows + main_effects(cells))
