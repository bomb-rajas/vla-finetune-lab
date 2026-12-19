"""`compare`: list runs side by side and the config keys that differ between them."""
import sys
from pathlib import Path

from vla_ft_lab.runs.manifest import read_manifest
from vla_ft_lab.runs.replay import flatten

METRICS = ["val_rmse", "val_rmse_single_draw", "val_rmse_oracle_best_of_k", "baseline_rmse"]


def config_diff(manifests: list[dict]) -> dict[str, list]:
    """Config keys whose value differs across manifests: key -> one value per manifest, in order."""
    flat = [flatten(m["config"]) for m in manifests]
    keys = sorted(set().union(*flat))
    return {k: [f.get(k) for f in flat] for k in keys if len({repr(f.get(k)) for f in flat}) > 1}


def format_compare(manifests: list[dict]) -> str:
    names = [m["name"] for m in manifests]
    rows = [["run"] + names]
    for k in METRICS:
        rows.append([k] + [f"{m['final_metrics'].get(k, float('nan')):.4f}" for m in manifests])
    rows.append(["trainable %"] + [f"{m['runtime']['model']['trainable_pct']:.2f}" if "runtime" in m else "-" for m in manifests])
    diff = config_diff(manifests)
    rows.append(["-- config differences --"] + [""] * len(names))
    for k, vals in diff.items():
        rows.append([k] + [str(v) for v in vals])
    w = [max(len(r[i]) for r in rows) for i in range(len(names) + 1)]
    return "\n".join("  ".join(c.ljust(w[i]) for i, c in enumerate(r)) for r in rows)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    print(format_compare([read_manifest(Path(p)) for p in argv]))
    return 0
