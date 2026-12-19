"""Run a config grid over seeds, then print per-run and aggregate tables.

python scripts/run_grid.py configs/grid/*.yaml --seeds 0 --out runs/grid        # pilot
python scripts/run_grid.py configs/grid/*.yaml --seeds 1 2 --out runs/grid      # remaining seeds
python scripts/run_grid.py configs/grid/*.yaml --seeds 0 1 2 --report-only --out runs/grid
"""
import argparse
from pathlib import Path

from vla_ft_lab.runs.compare import format_compare
from vla_ft_lab.runs.grid import aggregate_table, run_grid
from vla_ft_lab.runs.manifest import read_manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", default="runs/grid")
    ap.add_argument("--data-root", default="../datasets")
    ap.add_argument("--jobs", type=int, default=4, help="concurrent training processes")
    ap.add_argument("--threads", type=int, default=2, help="OMP_NUM_THREADS per process")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args(argv)
    if not a.report_only:
        run_grid(a.configs, a.seeds, a.out, a.data_root, a.jobs, a.threads)
    dirs = [Path(a.out) / f"{Path(c).stem}_s{s}" for s in a.seeds for c in a.configs]
    manifests = [read_manifest(d / "manifest.json") for d in dirs]
    print(format_compare(manifests))
    print()
    print(aggregate_table(manifests))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
