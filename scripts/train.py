"""Train one run: python scripts/train.py configs/tiny_flow.yaml --out runs/tiny_flow [--data-root ../datasets]"""
import argparse
import json

from vla_ft_lab.runs.config import load_config
from vla_ft_lab.runs.trainer import run_experiment


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", default=None, help="overrides data_root in the config")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.data_root:
        cfg = cfg.model_copy(update={"data_root": args.data_root})
    manifest = run_experiment(cfg, args.out, resume=not args.no_resume)
    print(json.dumps(manifest["final_metrics"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
