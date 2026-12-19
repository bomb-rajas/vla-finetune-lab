"""Replay a run: python scripts/replay.py runs/tiny_flow/manifest.json"""
import sys

from vla_ft_lab.runs.replay import main

if __name__ == "__main__":
    sys.exit(main())
