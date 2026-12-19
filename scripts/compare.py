"""Compare runs: python scripts/compare.py runs/a/manifest.json runs/b/manifest.json"""
import sys

from vla_ft_lab.runs.compare import main

if __name__ == "__main__":
    sys.exit(main())
