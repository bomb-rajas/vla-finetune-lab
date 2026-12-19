"""Per-run manifest: what produced a result, and what a replay must reproduce."""
import hashlib
import json
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from vla_ft_lab.runs.config import RunConfig

REPO_ROOT = Path(__file__).resolve().parents[3]  # src/vla_ft_lab/runs/manifest.py -> repo
PACKAGES = ["torch", "numpy", "scipy", "pandas", "pyarrow", "pydantic", "pyyaml", "transformers", "av"]


def replay_tolerance(device: str) -> float:
    """Absolute tolerance on metrics. CPU runs are expected to be exact; accelerators are not bitwise deterministic."""
    return 1e-5 if device == "cpu" else 1e-3


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_info(repo: Path) -> dict:
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = git("status", "--porcelain")
    return {"commit": git("rev-parse", "HEAD"), "dirty": None if status is None else bool(status)}


def package_versions() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for name in PACKAGES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def dataset_info(cfg: RunConfig) -> list[dict]:
    """Per dataset: SHA-256 of meta/info.json and of every parquet file (episode metadata and frames). Videos are not hashed."""
    out = []
    for name in cfg.datasets:
        root = (Path(cfg.data_root) / name).resolve()
        info_path = root / "meta" / "info.json"
        if not info_path.exists():
            raise FileNotFoundError(f"dataset info missing: {info_path}")
        parquets = [*root.glob("meta/episodes/**/*.parquet"), *root.glob("data/**/*.parquet")]
        files = {p.relative_to(root).as_posix(): sha256_file(p) for p in sorted([info_path, *parquets])}
        out.append({
            "name": name,
            "path": str(root),
            "files": files,
            "codebase_version": json.loads(info_path.read_text()).get("codebase_version"),
        })
    return out


def build_manifest(cfg: RunConfig, checkpoint: Path, device: str, metrics: dict, datasets: list[dict],
                   runtime: dict) -> dict:
    """runtime holds non-replayed facts: deterministic flags, model parameter counts, process resources."""
    return {
        "schema": 1,
        "name": cfg.name,
        "seed": cfg.seed,
        "config": cfg.model_dump(),
        "config_hash": cfg.config_hash(),
        "git": git_info(REPO_ROOT),
        "datasets": datasets,
        "packages": package_versions(),
        "device": device,
        "hf": {"model_id": cfg.hf_model_id, "revision": cfg.hf_revision} if cfg.backbone == "hf" else None,
        "checkpoint": str(checkpoint.resolve()),
        "final_metrics": metrics,
        "runtime": runtime,
        "replay_tolerance": replay_tolerance(device),
    }


def write_manifest(path: Path, manifest: dict) -> None:
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def read_manifest(path: Path) -> dict:
    return json.loads(Path(path).read_text())
