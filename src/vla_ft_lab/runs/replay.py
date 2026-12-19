"""`replay <manifest>`: re-run the manifest's config from scratch and check it reproduces within the stored tolerance."""
import math
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from vla_ft_lab.runs.config import RunConfig
from vla_ft_lab.runs.manifest import dataset_info, read_manifest
from vla_ft_lab.runs.trainer import run_experiment


@dataclass
class ReplayReport:
    ok: bool
    issues: list = field(default_factory=list)


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def compare_metrics(stored: dict, fresh: dict, tol: float) -> list:
    a, b = _flatten(stored), _flatten(fresh)
    issues = []
    if a.keys() != b.keys():
        issues.append(f"metric keys differ: {sorted(a.keys() ^ b.keys())}")
    for k in sorted(a.keys() & b.keys()):
        if not math.isclose(a[k], b[k], rel_tol=0.0, abs_tol=tol):
            issues.append(f"{k}: stored {a[k]!r} replay {b[k]!r} (tol {tol})")
    return issues


def replay(manifest_path, builder=None) -> ReplayReport:
    m = read_manifest(Path(manifest_path))
    cfg = RunConfig.model_validate(m["config"])
    issues = []
    if cfg.config_hash() != m["config_hash"]:
        issues.append("config hash mismatch: manifest config was edited")
    stored = {d["name"]: d for d in m["datasets"]}
    for d in dataset_info(cfg):
        if d["info_sha256"] != stored.get(d["name"], {}).get("info_sha256"):
            issues.append(f"dataset {d['name']} info.json changed since the run")
    if issues:
        return ReplayReport(False, issues)
    with tempfile.TemporaryDirectory() as tmp:
        fresh = run_experiment(cfg, Path(tmp) / "replay", builder=builder, resume=False)
    issues += compare_metrics(m["final_metrics"], fresh["final_metrics"], m["replay_tolerance"])
    return ReplayReport(not issues, issues)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    report = replay(argv[0])
    print("REPLAY OK" if report.ok else "REPLAY FAILED")
    for i in report.issues:
        print(" -", i)
    return 0 if report.ok else 1
