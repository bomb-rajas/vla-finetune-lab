"""Training loop, masked chunk metrics, checkpoint/resume.

Every batch and every stochastic draw is a pure function of (seed, step), so resume needs only
model, optimizer and step. Metrics are on normalised actions; padded dims (action_mask=0) never count.
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset, default_collate as collate

from vla_ft_lab.runs.config import RunConfig

TASK_TOKENS = 32  # byte-level task tokens for the offline TinyVLM (vocab 256)
EMB_DIM, HIDDEN = 32, 256


def step_seed(seed: int, step: int) -> int:
    return seed * 100003 + step


def batch_indices(seed: int, step: int, n: int, batch_size: int) -> np.ndarray:
    return np.random.default_rng(step_seed(seed, step)).integers(0, n, size=batch_size)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    return torch.device(name)


def amp_enabled(cfg: RunConfig, device: torch.device) -> bool:
    return cfg.amp and device.type == "cuda"


def to_device(batch: dict, device: torch.device) -> dict:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def masked_sq_err(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor):
    """pred, gt: [B,H,D]; mask: [B,D]. Returns per-sample (sum sq err, count of counted entries)."""
    m = mask[:, None, :].to(pred.dtype).expand_as(pred)
    return (((pred - gt) ** 2) * m).sum(dim=(1, 2)), m.sum(dim=(1, 2))


def build_optimizer(policy: torch.nn.Module, cfg: RunConfig) -> torch.optim.Optimizer:
    named = [(n, p) for n, p in policy.named_parameters() if p.requires_grad]
    vision = [p for n, p in named if "vision" in n]
    rest = [p for n, p in named if "vision" not in n]
    groups = [{"params": rest, "lr": cfg.lr}]
    if vision:
        groups.append({"params": vision, "lr": cfg.lr_vision})
    return torch.optim.AdamW(groups)


def train(policy, train_ds, cfg: RunConfig, out_dir, device: torch.device, resume: bool = True) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "checkpoint.pt"
    policy.to(device)
    opt = build_optimizer(policy, cfg)
    step, losses = 0, []
    if resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device)
        policy.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optim"])
        step, losses = ck["step"], ck["losses"]

    use_amp = amp_enabled(cfg, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    policy.train()
    while step < cfg.steps:
        idx = batch_indices(cfg.seed, step, len(train_ds), cfg.batch_size)
        batch = to_device(collate([train_ds[int(i)] for i in idx]), device)
        torch.manual_seed(step_seed(cfg.seed, step))
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            loss = policy.loss(batch)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(float(loss.detach()))
        step += 1
        if step % cfg.checkpoint_every == 0 or step == cfg.steps:
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save({"step": step, "model": policy.state_dict(), "optim": opt.state_dict(), "losses": losses}, tmp)
            os.replace(tmp, ckpt_path)
    return {"step": step, "losses": losses, "checkpoint": ckpt_path}


def _rmse(se: float, n: float) -> float:
    return float(np.sqrt(se / n)) if n > 0 else float("nan")


def _pooled(acc: dict) -> dict:
    se = sum(v[0] for v in acc.values())
    n = sum(v[1] for v in acc.values())
    return {"all": _rmse(se, n), "by_embodiment": {str(e): _rmse(v[0], v[1]) for e, v in sorted(acc.items())}}


def _add(acc: dict, emb: torch.Tensor, se: torch.Tensor, n: torch.Tensor) -> None:
    for e in emb.unique().tolist():
        sel = emb == e
        a = acc.setdefault(int(e), [0.0, 0.0])
        a[0] += float(se[sel].sum())
        a[1] += float(n[sel].sum())


def _emb_key(batch: dict) -> torch.Tensor:
    """True embodiment for grouping metrics; `embodiment_id` is collapsed to 0 when conditioning is off."""
    return batch["embodiment"] if "embodiment" in batch else batch["embodiment_id"]


def mean_action_table(ds, chunk: int = 256) -> dict:
    """Per-embodiment masked mean [H,D] over the (train) dataset; the mean-action baseline."""
    sums, counts = {}, {}
    for start in range(0, len(ds), chunk):
        b = collate([ds[i] for i in range(start, min(start + chunk, len(ds)))])
        key = _emb_key(b)
        for e in key.unique().tolist():
            sel = key == e
            a = b["action"][sel]
            m = b["action_mask"][sel].float()[:, None, :].expand_as(a)
            sums[e] = sums.get(e, 0) + (a * m).sum(0)
            counts[e] = counts.get(e, 0) + m.sum(0)
    return {e: sums[e] / counts[e].clamp_min(1) for e in sums}


@torch.no_grad()
def evaluate(policy, ds, cfg: RunConfig, device: torch.device, baseline: dict) -> dict:
    """Val RMSE on normalised actions. Flow: K draws, mean-of-K (headline) and best-of-K (per-sample pick).
    L2: a single draw. Baseline: per-embodiment train mean."""
    policy.eval()
    policy.to(device)
    torch.manual_seed(step_seed(cfg.seed, 10**9))
    k = cfg.flow_samples if cfg.head == "flow" else 1
    mean_acc, best_acc, base_acc = {}, {}, {}
    for start in range(0, len(ds), cfg.batch_size):
        batch = to_device(collate([ds[i] for i in range(start, min(start + cfg.batch_size, len(ds)))]), device)
        gt, mask, emb = batch["action"], batch["action_mask"], _emb_key(batch)
        draws = torch.stack([policy.act(batch) for _ in range(k)])  # [K,B,H,D]
        se, n = masked_sq_err(draws.mean(0), gt, mask)
        _add(mean_acc, emb, se, n)
        per_draw = torch.stack([masked_sq_err(d, gt, mask)[0] for d in draws])  # [K,B]
        best = per_draw.gather(0, per_draw.argmin(0, keepdim=True))[0]
        _add(best_acc, emb, best, n)
        base_pred = torch.stack([baseline[int(e)].to(device) for e in emb])
        bse, bn = masked_sq_err(base_pred, gt, mask)
        _add(base_acc, emb, bse, bn)
    policy.train()
    mean, best, base = _pooled(mean_acc), _pooled(best_acc), _pooled(base_acc)
    return {
        "val_rmse": mean["all"],
        "val_rmse_by_embodiment": mean["by_embodiment"],
        "val_rmse_best_of_k": best["all"],
        "baseline_rmse": base["all"],
        "baseline_rmse_by_embodiment": base["by_embodiment"],
    }


class _ModelInputs(Dataset):
    """Adds byte-level task `tokens`; optionally collapses embodiment_id to 0 (conditioning off)."""

    def __init__(self, ds, condition_on_embodiment: bool):
        self.ds, self.cond = ds, condition_on_embodiment

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        item = dict(self.ds[i])
        ids = list(item["task"].encode("utf-8"))[:TASK_TOKENS]
        item["tokens"] = torch.tensor(ids + [0] * (TASK_TOKENS - len(ids)), dtype=torch.long)
        item["embodiment"] = item["embodiment_id"]
        if not self.cond:
            item["embodiment_id"] = torch.tensor(0, dtype=torch.int64)
        return item


def build_from_config(cfg: RunConfig):
    """Real data and model. Imports are lazy so the pure pieces above stay importable without them."""
    from vla_ft_lab.data.lerobot import EMBODIMENT_IDS, ChunkDataset
    from vla_ft_lab.models import TinyVLM, VLAPolicy, apply_lora, set_trainable

    if cfg.backbone != "tiny":
        raise NotImplementedError("hf backbone is not wired: needs its own processor tokens; unverified here")
    root = Path(cfg.data_root)
    # Per-dataset normalisation is fitted on that dataset's train episodes (inside ChunkDataset).
    train_parts = [ChunkDataset(str(root / n), "train", cfg.horizon, seed=cfg.seed) for n in cfg.datasets]
    val_parts = [ChunkDataset(str(root / n), "val", cfg.horizon, seed=cfg.seed) for n in cfg.datasets]
    backbone = TinyVLM()
    policy = VLAPolicy(backbone, n_embodiments=max(EMBODIMENT_IDS.values()) + 1, emb_dim=EMB_DIM,
                       horizon=cfg.horizon, state_dim=14, head=cfg.head, hidden=HIDDEN)
    if cfg.lora:
        apply_lora(policy.backbone, target_names=("proj",))  # TinyVLM has no q_proj/v_proj
    set_trainable(policy, vision=not cfg.vision_frozen, backbone=not cfg.lora, lora=cfg.lora)
    cond = cfg.embodiment_conditioning
    return policy, _ModelInputs(ConcatDataset(train_parts), cond), _ModelInputs(ConcatDataset(val_parts), cond)


def run_experiment(cfg: RunConfig, out_dir, builder=None, resume: bool = True) -> dict:
    """Build, train, evaluate, write manifest.json into out_dir. Returns the manifest dict."""
    from vla_ft_lab.runs.manifest import build_manifest, dataset_info, write_manifest

    builder = builder or build_from_config
    out = Path(out_dir)
    device = resolve_device(cfg.device)
    if device.type == "cpu":
        torch.use_deterministic_algorithms(True)
    torch.manual_seed(cfg.seed)
    policy, train_ds, val_ds = builder(cfg)
    run = train(policy, train_ds, cfg, out, device, resume=resume)
    metrics = evaluate(policy, val_ds, cfg, device, mean_action_table(train_ds))
    losses = run["losses"]
    k = max(1, len(losses) // 5)
    metrics["train_loss_first_k"] = float(np.mean(losses[:k]))
    metrics["train_loss_last_k"] = float(np.mean(losses[-k:]))
    manifest = build_manifest(cfg, run["checkpoint"], device.type, metrics, dataset_info(cfg))
    write_manifest(out / "manifest.json", manifest)
    return json.loads(json.dumps(manifest))
