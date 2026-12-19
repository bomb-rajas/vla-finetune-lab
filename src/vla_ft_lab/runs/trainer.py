"""Training loop, masked chunk metrics, checkpoint/resume.

Every batch and every stochastic draw is a pure function of (seed, step), so resume needs only
model, optimizer and step. Metrics are on normalised actions; padded dims (action_mask=0) never count.
"""
import json
import os
import resource
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset, Subset, default_collate as collate

from vla_ft_lab.runs.config import RunConfig

TASK_TOKENS = 32  # byte-level task tokens for the offline TinyVLM (vocab 256)
EMB_DIM, HIDDEN = 32, 256
SHARED_TASK = "shared task"  # blind ablation: identical task text for every embodiment


def step_seed(seed: int, step: int) -> int:
    return seed * 100003 + step


def batch_indices(seed: int, step: int, n: int, batch_size: int, probs=None) -> np.ndarray:
    rng = np.random.default_rng(step_seed(seed, step))
    if probs is None:
        return rng.integers(0, n, size=batch_size)
    return rng.choice(n, size=batch_size, p=probs)


def window_probs(sizes: list[int], alpha: float, weights: list[float] | None):
    """Per-window sampling probability. Dataset i gets mass ∝ N_i^alpha * w_i, split evenly over its N_i windows.
    Returns None for the default (alpha=1, no weights): uniform over all windows, the original draw."""
    if alpha == 1.0 and weights is None:
        return None
    if min(sizes) == 0:
        raise ValueError("sampler got an empty dataset")
    w = np.ones(len(sizes)) if weights is None else np.asarray(weights, dtype=float)
    mass = np.asarray(sizes, dtype=float) ** alpha * w
    mass /= mass.sum()
    return np.concatenate([np.full(n, m / n) for n, m in zip(sizes, mass)])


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
    vision = [p for n, p in named if "vision" in n or "connector" in n]  # same split as set_trainable
    rest = [p for n, p in named if not ("vision" in n or "connector" in n)]
    groups = [{"params": rest, "lr": cfg.lr}]
    if vision:
        groups.append({"params": vision, "lr": cfg.lr_vision})
    return torch.optim.AdamW(groups)


def param_stats(policy: torch.nn.Module) -> dict:
    total = sum(p.numel() for p in policy.parameters())
    trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "trainable_pct": 100.0 * trainable / total}


def peak_rss_mb() -> float:
    """Peak RSS of this process so far (not per run). ru_maxrss is bytes on macOS, KiB on Linux."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 2**10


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
    probs = window_probs(getattr(train_ds, "sizes", [len(train_ds)]), cfg.sampling_alpha, cfg.dataset_weights)
    n = len(train_ds)
    policy.train()
    while step < cfg.steps:
        torch.manual_seed(step_seed(cfg.seed, step))
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for j in range(cfg.grad_accum):
            idx = batch_indices(cfg.seed, step * cfg.grad_accum + j, n, cfg.batch_size, probs)
            batch = to_device(collate([train_ds[int(i)] for i in idx]), device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                loss = policy.loss(batch)
            scaler.scale(loss / cfg.grad_accum).backward()
            step_loss += float(loss.detach()) / cfg.grad_accum
        scaler.step(opt)
        scaler.update()
        losses.append(step_loss)
        step += 1
        if step % cfg.checkpoint_every == 0 or step == cfg.steps:
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save({"step": step, "model": policy.state_dict(), "optim": opt.state_dict(), "losses": losses}, tmp)
            os.replace(tmp, ckpt_path)
    # rewritten from the full loss list, so a resume never duplicates steps
    (out / "metrics.jsonl").write_text("".join(json.dumps({"step": i + 1, "loss": v}) + "\n" for i, v in enumerate(losses)))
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


def val_subset(ds, n: int | None):
    """Evenly strided val windows. Depends only on (len, n), so it is identical across seeds and cells."""
    if n is None or n >= len(ds):
        return ds
    return Subset(ds, np.unique(np.linspace(0, len(ds) - 1, n).round().astype(int)).tolist())


@torch.no_grad()
def evaluate(policy, ds, cfg: RunConfig, device: torch.device, baseline: dict) -> dict:
    """Val RMSE on normalised actions. Flow: K draws. Headline is mean-of-K (`val_rmse`); `val_rmse_single_draw` is the
    mean over the K draws of each draw's RMSE; `val_rmse_oracle_best_of_k` picks per sample the draw closest to ground
    truth, so it uses the target and is a lower bound, not a usable predictor. L2: one draw. Baseline: train mean."""
    policy.eval()
    policy.to(device)
    torch.manual_seed(step_seed(cfg.seed, 10**9))
    k = cfg.flow_samples if cfg.head == "flow" else 1
    mean_acc, best_acc, base_acc = {}, {}, {}
    draw_se = torch.zeros(k, dtype=torch.float64)
    n_total = 0.0
    for start in range(0, len(ds), cfg.batch_size):
        batch = to_device(collate([ds[i] for i in range(start, min(start + cfg.batch_size, len(ds)))]), device)
        gt, mask, emb = batch["action"], batch["action_mask"], _emb_key(batch)
        draws = policy.act_k(batch, k, steps=cfg.flow_steps)  # [K,B,H,D]
        se, n = masked_sq_err(draws.mean(0), gt, mask)
        _add(mean_acc, emb, se, n)
        per_draw = torch.stack([masked_sq_err(d, gt, mask)[0] for d in draws])  # [K,B]
        draw_se += per_draw.sum(1).cpu().double()  # MPS has no float64
        n_total += float(n.sum())
        best = per_draw.gather(0, per_draw.argmin(0, keepdim=True))[0]
        _add(best_acc, emb, best, n)
        base_pred = torch.stack([baseline[int(e)].to(device) for e in emb])
        bse, bn = masked_sq_err(base_pred, gt, mask)
        _add(base_acc, emb, bse, bn)
    policy.train()
    mean, best, base = _pooled(mean_acc), _pooled(best_acc), _pooled(base_acc)
    single = float(np.mean([_rmse(s, n_total) for s in draw_se.tolist()]))
    return {
        "val_rmse": mean["all"],
        "val_rmse_by_embodiment": mean["by_embodiment"],
        "val_rmse_single_draw": single,
        "val_rmse_oracle_best_of_k": best["all"],
        "baseline_rmse": base["all"],
        "baseline_rmse_by_embodiment": base["by_embodiment"],
    }


class _ModelInputs(Dataset):
    """Adds task `tokens`: byte-level, or from `tokenize` (the HF processor). With conditioning off, embodiment_id
    collapses to 0; with blind_ablation also the task text is shared and the state zeroed. `embodiment` keeps the true id."""

    def __init__(self, ds, condition_on_embodiment: bool, blind: bool = False, tokenize=None):
        self.ds, self.cond, self.blind, self.tokenize = ds, condition_on_embodiment, blind, tokenize

    @property
    def sizes(self) -> list[int]:
        return [len(d) for d in getattr(self.ds, "datasets", [self.ds])]

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        item = dict(self.ds[i])
        if self.blind:
            item["task"] = SHARED_TASK
            item["state"] = torch.zeros_like(item["state"])
        if self.tokenize is not None:
            item["tokens"] = self.tokenize(item["task"])
        else:
            ids = list(item["task"].encode("utf-8"))[:TASK_TOKENS]
            item["tokens"] = torch.tensor(ids + [0] * (TASK_TOKENS - len(ids)), dtype=torch.long)
        item["embodiment"] = item["embodiment_id"]
        if not self.cond:
            item["embodiment_id"] = torch.tensor(0, dtype=torch.int64)
        return item


def build_from_config(cfg: RunConfig):
    """Real data and model. Imports are lazy so the pure pieces above stay importable without them."""
    from vla_ft_lab.data.lerobot import EMBODIMENT_IDS, ChunkDataset
    from vla_ft_lab.models import HFBackbone, TinyVLM, VLAPolicy, apply_lora, set_trainable

    root = Path(cfg.data_root)
    # Episode split and per-dataset normalisation (fitted on train episodes) both use split_seed, not the train seed.
    train_parts = [ChunkDataset(str(root / n), "train", cfg.horizon, seed=cfg.split_seed) for n in cfg.datasets]
    val_parts = [ChunkDataset(str(root / n), "val", cfg.horizon, seed=cfg.split_seed) for n in cfg.datasets]
    if cfg.backbone == "hf":
        backbone = HFBackbone(cfg.hf_model_id, cfg.hf_revision, image_size=cfg.image_size,
                              feature_cache=cfg.feature_cache)
        tokenize = backbone.tokenize
    else:
        backbone, tokenize = TinyVLM(), None
    policy = VLAPolicy(backbone, n_embodiments=max(EMBODIMENT_IDS.values()) + 1, emb_dim=EMB_DIM,
                       horizon=cfg.horizon, state_dim=14, head=cfg.head, hidden=HIDDEN)
    if cfg.lora:
        if (cfg.lora_targets or ("text_qv" if cfg.backbone == "hf" else "proj")) == "text_qv":
            apply_lora(policy.backbone, cfg.lora_r, cfg.lora_alpha, ("q_proj", "v_proj"), must_contain="text_model")
        else:
            apply_lora(policy.backbone, cfg.lora_r, cfg.lora_alpha, ("proj",))
    set_trainable(policy, vision=not cfg.vision_frozen, backbone=not cfg.lora and not cfg.text_frozen, lora=cfg.lora)
    cond = cfg.embodiment_conditioning
    blind = cfg.blind_ablation
    return (policy, _ModelInputs(ConcatDataset(train_parts), cond, blind, tokenize),
            _ModelInputs(ConcatDataset(val_parts), cond, blind, tokenize))


def run_experiment(cfg: RunConfig, out_dir, builder=None, resume: bool = True) -> dict:
    """Build, train, evaluate, write manifest.json into out_dir. Returns the manifest dict.
    Deterministic algorithms are forced on for CPU runs only for the duration of the call; the caller's setting is restored."""
    from vla_ft_lab.runs.manifest import build_manifest, dataset_info, write_manifest

    builder = builder or build_from_config
    out = Path(out_dir)
    device = resolve_device(cfg.device)
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        if device.type == "cpu":
            torch.use_deterministic_algorithms(True)
        deterministic = {
            "torch_use_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
        }
        torch.manual_seed(cfg.seed)
        policy, train_ds, val_ds = builder(cfg)
        val_ds = val_subset(val_ds, cfg.val_max_windows)
        model = param_stats(policy)
        run = train(policy, train_ds, cfg, out, device, resume=resume)
        metrics = evaluate(policy, val_ds, cfg, device, mean_action_table(train_ds))
        losses = run["losses"]
        k = max(1, len(losses) // 5)
        metrics["train_loss_first_k"] = float(np.mean(losses[:k]))
        metrics["train_loss_last_k"] = float(np.mean(losses[-k:]))
        resources = {"peak_rss_mb": peak_rss_mb(),
                     "peak_cuda_allocated_mb": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None}
        manifest = build_manifest(cfg, run["checkpoint"], device.type, metrics, dataset_info(cfg),
                                  runtime={"deterministic": deterministic, "model": model, "resources": resources})
        write_manifest(out / "manifest.json", manifest)
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
    return json.loads(json.dumps(manifest))
