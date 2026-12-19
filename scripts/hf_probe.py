"""Real-weights timing probe, not a test. Loads SmolVLM-256M from the local HF cache (offline), runs 5 forward+backward
steps at batch 4 in the LoRA cell, on CPU and then MPS (each in try/except). Forward+backward only, no optimizer step.
Run: PYTHONPATH=src .venv/bin/python scripts/hf_probe.py"""
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # use the cache only; never touch the network

import torch  # noqa: E402

from vla_ft_lab.models import HFBackbone, VLAPolicy, apply_lora, set_trainable  # noqa: E402
from vla_ft_lab.models.heads import D_MAX  # noqa: E402
from vla_ft_lab.runs.trainer import param_stats, peak_rss_mb  # noqa: E402

STEPS, BATCH = 5, 4


def make_batch(backbone, device):
    tokens = torch.stack([backbone.tokenize("pick up the cube and place it in the bin")] * BATCH)
    mask = torch.zeros(BATCH, D_MAX, dtype=torch.bool)
    mask[:, :14] = True
    return {"image": torch.rand(BATCH, 3, 64, 64), "state": torch.rand(BATCH, 14), "tokens": tokens,
            "action": torch.randn(BATCH, 16, D_MAX) * mask[:, None, :], "action_mask": mask,
            "embodiment_id": torch.tensor([0, 1, 0, 1])}, device


def time_steps(policy, batch, device):
    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    policy.to(device).train()
    times = []
    for _ in range(STEPS):
        t0 = time.perf_counter()
        policy.zero_grad(set_to_none=True)
        policy.loss(batch).backward()
        if device.type == "mps":
            torch.mps.synchronize()
        times.append(time.perf_counter() - t0)
    return times


def main() -> None:
    t0 = time.perf_counter()
    backbone = HFBackbone(local_files_only=True)  # pinned default id and revision, image_size 512
    print(f"backbone loaded in {time.perf_counter() - t0:.1f}s; feat_dim={backbone.feat_dim}; "
          f"image tokens per frame={backbone.n_img}; tokens per task={backbone.tokenize('x').shape[0]}")
    policy = VLAPolicy(backbone, n_embodiments=2, emb_dim=32, horizon=16, state_dim=14, head="flow", hidden=256)
    apply_lora(policy.backbone, r=8, alpha=16.0, target_names=("q_proj", "v_proj"), must_contain="text_model")
    set_trainable(policy, vision=False, backbone=False, lora=True)
    s = param_stats(policy)
    print(f"cell=lora  trainable {s['trainable']:,} of {s['total']:,} ({s['trainable_pct']:.3f}%)")
    batch, _ = make_batch(backbone, None)
    batch["frame_key"] = [f"probe|{i}" for i in range(BATCH)]  # fixed keys: step 1 fills the feature cache

    for name in ("cpu", "mps", "cpu+cache"):
        try:
            device = torch.device(name.split("+")[0])
            if name == "mps" and not torch.backends.mps.is_available():
                raise RuntimeError("MPS not available")
            backbone.feature_cache = name.endswith("+cache")  # valid: vision and connector are frozen in this cell
            backbone._feats.clear()
            times = time_steps(policy, batch, device)
            mem = (f"{torch.mps.driver_allocated_memory() / 2**20:.0f} MB driver-allocated (current, not peak)"
                   if name == "mps" else f"{peak_rss_mb():.0f} MB peak RSS of this process")
            print(f"{name}: steps {', '.join(f'{t:.2f}' for t in times)} s; mean {sum(times) / STEPS:.2f} s/step "
                  f"(first step includes warm-up); {mem}")
        except Exception as e:  # MPS may lack an op or be unavailable; report and continue
            print(f"{name}: FAILED {type(e).__name__}: {str(e)[:300]}")
        policy.to("cpu")
        backbone._feats.clear()


if __name__ == "__main__":
    main()
