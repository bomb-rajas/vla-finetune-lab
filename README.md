# vla-finetune-lab

Reproducible pipeline for fine-tuning a small vision-language model with a flow-matching action head,
across embodiments with different action dimensions (6-D `svla_so101_pickplace`, 14-D `aloha_sim_insertion_human`).

Status: early. Training, manifests, replay, comparison and the offline tests exist. The real VLM, the public VLA baseline and the ablation grid have not been run.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
python scripts/smoke.py          # offline, CPU, under a minute; prints a metric table
pytest -q
```

Editable install needs network for pip's build isolation. `av` is a core dependency because `data/video.py` imports it at load time.

Train, replay and compare. Configs set `data_root: ../datasets`, which is resolved against the current working directory, so run commands from the repo root with the dataset folder one level above it (or pass `--data-root`):

```bash
python scripts/train.py configs/tiny_flow.yaml --out runs/tiny_flow
python scripts/replay.py runs/tiny_flow/manifest.json   # REPLAY OK, or the mismatching metrics
python scripts/compare.py runs/tiny_flow/manifest.json runs/tiny_l2/manifest.json   # metrics and config differences
```

Changing a config field, or the dataset files, changes the config hash or file hashes. Manifests written before the current fields (`split_seed`, `grad_accum`, `flow_steps`, `sampling_alpha`, `dataset_weights`, `blind_ablation`) and before the `files` / `runtime` keys will not replay. Re-run them.

## Status checklist (spec build items 1 to 6)

Legend: [x] run and checked here, [~] implemented and partly checked, [ ] not done.

1. Data
   - [~] v3 loader with video frames and task text, per-embodiment normalisation (fit on train episodes only), padded 14-D actions with mask, episode-level train/val split. The split uses `split_seed` (default 0), so the training seed does not change the validation set. Checked by fixture tests, by a test that train and val windows come from disjoint episodes through `build_from_config`, and by an earlier 20-step run on both real datasets (not re-run; see Verification).
   - [ ] Real-data evaluation beyond that short run. `xarm_lift_medium` (optional third) not used.
2. Model
   - [x] Tiny offline backbone (`TinyVLM`) for tests and the smoke run.
   - [~] Flow-matching and L2 heads, copied and adapted from fastflow-wam (attribution in the header of `src/vla_ft_lab/models/heads.py`).
   - [~] Embodiment conditioning on/off (`embodiment_conditioning`). With it off, the model sees a single embodiment id, while metrics and the baseline still group by the true embodiment.
   - [~] Blind conditioning-off ablation (`blind_ablation: true`, requires conditioning off). It also gives every window the same task string and zeroes the state input. The image and `action_mask` still reveal the embodiment (the 6-D and 14-D masks differ, and the image comes from a different robot), so this is not a full blind ablation.
   - [ ] Other conditioning variants from the spec: naive padding, soft prompt. Not implemented.
   - [ ] Small open VLM (SmolVLM-class). `backbone: hf` raises `NotImplementedError`: the HF path needs its own processor tokens and has not been run.
3. Training
   - [x] Full fine-tune with frozen or unfrozen vision (`vision_frozen`).
   - [x] LoRA (`lora: true`): `apply_lora` wraps the tiny backbone's `proj` layer; only LoRA adapters and head/embodiment train. Checked by a test that requires LoRA parameters to exist and be the only trainable backbone parameters.
   - [x] Separate learning rates for vision parameters and the rest (`lr`, `lr_vision`).
   - [x] Checkpoint and resume. Batches and draws are pure functions of (seed, step). Test: 4 straight steps equal 2 steps, resume, 2 steps, exactly (`torch.equal`) on the stub. The per-step JSONL log is rewritten from the checkpointed loss list on each run, so a resume does not duplicate lines.
   - [~] Gradient accumulation (`grad_accum`): each optimizer step averages `grad_accum` micro-batches. Test checks the number of micro-batches drawn per step; it does not yet check gradient equality against `grad_accum=1`.
   - [~] Trainable-parameter percentage per run (in the manifest and in the smoke table). Peak memory: see Runs.
   - [~] AMP only on CUDA with `amp: true`. Not run: no CUDA here. Off on CPU and MPS.
   - [ ] MPS run. Not done.
   - [ ] Forgetting probe (fixed language or vision sanity metric before and after). Not implemented.
4. Runs
   - [x] Typed configs (pydantic, `extra="forbid"`). Configs: `configs/tiny_flow.yaml`, `configs/tiny_l2.yaml`.
   - [x] Manifest per run: seed, git commit and dirty flag (`null` while the repo has no commits), config hash, dataset hashes, package versions, device, deterministic flags, trainable-parameter counts, peak RSS, final metrics, checkpoint path, replay tolerance.
   - [x] Dataset identity: SHA-256 of `meta/info.json` and of every parquet file under `meta/episodes/` and `data/`. Dataset revision is not recorded beyond these hashes and `codebase_version`.
   - [x] Deterministic flags are written to the manifest. `run_experiment` restores the previous `torch.use_deterministic_algorithms` state in a `finally` block; a test checks this.
   - [x] `replay <manifest>`: re-runs from scratch, checks config hash, dataset file hashes and metrics within the stored tolerance (1e-5 on CPU, 1e-3 otherwise). Test: a tampered metric, a config edit, a changed info.json and a changed parquet file each fail the check. Replay of the stub run is checked in tests; the smoke script replays its own run.
   - [x] JSONL metrics log per run (`metrics.jsonl`, one `{"step", "loss"}` line per step).
   - [x] `compare <manifests...>` (`scripts/compare.py`): table of val RMSE, single-draw and oracle RMSE, baseline RMSE and trainable %, plus the config keys that differ.
   - [~] Peak memory: `peak_rss_mb` is the process-wide maximum RSS so far (`ru_maxrss`), not per run; runs in one process share it. CUDA allocated memory is recorded when CUDA is present (not run here).
5. Baselines
   - [x] Mean-action baseline (per-embodiment masked train mean), computed in every evaluation.
   - [x] L2 head (single draw).
   - [ ] Public small VLA (SmolVLA). Not attempted: no model card read, no feasibility check, nothing run.
6. Ablation grid (LoRA vs full, vision frozen vs not, conditioning, flow vs L2, mixture weights)
   - [ ] Not run. No grid configs. No 3-seed mean and standard deviation.
   - [~] Bootstrap CI helper (`bootstrap_ci`, percentile method, seeded). Not yet applied to any result.
   - [ ] Mixture runs (single-embodiment vs joint, cross-embodiment transfer). The sampler and weights exist; no runs.
   - [ ] `docs/EXPERIMENT_LOG.md` and the 1-seed pilot screen. Not written.

Done criteria: tests and smoke pass (see Verification). Ablation table: pending.

## Sampling

- Default (`sampling_alpha: 1.0`, `dataset_weights` unset): uniform over all training windows. A dataset's share is therefore proportional to its number of windows `N_i` (window count, not episode count).
- Otherwise: dataset `i` gets mass proportional to `N_i^alpha * w_i`, normalised over datasets, and that mass is split evenly over its `N_i` windows. `alpha = 0` gives equal mass per dataset; `w_i` are set in `dataset_weights` (one per dataset, positive).

## Metrics

- Val RMSE on normalised actions: `sqrt(sum(mask * err^2) / sum(mask * H))`, pooled over val samples. Padded dims never count.
- Flow head, with K = `flow_samples` draws (default 4) and `flow_steps` Euler steps per draw (default 16):
  - `val_rmse`: mean-of-K draws, the headline number.
  - `val_rmse_single_draw`: mean over the K draws of each draw's RMSE. This is what one sample from the policy costs.
  - `val_rmse_oracle_best_of_k`: per sample, the draw with the lowest error. It uses the target, so it is an upper bound on what a selector could achieve, not a deployable number. It is never above `val_rmse_single_draw`.
- L2 head: one draw, so all three are equal.
- Reported overall and per embodiment. Baseline: per-embodiment train mean action.
- Offline open-loop chunk error is not task success. No rollouts or simulator success are measured.

## Results

Ablation and baseline table. All cells pending: no real runs yet. Target: mean ± std over 3 seeds.

| Cell | Head | LoRA | Vision frozen | Conditioning | Val RMSE (mean ± std) | Baseline RMSE | Note |
|---|---|---|---|---|---|---|---|
| tiny, full, frozen, cond | flow | no | yes | yes | pending | pending | |
| tiny, full, unfrozen, cond | flow | no | no | yes | pending | pending | |
| tiny, LoRA, frozen, cond | flow | yes | yes | yes | pending | pending | |
| tiny, full, frozen, no cond | flow | no | yes | no | pending | pending | |
| tiny, full, frozen, blind | flow | no | yes | no (blind) | pending | pending | |
| tiny, full, frozen, cond, L2 | l2 | no | yes | yes | pending | pending | |
| SmolVLA public baseline | n/a | n/a | n/a | n/a | pending | pending | not attempted |

Hypotheses, not findings: none tested yet.

## Verification

Commands run from the repo root, with the shared `.venv` (editable install):

- `.venv/bin/python -m pytest -q`: see the output block below.
- `.venv/bin/python scripts/smoke.py`: see the table below. Fixture data for two embodiments (6-D and 14-D), 60 steps, flow head, K = 4. A plumbing check, not a result.

```
metric                                          value
train loss (first k / last k)                   1.7171 / 1.0548
val RMSE, flow mean-of-4                        0.5139
val RMSE, flow single draw (mean of 4)          1.0086
val RMSE, flow oracle best-of-4 (uses targets)  0.9215
mean-action baseline RMSE                       0.4893
val RMSE by embodiment (0=6-D, 1=14-D)          0: 0.5204, 1: 0.5111
trainable params (share of total)               173,136 of 178,224 (97.1%)
peak RSS of this process (MB)                   297
replay                                          reproduced within 1e-05
elapsed 6.9s
```

`.venv/bin/python -m pytest -q` last output: `106 passed in 28.05s`.

Not re-run after the changes: the 20-step real-data run described in earlier versions of this README (its numbers used the old metric name and are removed here), and any fresh-copy test run.

## Limits

- Offline open-loop error only.
- Only the tiny offline backbone has been trained. No real VLM has run.
- The conditioning-off ablation is confounded by the image and by the action mask. The blind option removes the task text and state cues only.
- Data licences from the local dataset READMEs: `svla_so101_pickplace` is apache-2.0, `aloha_sim_insertion_human` is mit. Confirm before publishing results.
- Determinism is checked on CPU only. MPS and CUDA are not bitwise deterministic, hence the looser tolerance.
- Datasets, weights and `runs/` are never committed (gitignored).

## Not implemented

From the spec, not done: forgetting probe; naive-padding and soft-prompt conditioning; the ablation grid and 3-seed runs; mixture runs; the 1-seed pilot screen and `docs/EXPERIMENT_LOG.md`; per-inference latency and memory; SmolVLA feasibility check and baseline; the HF backbone; MPS runs; PushT (closed-loop, optional); `xarm_lift_medium`; a gradient-equality test for accumulation.

## Layout

- `src/vla_ft_lab/runs/`: `config.py` (typed config, hash), `manifest.py`, `trainer.py` (loop, sampler, metrics, checkpoint, `build_from_config`), `replay.py`, `compare.py`, `stats.py` (bootstrap CI).
- `src/vla_ft_lab/data/`: episode split, normalisation, video decoding, fixture generator.
- `src/vla_ft_lab/models/`: TinyVLM backbone, LoRA, flow and L2 heads, policy.
- `scripts/`: `train.py`, `replay.py`, `compare.py`, `smoke.py`.
- `configs/`: YAML run configs.
- `tests/`: `test_runs_*.py`, `test_data_*.py`, `test_models_*.py`, plus `conftest.py` and `stubs.py` (offline stand-ins used by the run tests).
