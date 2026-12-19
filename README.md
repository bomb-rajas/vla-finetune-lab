# vla-finetune-lab

Reproducible pipeline for fine-tuning a small vision-language model with a flow-matching action head,
across embodiments with different action dimensions (6-D `svla_so101_pickplace`, 14-D `aloha_sim_insertion_human`).

Status: early. Training, manifests, replay, comparison and the offline tests exist. A 2x2 grid (conditioning x head, 3 seeds) has been run on both real datasets with the tiny backbone (see Results). The real pretrained VLM and the public VLA baseline have not been run.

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

Grid (4 cells x seeds, CPU, 2 threads per process, 4 processes). Configs in `configs/grid/`; output in `runs/grid/` (gitignored):

```bash
python scripts/run_grid.py configs/grid/*.yaml --seeds 0 --out runs/grid        # pilot
python scripts/run_grid.py configs/grid/*.yaml --seeds 1 2 --out runs/grid      # remaining seeds
python scripts/run_grid.py configs/grid/*.yaml --seeds 0 1 2 --report-only --out runs/grid   # tables only
```

Changing a config field, or the dataset files, changes the config hash or file hashes. Manifests written before the current fields (`split_seed`, `grad_accum`, `flow_steps`, `sampling_alpha`, `dataset_weights`, `blind_ablation`) and before the `files` / `runtime` keys will not replay. Re-run them.

## Status checklist (spec build items 1 to 6)

Legend: [x] run and checked here, [~] implemented and partly checked, [ ] not done.

1. Data
   - [~] v3 loader with video frames and task text, per-embodiment normalisation (fit on train episodes only), padded 14-D actions with mask, episode-level train/val split. The split uses `split_seed` (default 0), so the training seed does not change the validation set. Checked by fixture tests, by a test that train and val windows come from disjoint episodes through `build_from_config`, and by an earlier 20-step run on both real datasets (not re-run; see Verification).
   - [x] Real-data runs: the grid (400 steps, 3 seeds) on both datasets, 64 px, horizon 8. `xarm_lift_medium`, `pusht` and `koch` not used.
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
   - [~] MPS: first attempt crashed in `evaluate` (float64 on MPS). Patched by moving the per-draw sum to CPU, but not re-verified on MPS: the 50-step MPS run was killed at about 2 min, while CPU took 54 s including eval. All grid runs are CPU. See `docs/EXPERIMENT_LOG.md`.
   - [ ] Forgetting probe (fixed language or vision sanity metric before and after). Not implemented.
4. Runs
   - [x] Typed configs (pydantic, `extra="forbid"`). Configs: `configs/tiny_flow.yaml`, `configs/tiny_l2.yaml`.
   - [x] Manifest per run: seed, git commit and dirty flag (`null` while the repo has no commits), config hash, dataset hashes, package versions, device, deterministic flags, trainable-parameter counts, peak RSS, final metrics, checkpoint path, replay tolerance.
   - [x] Dataset identity: SHA-256 of `meta/info.json` and of every parquet file under `meta/episodes/` and `data/`. Dataset revision is not recorded beyond these hashes and `codebase_version`.
   - [x] Deterministic flags are written to the manifest. `run_experiment` restores the previous `torch.use_deterministic_algorithms` state in a `finally` block; a test checks this.
   - [x] `replay <manifest>`: re-runs from scratch, checks config hash, dataset file hashes and metrics within the stored tolerance (1e-5 on CPU, 1e-3 otherwise). Test: a tampered metric, a config edit, a changed info.json and a changed parquet file each fail the check. Replay of the stub run is checked in tests; the smoke script replays its own run.
   - [x] JSONL metrics log per run (`metrics.jsonl`, one `{"step", "loss"}` line per step).
   - [x] `compare <manifests...>` (`scripts/compare.py`): table of val RMSE, single-draw and oracle RMSE, baseline RMSE and trainable %, plus the config keys that differ.
   - [x] `scripts/run_grid.py`: runs the configs over seeds (skips runs whose manifest exists), prints the `compare` table and an aggregate table (mean ± std, bootstrap CI, per-embodiment RMSE, baseline, oracle labelled, seeds beating baseline, paired main effects).
   - [~] Peak memory: `peak_rss_mb` is the process-wide maximum RSS so far (`ru_maxrss`), not per run; runs in one process share it. CUDA allocated memory is recorded when CUDA is present (not run here).
5. Baselines
   - [x] Mean-action baseline (per-embodiment masked train mean), computed in every evaluation.
   - [x] L2 head (single draw).
   - [ ] Public small VLA (SmolVLA). Not attempted: no model card read, no feasibility check, nothing run.
6. Ablation grid (LoRA vs full, vision frozen vs not, conditioning, flow vs L2, mixture weights)
   - [ ] Not run. No grid configs. No 3-seed mean and standard deviation.
   - [x] Grid: 2x2 (conditioning on/off x flow/L2), 1-seed pilot, then seeds 1 and 2 (3 seeds per cell). Run and reported below.
   - [x] Bootstrap CI (`bootstrap_ci`, percentile, seeded) applied to the seed means and to paired main effects.
   - [ ] Mixture runs (single-embodiment vs joint, cross-embodiment transfer). The sampler and weights exist; no runs.
   - [x] `docs/EXPERIMENT_LOG.md`: pilot rationale and result, then the 3-seed result.
   - [ ] Follow-up hypothesis run (state zeroed, embodiment kept). Not run; see Limits.

Done criteria: tests and smoke pass (see Verification). Grid table: measured below. The LoRA, vision-unfrozen, naive-padding, soft-prompt and mixture cells of the spec are not run.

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

Measured here with `scripts/run_grid.py`, 3 seeds (0, 1, 2), 400 optimizer steps, batch 8, horizon 8, 64 px frames, CPU.

Backbone: `TinyVLM`, a randomly initialised two-layer conv image encoder with frozen vision (`vision_frozen: true`) and a byte-embedding task encoder. It is **not** a pretrained VLM, so these numbers say nothing about SmolVLA-class models.

Data: one shared model trained on `svla_so101_pickplace` (6-D, 50 episodes, 11,939 frames) and `aloha_sim_insertion_human` (14-D, 50 episodes, 25,000 frames). Episode split 80/20 with `split_seed` 0: svla 40 train / 10 val episodes (9,480 / 2,109 windows), aloha 40 / 10 (19,720 / 4,930 windows). Sampling is uniform over windows, so aloha gets about two thirds of the training batches.

Metric: val RMSE on normalised actions, held-out episodes, offline open-loop. Flow = mean of 4 draws (16 Euler steps each). CI = 95% percentile bootstrap over the 3 seed values. At n = 3 this CI equals the range of the three seed values and understates uncertainty.

| cell | head | conditioning | val RMSE mean ± std | 95% bootstrap CI | flow single draw | oracle best-of-4 (uses targets, not deployable) | mean-action baseline | 6-D svla | 14-D aloha | seeds beating baseline |
|---|---|---|---|---|---|---|---|---|---|---|
| emb_l2 | L2 | learned embedding | 0.3092 ± 0.0021 | [0.3069, 0.3107] | - | - | 1.0015 | 0.4297 ± 0.0232 | 0.2814 ± 0.0076 | 3/3 |
| emb_flow | flow | learned embedding | 0.5899 ± 0.0069 | [0.5820, 0.5948] | 0.9343 ± 0.0069 | 0.8416 ± 0.0056 | 1.0015 | 0.6190 ± 0.0313 | 0.5843 ± 0.0084 | 3/3 |
| off_l2 | L2 | off (blind ablation) | 1.0032 ± 0.0015 | [1.0019, 1.0048] | - | - | 1.0015 | 0.9727 ± 0.0048 | 1.0086 ± 0.0012 | 0/3 |
| off_flow | flow | off (blind ablation) | 1.1979 ± 0.0162 | [1.1794, 1.2093] | 1.6110 ± 0.0288 | 1.2920 ± 0.0168 | 1.0015 | 1.1693 ± 0.0302 | 1.2030 ± 0.0137 | 0/3 |

Per-embodiment mean-action baseline: 6-D svla 0.9716, 14-D aloha 1.0069. Per-embodiment columns are means ± std over seeds.

Main effects, paired by seed (bootstrap CI over the 3 per-seed values):
- Conditioning (learned embedding minus off): -0.6510, CI [-0.6590, -0.6394]. This is the larger factor.
- Head (flow minus L2): +0.2377, CI [+0.2294, +0.2446]. L2 is better in all 3 seeds.

What the table says:
- Both learned-embedding cells beat the mean-action baseline in all 3 seeds. Both off cells do not: off_l2 is level with the baseline (1.0032 vs 1.0015), off_flow is worse.
- Flow loses to L2 in every seed. Flow mean-of-4 is about 0.28 RMSE worse than L2 here. Single-draw flow error is about 0.93, so most of the flow gap is sampling variance across draws, not the mean prediction. Likely cause (hypothesis, not tested): flow is undertrained at 400 steps. Its training loss was still falling in the last 100 steps (block means 1.08 then 0.98 for emb_flow_s0; 1.08 then 0.99 for emb_flow_s1), while the L2 loss was nearly flat. The flow loss is a different objective, so only its trend is comparable, not its value. More steps, more draws or a tuned learning rate were not tried.
- Hypothesis, not tested: the conditioning gain comes mainly from the state input, not from the embodiment embedding. The off cell removes three things at once (embodiment id collapsed to 0, shared task string, zeroed state), so the main effect cannot be assigned to the embedding alone.

Pilot (seed 0 only, same configs; reused as seed 0 above): see `docs/EXPERIMENT_LOG.md`.

## Verification

Commands run from the repo root, with the shared `.venv` (editable install):

- `.venv/bin/python -m pytest -q`: `109 passed in 17.14s` (the 106 earlier tests plus 3 for the grid aggregation).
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

Grid replay (one manifest, re-run from scratch in a temp dir, CPU, `OMP_NUM_THREADS=2` to match the grid):

```
$ OMP_NUM_THREADS=2 .venv/bin/python scripts/replay.py runs/grid/emb_flow_s0/manifest.json
REPLAY OK
real 1:27.56
```

The smoke table above was re-run after the MPS float64 fix (`scripts/smoke.py`, output identical to the earlier block except peak RSS 309 MB and elapsed 6.5 s).

The grid commands and their outputs are in `docs/EXPERIMENT_LOG.md`. Grid run logs: `runs/grid/<cell>_s<seed>/train.log`.

Not re-run: the 20-step real-data run from earlier versions (removed here), and any fresh-clone test run.

## Limits

- Offline open-loop error only. No rollouts, no simulator success.
- Only the tiny offline backbone has been trained. It is a random-init conv encoder with frozen vision, not a pretrained VLM. No real VLM has run.
- The conditioning-off cell is not a clean "no embodiment" ablation. It removes the embodiment id (collapsed to 0), the task text (shared string) and the state (zeroed) together. The image and the action mask still reveal the embodiment. The 0.65 conditioning effect therefore cannot be assigned to the embedding alone; the state input is the likely main contributor (hypothesis, untested).
- Three seeds: at n = 3 the bootstrap CI equals the range of the three seed values and understates uncertainty. Seed 0 is the pilot run, reused in the grid (same config).
- Aloha gets about two thirds of the training windows under uniform sampling, so the joint model is weighted toward 14-D.
- Data licences from the local dataset READMEs: `svla_so101_pickplace` is apache-2.0, `aloha_sim_insertion_human` is mit. Confirm before publishing results.
- Determinism is checked on CPU only. MPS and CUDA are not bitwise deterministic, hence the looser tolerance.
- Datasets, weights and `runs/` are never committed (gitignored).

## Not implemented

From the spec, not done: forgetting probe; naive-padding and soft-prompt conditioning; LoRA, vision-unfrozen and mixture-weight cells of the grid; the state-only follow-up test; per-inference latency and memory; SmolVLA feasibility check and baseline; the HF backbone; MPS grid runs; PushT (closed-loop, optional); `xarm_lift_medium`; a gradient-equality test for accumulation.

## Layout

- `src/vla_ft_lab/runs/`: `config.py` (typed config, hash), `manifest.py`, `trainer.py` (loop, sampler, metrics, checkpoint, `build_from_config`), `replay.py`, `compare.py`, `stats.py` (bootstrap CI).
- `src/vla_ft_lab/data/`: episode split, normalisation, video decoding, fixture generator.
- `src/vla_ft_lab/models/`: TinyVLM backbone, LoRA, flow and L2 heads, policy.
- `scripts/`: `train.py`, `replay.py`, `compare.py`, `smoke.py`, `run_grid.py`.
- `docs/EXPERIMENT_LOG.md`: pilot rationale, pilot and 3-seed results.
- `configs/`: YAML run configs; `configs/grid/` holds the 4 grid cells (`emb_*`, `off_*`).
- `tests/`: `test_runs_*.py`, `test_data_*.py`, `test_models_*.py`, plus `conftest.py` and `stubs.py` (offline stand-ins used by the run tests).
