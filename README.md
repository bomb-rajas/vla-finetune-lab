# vla-finetune-lab

Reproducible pipeline for fine-tuning a small vision-language model with a flow-matching action head,
across embodiments with different action dimensions (6-D `svla_so101_pickplace`, 14-D `aloha_sim_insertion_human`).

Status: early. Training, manifests, replay, comparison and the offline tests exist. A 2x2 grid (conditioning x head, 3 seeds) has been run on both real datasets with the tiny backbone (see Results). The HF backbone (SmolVLM-256M-Instruct) has a 3-cell x 3-seed real-weights ablation grid (head-only, LoRA, full text decoder; see Real-VLM ablation grid). The vision-unfrozen cell and the public VLA baseline have not been run.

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
   - [~] SmolVLM-256M-Instruct (`backbone: hf`, pinned revision `d039ab0d`, Idefics3 inner model without `lm_head`). Feature = masked mean of `last_hidden_state`. Frames are resized to `image_size` (512) and normalised with the processor's mean/std; the processor expands `<image>` to 64 tokens (checked). Tested offline on a random-weight tiny Idefics3 (`tests/test_models_hf.py`, `tests/test_runs_hf.py`). Real weights: used in the Real-VLM ablation grid (see below), plus a forward+backward timing probe.
3. Training
   - [x] Full fine-tune with frozen or unfrozen vision (`vision_frozen`).
   - [x] LoRA (`lora: true`): `apply_lora` wraps the tiny backbone's `proj` layer, or for hf the `q_proj`/`v_proj` of `text_model` only (`lora_targets`, `lora_r`, `lora_alpha`). LoRA params follow `vision_frozen` if their name contains `vision`, so vision adapters stay frozen. Tests: `test_models_policy.py`, `test_models_hf.py`.
   - [x] Separate learning rates for vision parameters and the rest (`lr`, `lr_vision`).
   - [x] Checkpoint and resume. Batches and draws are pure functions of (seed, step). Test: 4 straight steps equal 2 steps, resume, 2 steps, exactly (`torch.equal`) on the stub. The per-step JSONL log is rewritten from the checkpointed loss list on each run, so a resume does not duplicate lines.
   - [~] Gradient accumulation (`grad_accum`): each optimizer step averages `grad_accum` micro-batches. Test checks the number of micro-batches drawn per step; it does not yet check gradient equality against `grad_accum=1`.
   - [~] Trainable-parameter percentage per run (in the manifest and in the smoke table). Peak memory: see Runs. The HF cells report it the same way (`runtime.model`).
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
   - [x] Real-VLM grid: head-only, LoRA, full text decoder, 3 seeds each, 300 steps. Run and reported in Real-VLM ablation grid. Vision-unfrozen cell has a config but was not run.
   - [x] Tiny-backbone grid: 2x2 (conditioning on/off x flow/L2), 1-seed pilot, then seeds 1 and 2 (3 seeds per cell). Run and reported below.
   - [x] Bootstrap CI (`bootstrap_ci`, percentile, seeded) applied to the seed means and to paired main effects.
   - [ ] Mixture runs (single-embodiment vs joint, cross-embodiment transfer). The sampler and weights exist; no runs.
   - [x] `docs/EXPERIMENT_LOG.md`: pilot rationale and result, then the 3-seed result.
   - [ ] Follow-up hypothesis run (state zeroed, embodiment kept). Not run; see Limits.

Done criteria: tests and smoke pass (see Verification). Grid tables: measured below. The vision-unfrozen, naive-padding, soft-prompt and mixture cells of the spec are not run. LoRA and the full text decoder are run on the real VLM only.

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

- `PYTHONPATH=src .venv/bin/python -m pytest -q`: `139 passed in 8.82s`.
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
- The tiny offline backbone is a random-init conv encoder with frozen vision, not a pretrained VLM. The real-VLM grid (SmolVLM-256M-Instruct, 9 runs) uses 300 steps, 64-px frames upsampled to 512, and a 512-window val subset; see Real-VLM ablation grid for its own caveats.
- The conditioning-off cell is not a clean "no embodiment" ablation. It removes the embodiment id (collapsed to 0), the task text (shared string) and the state (zeroed) together. The image and the action mask still reveal the embodiment. The 0.65 conditioning effect therefore cannot be assigned to the embedding alone; the state input is the likely main contributor (hypothesis, untested).
- Three seeds: at n = 3 the bootstrap CI equals the range of the three seed values and understates uncertainty. Seed 0 is the pilot run, reused in the grid (same config).
- Aloha gets about two thirds of the training windows under uniform sampling, so the joint model is weighted toward 14-D.
- Data licences from the local dataset READMEs: `svla_so101_pickplace` is apache-2.0, `aloha_sim_insertion_human` is mit. Confirm before publishing results.
- Determinism is checked on CPU only. MPS and CUDA are not bitwise deterministic, hence the looser tolerance.
- Datasets, weights and `runs/` are never committed (gitignored).

## HF backbone (SmolVLM-256M-Instruct)

Install the extra first: `pip install -e '.[dev,vlm]'` (the weights, about 0.5 GB, download from the Hugging Face Hub on first use).

Ablation cells, each a config in `configs/hf/` (datasets: `svla_so101_pickplace`):

| cell | config | what trains (besides head and embodiment) |
|---|---|---|
| (a) head-only | `head_only.yaml` | nothing in the backbone |
| (b) lora | `lora.yaml` | LoRA r=8, alpha=16 on text `q_proj`/`v_proj`; vision and connector frozen |
| (c) full text | `full.yaml` | full fine-tune of the text decoder; vision and connector frozen |
| (d) vision unfrozen, optional, not run | `vision_unfrozen.yaml` | vision encoder and connector (at `lr_vision`); text frozen |

Full fine-tune of all ~228M params is skipped: AdamW state would need about 4 GB on an 8 GB machine. Cell (c) trains only the text decoder for that reason.

Feature cache (`feature_cache: true`, needs `vision_frozen: true`): the post-connector features of each frame are kept in memory, keyed by `dataset root | episode | frame`, and passed to the Idefics3 forward as `mm_encoder_outputs`, so SigLIP and the connector run once per frame. Cached and uncached outputs agree within 1e-5 (`tests/test_models_hf.py`). The cache is a plain dict and is not written to disk or bounded: 64 x 576 fp32 is 147 KB per frame, so a full pass over both datasets (about 29k windows) would hold about 4 GB. Fine for the few thousand frames a 100-400 step run samples; not a plan for a full epoch.

Timing probe (`scripts/hf_probe.py`, real weights from the local cache with `local_files_only`, `HF_HUB_OFFLINE=1`, lora cell, batch 4, forward+backward, no optimizer step, 5 steps each):

- Loaded in 4.6 s (warm cache; 25.1 s on the first load). feat_dim 576, 64 image tokens per frame. LoRA cell in the probe config: 810,016 trainable of 228,909,664 params (0.354%); the grid LoRA cell trains 752,656 of 228,852,304 (0.33%) because the probe config used horizon 16 and a different head width.
- CPU: steps 4.37, 4.40, 4.02, 4.11, 3.82 s; mean 4.14 s/step including the first step; 1,415 MB peak RSS (process max so far).
- MPS: steps 2.35, 1.19, 1.15, 1.32, 1.74 s; mean 1.55 s/step including the first step; 1,579 MB driver-allocated at the end (current, not peak).
- CPU with feature cache: steps 5.48, 1.33, 1.44, 1.13, 1.47 s. Step 1 fills the cache (vision runs); steps 2-5 are cache hits. Mean of steps 2-5 is 1.34 s vs 4.09 s uncached (same steps, no cache).

Not measured: the vision-encoder share of an uncached step (a single ad hoc call gave 6.0 s, then 17.7 s on the repeat, so it is too noisy to quote); MPS with the cache; peak memory on MPS (only the current driver allocation is printed).

## Real-VLM ablation grid (SmolVLM-256M-Instruct)

Cells are defined in the HF backbone table above. Measured: 3 cells x 3 seeds (0, 1, 2), CPU, manifests in `runs/hf/<cell>_s<seed>/manifest.json`.

Shared settings (from the manifests): 300 optimizer steps, batch 8, `lr` 1e-3, `horizon` 8, flow head with K = 4 draws and 16 Euler steps per draw, `val_max_windows` 512, `split_seed` 0, datasets `svla_so101_pickplace` (6-D) and `aloha_sim_insertion_human` (14-D). Frames are decoded at 64 px and upsampled to `image_size` 512 by the backbone.

| cell | trainable params (of total) | val RMSE seed 0 / 1 / 2 | val RMSE mean ± sd | 6-D svla mean ± sd | 14-D aloha mean ± sd | flow single draw, mean | oracle best-of-4, mean (uses targets) |
|---|---|---|---|---|---|---|---|
| (a) head-only | 291,856 (0.13%) of 228,391,504 | 0.7700 / 0.7903 / 0.7631 | 0.7745 ± 0.0141 | 0.7810 ± 0.0218 | 0.7732 ± 0.0138 | 1.1850 | 1.0710 |
| (b) lora | 752,656 (0.33%) of 228,852,304 | 0.7121 / 0.7426 / 0.7342 | 0.7296 ± 0.0158 | 0.7266 ± 0.0274 | 0.7301 ± 0.0159 | 1.1381 | 1.0278 |
| (c) full text | 134,880,592 (59.06%) of 228,391,504 | 0.7150 / 0.7333 / 0.7496 | 0.7327 ± 0.0173 | 0.7343 ± 0.0080 | 0.7323 ± 0.0192 | 1.1420 | 1.0197 |

Mean-action baseline (per-embodiment train mean): 1.0002 in every run (6-D 0.9708, 14-D 1.0055). sd is the sample standard deviation over the 3 seeds.

Train loss (flow objective, mean over seeds; first and last 60 steps, `len(losses) // 5`): head-only 1.6476 to 1.2053; lora 1.6314 to 1.1560; full 1.6871 to 1.1462. The loss is the same objective in all three cells, so the trend is comparable across them.

What the numbers say:
- LoRA is below head-only in 3 of 3 seeds, by 0.0579, 0.0477 and 0.0289 (mean gap 0.0449, about 3 seed sd).
- LoRA vs full text decoder is a tie: mean gap 0.0031 in LoRA's favour, LoRA lower in 2 of 3 seeds (seed 1 goes the other way by 0.0093). The gap is within one sd.
- Every run beats the mean-action baseline on the headline metric (0.7121 to 0.7903 vs 1.0002).
- The headline is the mean of 4 flow draws. A single draw costs 1.14 to 1.19 RMSE, which is above the 1.0002 baseline in every cell. The oracle best-of-4 (1.02 to 1.07, uses targets) is also above the baseline. So the headline number is the average of the draws, not what one policy sample costs.
- Peak process RSS as recorded: head-only 1,666 to 1,961 MB, LoRA 2,156 to 2,356 MB, full 3,370 to 3,518 MB.

What the seed controls (from `src/vla_ft_lab/runs/trainer.py`): `seed` sets `torch.manual_seed`, the model init (head, embodiment embedding, LoRA adapters), the batch order and the flow noise draws (`step_seed(seed, step)`). `split_seed` is fixed at 0 in all cells, so the episode split, the normalisation stats and the 512 val windows are identical across seeds. The sd is therefore training-run noise at one fixed data split. It does not include variation across data splits, and at n = 3 it is a rough estimate.

Caveats:
- The tiny random-init backbone from the first grid scores better (emb_l2 0.309, emb_flow 0.590) than every pretrained SmolVLM cell (0.73 to 0.77). The pooled 576-d SmolVLM feature (64x64 frames upsampled to 512) probably carries little visual information here, so the LoRA vs head-only gap sits inside a poorly performing regime. The cells are not a claim that the pretrained VLM helps.
- All cells use lr 1e-3 with no warmup or schedule, including full fine-tuning of 135M decoder parameters. The LoRA vs full tie is at one untuned learning rate. No learning-rate sweep was run.
- Cell naming: "frozen-encoder" here (`head_only`) freezes the whole backbone (vision, connector and LLM); "full" fine-tunes the text decoder only with vision and connector frozen. The cell that unfreezes vision was not run. The flow head is ported from the author's `fastflow-wam` repo (`heads.py`), not newly invented.
- Only one baseline exists on the real VLM: the train-mean action. No L2-head cell and no SmolVLA run.
- 300 steps only. The flow head may be undertrained; the tiny-backbone grid found flow behind L2, but no L2 cell was run on the real VLM.
- The val set is a 512-window evenly strided subset of the held-out episodes, not all val windows.
- Offline open-loop chunk error only. No rollouts or simulator success.
- The manifests record git commit `6cf043e` with `dirty: true`. The HF code and `configs/hf/` were uncommitted when these runs were made, so they are not reproducible from that commit alone. Replay of `runs/hf/head_only_s0/manifest.json` (`OMP_NUM_THREADS=6 PYTHONPATH=src .venv/bin/python scripts/replay.py runs/hf/head_only_s0/manifest.json`, about 40 min, CPU) printed `REPLAY OK`; the other eight manifests were not replayed, and the thread count is not recorded in the manifests.
- Not run: the vision-unfrozen cell (`configs/hf/vision_unfrozen.yaml`), the forgetting probe, SmolVLA baseline (see `docs/SMOLVLA_FEASIBILITY.md`), and any L2-head cell on the real VLM.

Replay or re-run command (CPU, one job at a time, 6 threads per process):

```bash
PYTHONPATH=src .venv/bin/python scripts/run_grid.py configs/hf/head_only.yaml configs/hf/lora.yaml configs/hf/full.yaml --seeds 0 1 2 --out runs/hf --jobs 1 --threads 6
```

Runtime on an 8 GB M1 CPU, from file timestamps (`config.yaml` created to `manifest.json` written, sequential runs): head-only 21 to 46 min per run, LoRA 26 to 36 min, full 36 to 42 min; all nine runs took about 5 h 9 min end to end. Checkpoints: head-only and LoRA about 0.9 GB each, full about 1.9 GB each, about 11 GB for `runs/hf/`. `runs/` is gitignored, so nothing here is committed.

## Not implemented

From the spec, not done: forgetting probe; naive-padding and soft-prompt conditioning; the vision-unfrozen and mixture-weight cells of the grid (the vision-unfrozen config exists, not run); the state-only follow-up test; per-inference latency and memory; SmolVLA feasibility check and baseline; MPS grid runs; PushT (closed-loop, optional); `xarm_lift_medium`; a gradient-equality test for accumulation.

## Layout

- `src/vla_ft_lab/runs/`: `config.py` (typed config, hash), `manifest.py`, `trainer.py` (loop, sampler, metrics, checkpoint, `build_from_config`), `replay.py`, `compare.py`, `stats.py` (bootstrap CI).
- `src/vla_ft_lab/data/`: episode split, normalisation, video decoding, fixture generator.
- `src/vla_ft_lab/models/`: TinyVLM and HF (SmolVLM) backbones, LoRA, flow and L2 heads, policy.
- `scripts/`: `train.py`, `replay.py`, `compare.py`, `smoke.py`, `run_grid.py`, `hf_probe.py` (real-weights timing, not a test).
- `docs/EXPERIMENT_LOG.md`: pilot rationale, pilot and 3-seed results.
- `configs/`: YAML run configs; `configs/grid/` holds the 4 tiny-backbone grid cells (`emb_*`, `off_*`); `configs/hf/` holds the 4 real-VLM cells.
- `tests/`: `test_runs_*.py`, `test_data_*.py`, `test_models_*.py`, plus `conftest.py` and `stubs.py` (offline stand-ins used by the run tests).
