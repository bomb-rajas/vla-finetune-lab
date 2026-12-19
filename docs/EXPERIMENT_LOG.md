# Experiment log

Machine: Apple M1 MacBook Air, 8 cores, 8 GB (sysctl). All grid runs on CPU (see Device below).

## Device

- Timing, 50 steps of the `emb_flow` cell (2 threads, includes eval): CPU 54 s total wall. MPS: first attempt crashed in `evaluate` (`float64` not supported on MPS; patched in `src/vla_ft_lab/runs/trainer.py` by moving the per-draw sum to CPU before the float64 cast; NOT re-verified on MPS. The second attempt (MPS, 50 steps) was killed at about 2 min, still running.
- Decision: CPU for all grid runs. Observed: CPU 54 s for 50 steps including eval, MPS over 120 s. Hypothesis, not measured: the tiny model at batch 8 is launch-bound on MPS. CPU also keeps the deterministic flags and the 1e-5 replay tolerance.

## Pilot screen (1 seed)

Config: `configs/grid/{emb,off}_{flow,l2}.yaml`, seed 0, horizon 8, 64 px, 400 steps, batch 8, datasets `svla_so101_pickplace` (6-D) + `aloha_sim_insertion_human` (14-D), 4 processes with 2 threads each.

Step count: 100-step timing at 2 threads gave flow 41.6 s and L2 15.9 s wall (both including eval). 400 steps was chosen to leave room in the ~20 min budget. The grid then took about 6.3 min (pilot 2:19 plus seeds 1 and 2 at 4:00), so the step count was conservative.

Why these four cells and no others: the grid requested in the brief is conditioning {off (blind ablation), learned embedding} x head {flow, l2}. The other axes (LoRA, vision frozen/unfrozen, naive padding, soft prompt, mixture weights) are not implemented or not run in this slice, so they were not screened. With four cells there is nothing to drop; the pilot only checks that the cells train, differ, and whether they beat the mean-action baseline before the 3-seed commitment.

Pilot result (seed 0, val RMSE on normalised actions, lower is better; baseline = per-embodiment train mean action):

| cell | val RMSE (flow: mean of 4 draws) | flow single draw | flow oracle best-of-4 (uses targets) | baseline |
|---|---|---|---|---|
| emb_flow | 0.5948 | 0.9356 | 0.8430 | 1.0015 |
| emb_l2 | 0.3102 | - | - | 1.0015 |
| off_flow | 1.2093 | 1.6314 | 1.3042 | 1.0015 |
| off_l2 | 1.0048 | - | - | 1.0015 |

Reading (n = 1, so hypotheses only): learned embedding beats the baseline for both heads; blind (off) does not beat the baseline for either head; in this pilot L2 beats flow, and flow mean-of-4 is far below its single-draw error, so the flow head is high-variance per draw.

Decision: run seeds 1 and 2 for all four cells, same config. Seed-0 runs are not repeated (identical config), so each cell has 3 seeds (0, 1, 2).

## Full 3-seed grid

Command: `python scripts/run_grid.py configs/grid/*.yaml --seeds 1 2 --out runs/grid` (seed 0 from the pilot command `--seeds 0`). Report with `--report-only --seeds 0 1 2`.

Run outputs: `runs/grid/` (gitignored). Pilot wave: 4 runs, 4 concurrent, 2 min 19 s wall. Seeds 1 and 2: 8 runs, 4 concurrent, 4 min 00 s wall.

### Result (3 seeds, 400 steps, val RMSE on normalised actions, held-out episodes)

Source: `python scripts/run_grid.py configs/grid/*.yaml --seeds 0 1 2 --report-only --out runs/grid`.

| cell | val RMSE mean ± std | 95% bootstrap CI | flow single draw | oracle best-of-4 (uses targets) | mean-action baseline | 6-D svla | 14-D aloha | seeds beating baseline |
|---|---|---|---|---|---|---|---|---|
| emb_l2 | 0.3092 ± 0.0021 | [0.3069, 0.3107] | - | - | 1.0015 | 0.4297 ± 0.0232 | 0.2814 ± 0.0076 | 3/3 |
| emb_flow | 0.5899 ± 0.0069 | [0.5820, 0.5948] | 0.9343 ± 0.0069 | 0.8416 ± 0.0056 | 1.0015 | 0.6190 ± 0.0313 | 0.5843 ± 0.0084 | 3/3 |
| off_l2 | 1.0032 ± 0.0015 | [1.0019, 1.0048] | - | - | 1.0015 | 0.9727 ± 0.0048 | 1.0086 ± 0.0012 | 0/3 |
| off_flow | 1.1979 ± 0.0162 | [1.1794, 1.2093] | 1.6110 ± 0.0288 | 1.2920 ± 0.0168 | 1.0015 | 1.1693 ± 0.0302 | 1.2030 ± 0.0137 | 0/3 |

Per-embodiment baseline (mean action): 6-D svla 0.9716, 14-D aloha 1.0069.

Main effects (paired by seed, 3 seeds; bootstrap CI over the 3 per-seed values):
- conditioning, embedding minus off: -0.6510, CI [-0.6590, -0.6394]. Larger in magnitude than the head effect.
- head, flow minus l2: +0.2377, CI [+0.2294, +0.2446]. L2 is better in all 3 seeds.

Interpretation (measured here, not a claim beyond this grid):
- L2 beats flow in every seed. Flow mean-of-4 is worse than L2 by about 0.28 RMSE; flow single draw is about 0.93, so flow sampling variance is the large part of its error.
- The off cells do not beat the mean-action baseline (off_l2 1.0032 vs 1.0015, off_flow 1.1979 is worse). Embedding L2 and embedding flow both beat the baseline in all 3 seeds.
- Confound (not resolved): the "off" cell removes three things at once: the embodiment id (collapsed to 0), the task text (shared string), and the state input (zeroed). The learned-embedding cell keeps all three. The 0.65 gap therefore cannot be attributed to the embedding alone. The state vector is the most likely large contributor (it is in the same units as the normalised action), but this was not tested. A follow-up with only the state zeroed was not run (it needs a new config field, which would change every stored config hash and break replay of the grid manifests).
- Oracle best-of-K is an upper bound that uses the target; it is not a deployable predictor.
- CI: at n = 3 the percentile bootstrap CI equals the range of the three seed values and understates uncertainty.
- Likely cause of flow losing to L2 (hypothesis, not tested): flow undertrained at 400 steps. Its loss block means over steps 301-400 still fell (emb_flow_s0 1.08 to 0.98; emb_flow_s1 1.08 to 0.99), while L2 was nearly flat (emb_l2_s0 0.105 to 0.085). The two losses are different objectives, so only the trend is comparable.
- Open-loop offline error only; no rollouts.

## 2026-12-20: real-VLM ablation grid (SmolVLM-256M-Instruct)

Machine: same M1 8 GB, CPU only. Runs ran one after another (not concurrently) in the order head-only, lora, full for each seed, from 2026-12-20 00:00 to 05:08 local (from file timestamps).

Command (as run for this entry; the manifests do not record the thread count, so `--threads 6` is the intended value, not checked against logs):

```
PYTHONPATH=src .venv/bin/python scripts/run_grid.py configs/hf/head_only.yaml configs/hf/lora.yaml configs/hf/full.yaml --seeds 0 1 2 --out runs/hf --jobs 1 --threads 6
```

Configs: `configs/hf/head_only.yaml`, `configs/hf/lora.yaml`, `configs/hf/full.yaml` (vision-unfrozen config `configs/hf/vision_unfrozen.yaml` exists, NOT run). Model `HuggingFaceTB/SmolVLM-256M-Instruct`, revision `d039ab0d4b9311b617e8ffec1d06c8464364aeb3`. Git commit `6cf043ecee0bd96a506dfcd78c27fc115a5930f4`, `dirty: true` (HF code and `configs/hf/` uncommitted at run time).

Settings: 300 steps, batch 8, lr 1e-3, lr_vision 1e-4 (unused, vision frozen), horizon 8, flow head K=4 draws x 16 Euler steps, image_size 512, val_max_windows 512 (evenly strided), split_seed 0, seeds 0/1/2, CPU, datasets svla_so101_pickplace (6-D, embodiment id 0) and aloha_sim_insertion_human (14-D, id 1).

Cell definitions: (a) head-only: whole backbone frozen, only flow head and embodiment embedding train. (b) lora: LoRA r=8 alpha=16 on text q_proj/v_proj, vision and connector frozen. (c) full text: full fine-tune of the text decoder, vision and connector frozen (all ~256M params skipped: AdamW state ~4 GB on 8 GB).

Results (val RMSE on normalised actions, pooled over both embodiments; sd = sample sd over 3 seeds):

| cell | config hash (seed 0 / 1 / 2, first 12 hex) | trainable params (share of total) | val RMSE s0 / s1 / s2 | mean ± sd | 6-D mean ± sd | 14-D mean ± sd | train loss first-60 to last-60 (mean) | peak RSS MB (s0 / s1 / s2) |
|---|---|---|---|---|---|---|---|---|
| head_only | 2fc4318be341 / 2959af8cd483 / 305daee1fc2e | 291,856 (0.13% of 228,391,504) | 0.7700 / 0.7903 / 0.7631 | 0.7745 ± 0.0141 | 0.7810 ± 0.0218 | 0.7732 ± 0.0138 | 1.6476 to 1.2053 | 1961 / 1856 / 1666 |
| lora | 7ab85cc92086 / 321519654e3d / c678a7b24378 | 752,656 (0.33% of 228,852,304) | 0.7121 / 0.7426 / 0.7342 | 0.7296 ± 0.0158 | 0.7266 ± 0.0274 | 0.7301 ± 0.0159 | 1.6314 to 1.1560 | 2356 / 2156 / 2312 |
| full | 9236f402dc07 / 39d17e27b583 / 803761a8f0d8 | 134,880,592 (59.06% of 228,391,504) | 0.7150 / 0.7333 / 0.7496 | 0.7327 ± 0.0173 | 0.7343 ± 0.0080 | 0.7323 ± 0.0192 | 1.6871 to 1.1462 | 3518 / 3370 / 3394 |

Other recorded metrics (mean over seeds): mean-action baseline 1.0002 in every run (6-D 0.9708, 14-D 1.0055). Flow single draw: head-only 1.1850, lora 1.1381, full 1.1420. Oracle best-of-4 (uses targets): head-only 1.0710, lora 1.0278, full 1.0197. Single draw and oracle are above the 1.0002 baseline in all cells; the headline mean-of-4 is below it.

Per-seed differences: LoRA below head-only in 3/3 seeds (gaps 0.0579, 0.0477, 0.0289; mean 0.0449, about 3 sd). LoRA vs full: mean gap -0.0031 (LoRA lower); LoRA lower in seeds 0 and 2 (0.0029, 0.0154), higher in seed 1 (0.0093). Tie within one sd.

Seed meaning: `seed` controls torch init (head, embodiment embedding, LoRA adapters), batch order (`step_seed(seed, step)`) and flow noise. `split_seed` 0 is fixed, so the episode split, normalisation and val windows are the same in all runs. The sd excludes data-split variation.

Wall time per run (from `config.yaml` creation to `manifest.json` write, approximate): head-only 46, 26, 21 min; lora 32, 36, 26 min; full 36, 38, 42 min. Total about 5 h 9 min for nine runs. Checkpoints: head-only and lora ~0.9 GB each, full ~1.9 GB each (`runs/hf/`, gitignored, about 11 GB).

Intermediate reports from the runs: `runs/hf/pilot.log` (seed 0 table) and `runs/hf/seeds12.log` (2-seed aggregate table, written before seed 2 finished) are superseded by the manifests and are not used for the numbers above.

Caveats: 300 steps only (flow head possibly undertrained; no L2 cell on the real VLM). 64-px frames upsampled to 512. Val = 512-window strided subset. Offline open-loop only. Vision-unfrozen cell, forgetting probe and SmolVLA baseline not run. Replay of these manifests not run. Code uncommitted at run time (see commit/dirty above).

Verification: `PYTHONPATH=src .venv/bin/python -m pytest -q` (see the README Verification section for the run output).
