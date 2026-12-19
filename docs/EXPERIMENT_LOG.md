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
