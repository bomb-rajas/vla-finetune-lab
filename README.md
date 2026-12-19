# vla-finetune-lab

Reproducible pipeline for fine-tuning a small vision-language model with a flow-matching action head,
across embodiments with different action dimensions (6-D `svla_so101_pickplace`, 14-D `aloha_sim_insertion_human`).
Status: early. Most of the spec is implemented; the real VLM, baselines, and the ablation grid are not run yet.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev,video]'
python scripts/smoke.py          # offline, CPU, under 90 s; prints a metric table
pytest -q
```

`'.[dev]'` alone is not enough: `data/video.py` imports `av` at module load, and `av` is in the `video` extra.
The fresh-install check below used `.[dev,video]`. Editable install needs network for build isolation.

Train and replay (datasets are read from `data_root`, default `configs/*.yaml` uses `../datasets`):

```bash
python scripts/train.py configs/tiny_flow.yaml --out runs/tiny_flow
python scripts/replay.py runs/tiny_flow/manifest.json   # prints REPLAY OK or the mismatching metrics
```

## Status checklist (against the spec, build items 1 to 6)

Legend: [x] run and checked here, [~] implemented but only partly checked, [ ] not done.

1. Data
   - [~] v3 loader with video frames and task text (`src/vla_ft_lab/data/`, owned by another module). Checked on fixture data and on `svla_so101_pickplace` (short run only).
   - [~] Per-embodiment normalisation, padded 14-D actions with a mask, episode-level train/val split. Checked on fixtures.
   - [ ] `aloha_sim_insertion_human` on real data (only fixture-tested here).
   - [ ] Optional third embodiment `xarm_lift_medium`.
2. Model
   - [x] Tiny offline backbone (`TinyVLM`) for tests and the smoke run.
   - [ ] Small open VLM (SmolVLM-class). `HFBackbone` exists but `build_from_config` refuses `backbone: hf`: it needs its own processor tokens and has not been run.
   - [~] Flow-matching and L2 heads, copied and adapted from `../fastflow-wam` (attribution in the header of `src/vla_ft_lab/models/heads.py`).
   - [x] Embodiment conditioning on/off (config flag; off collapses `embodiment_id` to 0).
3. Training
   - [x] Full fine-tune with frozen or unfrozen vision (`vision_frozen`).
   - [x] LoRA (`lora: true`): only adapters and head train. Checked by a test that lists trainable parameters.
   - [x] Separate learning rates for vision and the rest (`lr`, `lr_vision`).
   - [x] Checkpoint and resume. Batches and draws are pure functions of (seed, step). Test: 4 straight steps equal 2 steps plus resume plus 2 steps, bit for bit, on the stub.
   - [~] AMP: enabled only on CUDA, and only when `amp: true`. Not run (no CUDA here); the path is off on CPU and MPS.
   - [ ] MPS run of the tiny backbone. Not run.
4. Runs
   - [x] Typed configs (pydantic, `extra="forbid"`). Two configs: `configs/tiny_flow.yaml`, `configs/tiny_l2.yaml`.
   - [x] Manifest per run: seed, git commit (`null` while the repo has no commits), config hash, dataset `info.json` SHA-256 and `codebase_version`, package versions, final metrics, checkpoint path, stated replay tolerance.
   - [x] `replay <manifest>`: re-runs from scratch and checks config hash, dataset hash, and metrics within the stored tolerance (1e-5 on CPU, 1e-3 otherwise). Checked on the stub and on a 20-step real-data run.
5. Baselines
   - [x] Mean-action baseline (per-embodiment masked train mean), computed in every evaluation.
   - [x] L2 head (single draw).
   - [ ] Public small VLA (SmolVLA). Not attempted; no model card read or run here.
6. Ablation grid (LoRA vs full, vision frozen vs not, conditioning on vs off, flow vs L2)
   - [ ] Not run. No grid configs yet. No 3-seed mean and standard deviation.
   - Hypotheses only, untested: none are written up as findings yet.

Done criteria: smoke and tests pass from a fresh clone (checked, see Verification). Ablation table: pending.

## Metrics

- Val RMSE on normalised actions: `sqrt(sum(mask * err^2) / sum(mask * H))`, pooled over val samples; padded dims never count.
- Flow head: mean-of-K draws is the headline (`val_rmse`); best-of-K picks, per sample, the draw with the lowest error (`val_rmse_best_of_k`).
- Reported per embodiment and overall. Baseline is the per-embodiment train mean action.
- Offline open-loop chunk error is not task success. No rollouts or simulator success rates are measured here.

## Results

Pending. No real ablation or baseline runs have been done. The smoke run uses fixture data (synthetic episodes) and is a plumbing check, not a result.

## Limits

- Offline open-loop error only.
- Only the tiny offline backbone has been trained; no real VLM has been run.
- `aloha_sim_insertion_human` and `xarm_lift_medium` are not evaluated on real data.
- Data licences: `svla_so101_pickplace` README says apache-2.0; `aloha_sim_insertion_human` README says mit. Confirm before publishing results.
- Determinism is checked on CPU only. MPS and CUDA are not bitwise deterministic, hence the looser tolerance.
- Datasets and weights are never committed (`data/`, `weights/`, `runs/` are gitignored).

## Layout

- `src/vla_ft_lab/runs/`: `config.py` (typed config, hash), `manifest.py` (manifest), `trainer.py` (loop, metrics, checkpoint, `build_from_config`), `replay.py`.
- `src/vla_ft_lab/data/`, `src/vla_ft_lab/models/`: data and model code (separate module).
- `scripts/`: `train.py`, `replay.py`, `smoke.py`.
- `configs/`: YAML run configs.
- `tests/`: `test_runs_*.py` plus offline stubs in `tests/stubs.py`.
