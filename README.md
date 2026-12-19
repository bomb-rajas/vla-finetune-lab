# vla-finetune-lab

Reproducible pipeline for fine-tuning a small vision-language model with a flow-matching action head,
across embodiments with different action dimensions (6-D `svla_so101_pickplace`, 14-D `aloha_sim_insertion_human`).

Status: early. Training, manifests, replay and the offline tests exist. The real VLM, the public VLA baseline and the ablation grid have not been run.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
python scripts/smoke.py          # offline, CPU, a few seconds; prints a metric table
pytest -q
```

Editable install needs network for pip's build isolation. `av` is in the `dev` extra because `data/video.py` imports it at load time.

Train and replay. Configs read datasets from `data_root` (`../datasets` relative to the repo root in `configs/`):

```bash
python scripts/train.py configs/tiny_flow.yaml --out runs/tiny_flow
python scripts/replay.py runs/tiny_flow/manifest.json   # REPLAY OK, or the mismatching metrics
```

## Status checklist (spec build items 1 to 6)

Legend: [x] run and checked here, [~] implemented and partly checked, [ ] not done.

1. Data
   - [~] v3 loader with video frames and task text, per-embodiment normalisation, padded 14-D actions with mask, episode-level train/val split (`src/vla_ft_lab/data/`, another module). Checked by fixture tests and by a 20-step run on both real datasets.
   - [ ] Real-data evaluation beyond that short run. `xarm_lift_medium` (optional third) not used.
2. Model
   - [x] Tiny offline backbone (`TinyVLM`) for tests and the smoke run.
   - [~] Flow-matching and L2 heads, copied and adapted from `../fastflow-wam` (attribution in the header of `src/vla_ft_lab/models/heads.py`).
   - [x] Embodiment conditioning on/off (`embodiment_conditioning`). With it off, the model sees a single id, while metrics and the baseline still group by the true embodiment.
   - [ ] Small open VLM (SmolVLM-class). `backbone: hf` raises `NotImplementedError`: the HF path needs its own processor tokens and has not been run.
3. Training
   - [x] Full fine-tune with frozen or unfrozen vision (`vision_frozen`).
   - [x] LoRA (`lora: true`): `apply_lora` wraps the tiny backbone's `proj` layer; only LoRA adapters and head/embodiment train. Checked by a test that requires LoRA parameters to exist and be the only trainable backbone parameters. Mutation check: wrong target name fails the test.
   - [x] Separate learning rates for vision parameters and the rest (`lr`, `lr_vision`).
   - [x] Checkpoint and resume. Batches and draws are pure functions of (seed, step). Test: 4 straight steps equal 2 steps, resume, 2 steps, exactly (`torch.equal`) on the stub.
   - [~] AMP only on CUDA with `amp: true`. Not run: no CUDA here. Off on CPU and MPS.
   - [ ] MPS run. Not done.
4. Runs
   - [x] Typed configs (pydantic, `extra="forbid"`). Configs: `configs/tiny_flow.yaml`, `configs/tiny_l2.yaml`.
   - [x] Manifest per run: seed, git commit (`null` while the repo has no commits), config hash, dataset `info.json` SHA-256 and `codebase_version`, package versions, final metrics, checkpoint path, replay tolerance.
   - [x] `replay <manifest>`: re-runs from scratch, checks config hash, dataset hashes and metrics within the stored tolerance (1e-5 on CPU, 1e-3 otherwise). Checked on the stub and on the 20-step real-data run.
5. Baselines
   - [x] Mean-action baseline (per-embodiment masked train mean), computed in every evaluation.
   - [x] L2 head (single draw).
   - [ ] Public small VLA (SmolVLA). Not attempted: no model card read, nothing run.
6. Ablation grid (LoRA vs full, vision frozen vs not, conditioning on vs off, flow vs L2)
   - [ ] Not run. No grid configs. No 3-seed mean and standard deviation.

Done criteria: tests and smoke pass from a fresh copy (see Verification). Ablation table: pending.

## Metrics

- Val RMSE on normalised actions: `sqrt(sum(mask * err^2) / sum(mask * H))`, pooled over val samples. Padded dims never count.
- Flow head: mean-of-K draws is the headline (`val_rmse`). Best-of-K (`val_rmse_best_of_k`) picks, per sample, the draw with the lowest error.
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
| tiny, full, frozen, cond, L2 | l2 | no | yes | yes | pending | pending | |
| SmolVLA public baseline | n/a | n/a | n/a | n/a | pending | pending | not attempted |

Hypotheses, not findings: none tested yet.

## Verification

Commands run, all from the repo root (the shared `.venv` has no editable install, so `PYTHONPATH=src` is used there):

- `PYTHONPATH=src .venv/bin/python -m pytest -q` gives 74 passed.
- Fresh copy (rsync without `.git`, `.venv`, `runs`, `data`), new venv, `pip install -e '.[dev]'`, then `pytest -q`: 70 passed, 4 skipped. The skips are real-data tests in another module that need `../datasets`, absent in the copy.
- Smoke, fresh copy: `python scripts/smoke.py` prints the table below and exits 0. It uses fixture data for two embodiments (6-D and 14-D), 60 steps, flow head. It is a plumbing check, not a result.

```
metric                                  value
train loss (first k / last k)           1.7171 / 1.0548
val RMSE, flow mean-of-4                0.5139
val RMSE, flow best-of-4                0.9215
mean-action baseline RMSE               0.4893
val RMSE by embodiment (0=6-D, 1=14-D)  0: 0.5204, 1: 0.5111
replay                                  reproduced within 1e-05
```

Plumbing check on real data (`configs/tiny_flow.yaml` with `steps: 20`, both real datasets). Not a result: 20 steps, one seed. Replay returned `REPLAY OK`.

```
val_rmse 1.023752393119674   baseline_rmse 0.9951666677435642   val_rmse_best_of_k 1.2712534039433612
```

Reading: after 20 steps the policy is not better than the mean baseline. Best-of-K is worse than mean-of-K, as expected when single flow draws are high-variance and averaging shrinks them toward the conditional mean. This is a hypothesis; it has not been tested.

## Limits

- Offline open-loop error only.
- Only the tiny offline backbone has been trained. No real VLM has run.
- Data licences from the local dataset READMEs: `svla_so101_pickplace` is apache-2.0, `aloha_sim_insertion_human` is mit. Confirm before publishing results.
- Determinism is checked on CPU only. MPS and CUDA are not bitwise deterministic, hence the looser tolerance.
- Datasets, weights and `runs/` are never committed (gitignored).

## Layout

- `src/vla_ft_lab/runs/`: `config.py` (typed config, hash), `manifest.py`, `trainer.py` (loop, metrics, checkpoint, `build_from_config`), `replay.py`.
- `src/vla_ft_lab/data/`, `src/vla_ft_lab/models/`: data and model code (another module).
- `scripts/`: `train.py`, `replay.py`, `smoke.py`.
- `configs/`: YAML run configs.
- `tests/`: `test_runs_*.py`, plus `tests/conftest.py` and `tests/stubs.py` (shared stubs; these two are outside the runs-only test set).
