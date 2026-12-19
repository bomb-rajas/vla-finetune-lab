# Public VLA baseline: SmolVLA feasibility check (2026-12-20)

Source: Hugging Face model card and `config.json` of `lerobot/smolvla_base` (read through the HF API; nothing was downloaded or run).

| Item | Finding |
|---|---|
| License | Apache-2.0 |
| Backbone | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` (ours: SmolVLM-256M-Instruct) |
| Weights | `model.safetensors`, 906,712,520 bytes |
| Action dims | `max_state_dim` and `max_action_dim` are 32, so 6-D and 14-D pad in; it is a pad-and-mask design with no per-embodiment embedding |
| Inputs | Three camera streams at 256 px (resized to 512), chunk size 50, 10 flow steps |
| Software | Needs the `lerobot` package and its preprocessor/postprocessor files; not installed here |
| Compute | About 450M parameters. Fine-tuning it with AdamW on this 8 GB CPU/MPS laptop is out of reach (Adam state alone is several GB); inference alone is untested here |

Why it is not in the results: a zero-shot `smolvla_base` on SO-101 and ALOHA-sim data is not a fair baseline (its own README fine-tunes it per dataset), and the fine-tune needs a GPU. Estimated cost to do it properly: one fine-tune per dataset, order of 1-2 GPU hours each on a single 24 GB GPU (an estimate from the model size, not measured). Not run, no spend.

Baselines that were run here: mean-action and L2 head on the same backbone, same splits, same seeds. No published SmolVLA number is mixed into our tables. Our SmolVLM-256M models do not compare to SmolVLA: different backbone size, one camera at 64 px upsampled, 300 training steps.
