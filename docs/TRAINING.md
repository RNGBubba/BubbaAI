# Training runbook

Two paths exist. Neither produces a capable model from the shipped weights:
both 1.785B exports are random initialization at seed 0.

## Path A — Unsloth Desktop (external)

Follow `TRAINING_RECOMMENDATION.md`. Short version:

1. Load `exports/bubba-1_785b-256k-non-moe` in 4-bit, `max_seq_length` 2048–4096.
2. Use `all-linear` LoRA targets; the embedded hook expands them.
3. Run the 100-step smoke on TinyStories first. It proves the pipeline, not quality.
4. Continued pretraining (C4 / FineWeb-Edu) comes before instruction tuning.

## Path B — the local console (`TrainWebsite/`)

```powershell
.\TrainWebsite\setup.ps1     # once
.\TrainWebsite\start.ps1     # every session, or Start-TrainWebsite.cmd
```

Open <http://127.0.0.1:8765>. The app trains a hand-rolled LoRA on a 4-bit base
with plain PyTorch + Transformers + bitsandbytes. No Unsloth, TRL or PEFT.

| Setting | Default | Note |
|---|---|---|
| `seq_len` | 4096 | 4096 fits on the 12 GB RTX 3060; 8192 is offered but unmeasured |
| `batch_size` / `grad_accum` | 1 / 8 | one optimizer step = 32,768 token positions at 4096 |
| `lora_r` / `alpha` | 16 / 32 | every `nn.Linear` |
| `train_mode` | `fast` | `fast` closes the liquid and recurrent sidecars; `full` enables them; `core` closes the bus |
| `eval_steps` / `save_steps` | 25 / 25 | eval is carved from the start of the downloaded train split |

Artifacts stay under `TrainWebsite/`: `runs/<id>/` (config, status, metrics,
log, checkpoints), `data/datasets/`, `exports/<run>/` (merged bf16, GGUF).

## Rules

- Never write into `exports/`. The console only reads it.
- One training process at a time; the GPU is single-tenant.
- Stop writes `runs/<id>/STOP` first, then terminates the process tree.
- A 100-step run on a random-init model is a plumbing test. Say so in any report.
- The GGUF export is core-only: stock llama.cpp cannot express the bus or MoE.

## Measured on this machine

`TrainWebsite/doctor.json`: 512 → 783 tok/s, 1024 → 943, 2048 → 993,
4096 → 962, peak 5.63 GB at 4096. Single batch, forward + backward.
