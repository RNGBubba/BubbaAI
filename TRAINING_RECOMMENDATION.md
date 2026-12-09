# Training recommendation for the 1.785B Bubba exports

This guide is for the two untrained exports in this repository, on the current
Windows machine with one 12 GB RTX 3060. It covers a **100-step pipeline smoke
test**, not a recipe for a capable model. The exports are random initialization
at seed 0; no amount of adapter tuning can turn 100 steps into a trained
1.785B language model.

## The recommendation in one page

1. **Start with the non-MoE export**, `exports/bubba-1_785b-256k-non-moe`, at
   QLoRA 4-bit. It has 9 sidecars and fewer moving parts than the with-MoE
   export.
2. **Run the 100-step smoke on `TinyStories` first.** The goal is to prove that
   the model loads, the dataset formats, the backward pass runs, checkpointing
   works, and the adapter reloads.
3. **Use the with-MoE export only after that succeeds.** It adds `moe` and
   `latent_moe` (11 sidecars, 9 active; `liquid` and `recurrent` are off by
   default). If it runs out of memory, lower context length or
   gradient accumulation before changing the model.
4. **Do continued pretraining before instruction tuning.** A randomly
   initialized model has no language ability to align; starting with SmolTalk or
   UltraChat wastes compute. A raw-text run on C4 or FineWeb-Edu is the correct
   *next* stage, after the plumbing smoke.
5. **Do not attempt full 256K training on this GPU.** The model and tokenizer
   declare 262,144 positions, but training here uses 2048 tokens by default;
   4096 only if VRAM allows, and 512–1024 if it does not. A full-262K forward
   has not been validated on this machine.

`100` is your self-imposed cap for this pass. It is not an Unsloth limit; the
official Studio backend can run longer. Honoring the cap is fine for a smoke
test, but it cannot produce a useful checkpoint.

### What 100 steps actually processes

With batch size 1, gradient accumulation 8, and context length 2048:

```text
100 optimizer steps × 1 sample per micro-batch × 8 micro-batches
  × 2048 tokens per sample
= 1,638,400 token positions (upper bound; padding is not counted)
```

That is about **1.64 million token positions**, or roughly 800 samples at the
maximum context length. It is enough to expose shape, dtype, masking, adapter,
and checkpoint bugs. It is not enough to train a 1.785B model. For comparison,
a Chinchilla-style 20-tokens-per-parameter budget for 1.86B parameters is about
37 billion tokens; this smoke test is roughly 0.004% of that, before accounting
for the fact that the model starts from random weights.

## Dataset shortlist with verified fields

These are the fields to enter in Unsloth Desktop's dataset form. The subsets and
split names below were checked against the Hugging Face dataset viewer. Use the
Hub viewer again at run time if a dataset has changed.

| Dataset | Subset | Train split | Eval split | Target format | Train start | Train end | Purpose |
|---|---|---|---|---|---:|---:|---|
| `roneneldan/TinyStories` | `default` | `train` | `validation` | `auto` / raw `text` | 0 | 50,000 | 100-step pipeline smoke |
| `allenai/c4` | `en` | `train` | `validation` | `auto` / raw `text` | 0 | 100,000 | continued-pretraining smoke with a real eval split |
| `HuggingFaceFW/fineweb-edu` | `sample-10BT` | `train` | no official validation; use a local held-out slice | `auto` / raw `text` | 0 | 100,000 | higher-quality pretraining option |
| `HuggingFaceTB/smoltalk` | `all` | `train` | `test` | `chatml` | 0 | 50,000 | SFT after a language-capable base exists |
| `HuggingFaceH4/ultrachat_200k` | `default` | `train_sft` | `test_sft` | `chatml` | 0 | 20,000 | multi-turn SFT alternative |

Notes:

- **Current limitation:** the table records the recommended eval split, but the
  TrainWebsite downloader installs one split and `trainer/data.py` currently
  carves eval from the start of that downloaded split. A separate validation
  source is not wired yet; do not claim official-validation numbers until it is.
- **`TinyStories`** is the first run. It is small, simple, and has a real
  `validation` split, so a 100-step smoke produces a finite train and eval loss
  quickly once a separate eval source is wired.
- **`C4 en`** is the first serious continued-pretraining candidate because it
  also has a real `validation` split. The 100-step run is still only a
  plumbing/throughput check.
- **`FineWeb-Edu sample-10BT` has no official validation split.** Do not point
  the eval field at `train` and call the resulting number validation. Either
  leave eval empty and evaluate later on a separately saved holdout, or create a
  local `validation` split from rows the training slice never sees. The
  recommended 0–100,000 training slice and a held-out slice must not overlap.
- **`SmolTalk all`** and **`UltraChat 200k default`** are instruction-tuning
  datasets. Use them only after a language-capable base exists. Their `test`
  and `test_sft` splits are evaluation splits; do not train on them.
- **Licenses and access gates are your responsibility before release.** Check
  each dataset card and the Hub's gate before redistributing data or a model
  trained on it. This guide does not claim a license for any listed dataset.
- **The 0–50,000 / 0–100,000 / 0–20,000 ends are slice bounds, not recommendations
  to train for that many epochs.** With max-steps mode, the trainer stops at 100
  optimizer steps even if the slice contains far more rows.

### Filling the same fields for any other Hub dataset

The catalog in `configs/hf_datasets.json` has 29 entries, but its split fields
are not all verified. For any dataset not in the shortlist above:

1. Open the dataset on the Hub and use **Viewer** to see the available subsets
   (configs) and splits. The API's `splits` endpoint is also authoritative.
2. Pick the **subset** name exactly as shown. Some datasets call the default
   config `default`; others have names such as `en`, `sample-10BT`, or `all`.
3. Pick a **train split** and, if one exists, a separate **eval split**. Never
   use the train split as eval unless you explicitly accept an in-sample number.
4. Inspect the columns. For raw pretraining text, choose `auto` and map the
   text column (often `text`). For conversational data, choose `chatml` only if
   the rows contain role/content messages or a conversation field that the
   formatter understands.
5. Set the slice start/end to a small range for the first smoke. You can expand
   it later; changing the slice does not change the 100-step optimizer cap.
6. Check the dataset card for license, gating, language, and known quality
   issues. Record the revision or commit you used if you need reproducibility.

**Formatting check before training:** the exported tokenizer has its own chat
special tokens (`<system>`, `<user>`, `<assistant>`, `<tool>`) and a
`chat_template.jinja`. Inspect one formatted sample in the Studio preview. If
the `chatml` formatter emits literal `<|im_start|>`/`<|im_end|>` text instead of
this tokenizer's special tokens, use a template that renders with this model's
own tokens. Do not assume a generic ChatML rendering matches a custom tokenizer.

## Exact Unsloth Desktop settings

These values apply to both exports; only the project name, base folder, and
memory headroom differ.

| Setting | Recommendation |
|---|---|
| Project name | `Bubba-Core-1.785B-NonMoE-100step-smoke` and `Bubba-Core-1.785B-MoE-100step-smoke` |
| Base model | `exports/bubba-1_785b-256k-non-moe` first; `exports/bubba-1_785b-256k-with-moe` second |
| Method | QLoRA 4-bit |
| Max steps | 100 |
| Epochs | 0 (max-steps mode) |
| Context length | 2048; 4096 optional if VRAM allows; 1024 or 512 if OOM |
| Learning rate | `2e-4`; fall back to `1e-4` if loss diverges |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| Target modules | `all-linear` (or Unsloth's default all-linear hook) |
| Batch size | 1 per device |
| Gradient accumulation | 8 |
| Effective batch | 8 |
| Weight decay | 0.01 |
| Optimizer | AdamW 8-bit (`adamw_8bit`) |
| LR scheduler | linear |
| Warmup | 5 steps |
| Gradient checkpointing | `unsloth` |
| Seed | 3407 |
| Packing | false |
| Save steps | 25 |
| Eval steps | 25 |

### Reference value block

This is a reference YAML block, not a drop-in Studio config. It uses the Studio
field names in ordinary YAML form. If your Desktop build generates a slightly
different config schema, enter the same values in the form rather than editing
an unsupported key. The values are copyable individually, but the key names may
need to match your installed build.

```yaml
project_name: Bubba-Core-1.785B-NonMoE-100step-smoke
base_model: exports/bubba-1_785b-256k-non-moe
method: qlora
load_in_4bit: true
max_steps: 100
num_train_epochs: 0
max_seq_length: 2048
learning_rate: 2.0e-4
lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
target_modules: all-linear
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
weight_decay: 0.01
optim: adamw_8bit
lr_scheduler_type: linear
warmup_steps: 5
gradient_checkpointing: unsloth
seed: 3407
packing: false
save_steps: 25
eval_steps: 25
dataset:
  path: roneneldan/TinyStories
  subset: default
  train_split: train
  eval_split: validation
  format: auto
  text_column: text
  train_start: 0
  train_end: 50000
```

For the with-MoE run, change only:

```yaml
project_name: Bubba-Core-1.785B-MoE-100step-smoke
base_model: exports/bubba-1_785b-256k-with-moe
```

### Memory guidance for the 12 GB card

QLoRA 4-bit keeps the frozen base weights quantized and trains small LoRA
matrices, but activations still scale with batch, context, and sequence packing.
Start at context 2048 with batch 1 and gradient accumulation 8. If you hit CUDA
out-of-memory:

1. Lower context to 1024 (then 512) before changing the effective batch or the
   model.
2. If you still need a second lever, lower gradient accumulation from 8 to 4.
   That changes the effective batch to 4, but it does not reliably reduce peak
   activation memory; lower context first. Record the change with the run.
3. Use the non-MoE export if the with-MoE export is the one failing.

Do not raise batch size or packing just to make the run look faster during the
smoke. Packing false is deliberate: it keeps one sample per micro-batch and makes
shape and loss behavior easier to diagnose.

## Run order

### 1. Pre-flight

- Close other GPU-heavy applications so the 12 GB card has free VRAM.
- Confirm the export's `model.safetensors` hash before training. The repository
  values are:
  - Non-MoE: `1f1954b7fa817020fea257845b398bfd54342c395b48f2f42f79666f41f0e32c`
  - With-MoE: `d836edf246b3ee6e008cd0f707491f8a8e2aa603717532014e35b1d92dfa7d96`
- Choose a separate adapter output directory outside either export folder.
  Never save an adapter, checkpoint, or merged model into
  `exports/bubba-1_785b-256k-non-moe` or
  `exports/bubba-1_785b-256k-with-moe`.
- Approve the `trust_remote_code` prompt; these folders ship their own
  `configuration_bubba.py` and `modeling_bubba.py`.
- Leave target modules at `all-linear` (or the default). The embedded hook
  covers the sidecars and MoE router/experts; a narrow manual list freezes the
  modules you omit.

### 2. First smoke: TinyStories, non-MoE

Use `roneneldan/TinyStories`, subset `default`, train `train`, eval
`validation`, format `auto` / raw `text`, slice 0–50,000. Use the settings
above, with `project_name: Bubba-Core-1.785B-NonMoE-100step-smoke`.

The run is successful if it completes all 100 optimizer steps, writes the
expected checkpoints at 25-step intervals, reports finite train and eval losses,
and saves an adapter that can be reloaded. It is not evidence of language
quality.

### 3. Second smoke: the same recipe on with-MoE

Repeat with `exports/bubba-1_785b-256k-with-moe` and
`project_name: Bubba-Core-1.785B-MoE-100step-smoke`. Keep the same dataset and
settings so the comparison is about the model, not the data. If it OOMs, use
context 1024 or gradient accumulation 4 as described above.

### 4. Continued-pretraining attempt

After both smoke tests pass, use `allenai/c4` subset `en` (or
`HuggingFaceFW/fineweb-edu` subset `sample-10BT`) with raw-text formatting.
This is still a short diagnostic run at 100 steps, not real pretraining. A real
continued-pretraining run needs billions of tokens, a carefully validated data
mixture, and substantially more compute than a single 12 GB card can provide in
a practical session. Plan that as a separate project with checkpointing,
throughput measurements, and a token budget.

### 5. Instruction tuning

Only after a language-capable base exists, try `HuggingFaceTB/smoltalk` subset
`all` (train `train`, eval `test`) or `HuggingFaceH4/ultrachat_200k` subset
`default` (train `train_sft`, eval `test_sft`) with the `chatml` formatter.
Check the rendered sample against this tokenizer's chat template first.

Starting SFT on the current random-init checkpoint is wasted compute: there is
no pretrained language model to align, so the adapter is being asked to teach
both language and instruction-following from a very short run.

## Post-run checks

Do these after every smoke run:

1. **Reload the adapter.** Start a fresh process, load the original export as
   the base, attach the saved adapter, and run one short generation. A checkpoint
   that cannot be reloaded has not passed the smoke test.
2. **Confirm finite losses.** Train loss must be finite. If the dataset has a
   real eval split, eval loss must also be finite; `NaN` or `inf` means the run
   failed regardless of whether it reached step 100. For FineWeb-Edu with a
   blank eval field, this check is deferred to the separately saved holdout. A
   finite loss on random initialization is not a quality score.
3. **Verify the source export is unchanged.** Recompute the `model.safetensors`
   SHA-256 and compare it with the pre-flight value. Also check that no adapter
   files appeared inside either export folder.
4. **Inspect the adapter config.** Confirm rank 16, alpha 32, dropout 0.05, and
   the intended all-linear target set. Confirm the adapter directory is separate
   from the base export.
5. **Check checkpoint and eval cadence.** Expect saves at steps 25, 50, 75, and
   100. Expect evals at those points only when a real eval split is configured.
   For FineWeb-Edu, a blank eval is intentional; evaluate the separate local
   holdout and record that result. A missing eval where a real split exists, or
   an eval on training rows, is a setup failure.
6. **Do not claim 256K capability.** The training context was 2048 (or the
   fallback you chose). A completed 100-step run says nothing about 262,144-token
   forward behavior, retrieval, or long-context quality.
7. **Record what changed.** If you reduced context or gradient accumulation,
   write it in the run notes. Do not compare a 1024-context MoE run with a
   2048-context non-MoE run as if only the model changed.

## What not to conclude

- A falling loss over 100 steps does not mean the model is learning useful
  language; it can reflect adapter capacity, dataset regularity, or the easy
  first tokens of TinyStories.
- A finite eval loss does not make this a trained checkpoint.
- A successful 4-bit load does not prove full-262K memory feasibility.
- A successful non-MoE run does not prove the with-MoE router/experts train
  correctly without their own run.
- The tokenizer was trained on 15.4M characters, not the blueprint's 20–50 GB
  release corpus. A short adapter run does not fix that data limitation.

## Related files

- [`README.md`](README.md) — model inventory, architecture, folder contents, and
  evidence links.
- `exports/bubba-1_785b-256k-non-moe/README.md` and
  `exports/bubba-1_785b-256k-with-moe/README.md` — per-export load notes.
- `reports/README.md` — report index.
- `reports/unsloth/*_gradient_final.json` — the existing 4-bit + fresh-LoRA
  gradient checks that this smoke test extends with an optimizer and data.
