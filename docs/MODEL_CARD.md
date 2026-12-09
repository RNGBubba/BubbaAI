# Model card — Bubba 1.785B, MoE

## What this is

`bubba-1_785b-256k-with-moe` is a self-contained Hugging Face folder:

| Property | Value |
|---|---:|
| Parameters | 1,887,222,817 |
| Core parameters | 1,785,312,768 |
| Sidecar parameters | 101,910,049 |
| Sidecars present | 11 |
| Sidecars active on load | **9** |
| Context setting | 262,144 tokens |
| Weights file | `model.safetensors`, 3.77 GB, bf16 |
| Folder size | about 3.6 GB |
| Tokenizer | own byte-level BPE, 65,536 tokens |
| Licence | Apache-2.0 (code), see the root `LICENSE` |

The decoder is 36 pre-norm blocks, hidden 1536, 12 query heads and 2 KV heads
(head dim 128), SwiGLU 8960, RMSNorm eps 1e-6, RoPE theta 1e6, and a tied
65,536-token embedding.

## Training stage

1. The weights start as **random initialization at seed 0**. The folder records
   `bubba_untrained: true` and `training_stage: untrained_random_init`.
2. The public adapter comes from a **2,000-step QLoRA run** in the local console,
   in `fast` mode, on TinyStories: 2,119,489 rows, 422,848,871 training tokens,
   2,048-token windows, batch 1, gradient accumulation 8, LoRA r 16, alpha 32,
   learning rate 2e-4, seed 3407.
3. That run trained 291 modules and about 25.4M adapter parameters. It is a first
   run, not a release candidate. No benchmark has been run on it, so **no
   capability is claimed**.

The adapter is published next to the base folder. Its `adapter.json` records the
base model, the step, the module list, and `disabled_sidecars: ["liquid",
"recurrent"]`.

## Sidecar defaults

11 sidecars are present in the folder. **9 are active**:

`moe`, `latent_moe`, `engram`, `hypernetwork`, `looped_depth`,
`cross_attention`, `concept`, `diffusion`, `jepa`.

Two are **experimental and off by default**: `liquid` and `recurrent`.

- Their modules, parameters and gate alphas are still in the file, so a load
  does not fail and nothing is missing.
- `config.json` lists them in `disabled_sidecars` and in `gate_state.disabled`.
  `gate_state.open_count` is 9.
- The public run was made in `fast` mode, which skips them. Their adapter
  entries therefore hold no trained values: the LoRA `B` halves are exactly
  zero.
- You can enable them by name. They will run, but they add no trained
  behaviour. Treat any output change as untrained noise.

The `manifest.json` in the folder records the hash of every file, including the
weights. The console refuses a weights file that does not match.

## Intended use

- Loading and export checks with Transformers or Unsloth.
- A starting point for your own training run.
- Architecture experiments with matched-FLOP controls.

## Not intended for

- Production answers. The run is short and untuned.
- Any benchmark claim. GSM8K, ARC, HellaSwag, MMLU, HumanEval, TriviaQA, RULER
  and LongBench have not been run.
- A 262,144-token claim. The limit is configured and the tokenizer accepts it,
  but no full 262,144-token forward has been executed on a 12 GB card.
- Republishing the training data. The data has its own licence.

## Files

`model.safetensors`, `config.json`, `tokenizer.json`, `tokenizer_config.json`,
`chat_template.jinja`, `configuration_bubba.py`, `modeling_bubba.py`,
`generation_config.json`, `bubba_export.json`, `manifest.json`,
`configs/architecture-release.json`, `README.md`.

`configuration_bubba.py` and `modeling_bubba.py` are loaded only with
`trust_remote_code=True`. Read them first.

## How to load

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

path = "exports/bubba-1_785b-256k-with-moe"
model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype="bfloat16")
tokenizer = AutoTokenizer.from_pretrained(path)
model.to("cuda")
```

A capture or a training run needs about 5 GB of free GPU memory at a 2,048-token
context, measured with 4-bit loading and gradient checkpointing.

## Training data

TinyStories (`roneneldan/TinyStories`), licence **CDLA-Sharing-1.0**. That
licence governs the data: if you republish the data itself, or a changed version
of it, it must stay under the same licence. It puts no condition on a model
trained on the data. Credit TinyStories when you publish this model.

## Licence

The code and these weights are **Apache-2.0** (root `LICENSE`). Third-party
notices, including Cytoscape.js (MIT), are in `NOTICE`.
