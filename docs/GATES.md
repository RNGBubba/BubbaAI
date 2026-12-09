# Gates

The blueprint defines nine gates. A gate is a claim with evidence, not a
checklist item. "Implemented + exercised" means code, a test, and a saved report
exist. "Excluded" means the item is deliberately not claimed, with the blocker.

| Gate | Claim | Status | Evidence |
|---|---|---|---|
| 0 | Core health: loads, finite weights and logits, tokenizer round-trip | implemented + exercised | `reports/hf/*_final.json`, `reports/unsloth/*_gradient_final.json` |
| 1 | Short-context capability: held-out loss/perplexity, sidecar ablations | implemented + exercised (loss only) | `reports/eval/evaluation.json` |
| 2 | 32K long context | excluded — no trained 32K checkpoint; RULER/LongBench not run | harness lists the blocker |
| 3 | 256K long context | excluded — no full 262,144-token forward on a 12 GB card | config and tokenizer accept 262,144 |
| 4 | Neural families: parameter-matched FLOP protocol, 3 seeds | partial — in-memory ablation only | `reports/eval/evaluation.json` |
| 5 | Memory: six stores, recall, citation, deletion, injection | implemented + exercised | `tests/test_memory.py` |
| 6 | Graph and GraphRAG: entity, temporal, contradiction, citation | implemented + exercised | `tests/test_memory.py` |
| 7 | J-space: lens, Jacobian row, control, restore | implemented + exercised on a toy model | `tests/test_cognition.py` |
| 8 | Integration: router → workspace → memory → J-space | implemented + exercised in tests only | `tests/test_memory.py` |

## What a gate needs to pass

1. A written claim, with the device and the sample count.
2. A control condition (closed gates, random direction, or vector-only).
3. A saved report with model, tokenizer and data hashes.
4. A stated limitation. No gate may claim more than its report shows.

## Sidecar state in the shipped MoE export

11 sidecars are present in `exports/bubba-1_785b-256k-with-moe`. **9 are
active**: `moe`, `latent_moe`, `engram`, `hypernetwork`, `looped_depth`,
`cross_attention`, `concept`, `diffusion`, `jepa`.

`liquid` and `recurrent` are **experimental and off by default**. They are named
in `disabled_sidecars` and in `gate_state.disabled`, so `open_count` is 9. The
public run used `fast` mode, which skips them, so their adapter entries hold no
trained values. They keep their modules, parameters and gate alphas, and nothing
is missing from the file.

Gate 7 and Gate 8 below were measured with every gate open on a small test
model. They are not measurements of this folder.

## Current honest position

- The 1.785B base weights start from random initialization, and the public
  adapter is a 2,000-step run. Gates 1–4 cannot be claimed beyond plumbing.
- Gate 7 is a logit lens plus one Jacobian row, not the corpus-averaged J-lens.
- Gate 8 runs in tests; the serving layer does not call the runtime yet.

## Phase-5 sidecar status (no trained base)

| Family | State | What it needs |
|---|---|---|
| MoE (`moe`) | routing usage is recorded on every forward; `load_balance_loss` and top-k renormalisation exist and default to the shipped maths | a training run that shows the aux loss changes the routing |
| JEPA (`jepa`) | the target encoder is frozen by default (`train_target=False`); the 2.75M export weights have never had a gradient step | `train_target=True` in a run, then a matched-FLOP comparison |
| Diffusion (`diffusion`) | runs at inference with an all-ones mask; the draft path is research-only and is not exercised; logits come from the tied vocabulary or the module's own head | an experiment that beats pass@1 at equal tokens |
| Recurrent kernels (`lrc`) | `lstm` and `gdn` have an exact chunked scan (`chunked`, tested against the loop); mamba3, retnet and rwkv7 keep the per-token loop | a fused kernel and a GPU to measure throughput |

See `reports/blueprint_coverage.md` for the full matrix and
`audit/findings/j-space.md` for the Gate 7 measurement.
