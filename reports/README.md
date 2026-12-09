# Reports index

Every number in these files was measured on this machine.

Both 1.785B exports declare `max_position_embeddings=262144` and ship a
tokenizer with `model_max_length=262144`. The Unsloth 4-bit runs load each
folder with `max_seq_length=262144`, attach a fresh in-memory LoRA adapter and
complete an inference forward, so the 256K configuration is accepted end to
end. No full 262,144-token forward is claimed here; that cost belongs to the
training run on your own GPU.

## Current evidence

### Hugging Face exports

Each export check records `unsloth_desktop_contract`: the config is stamped
`transformers_version: 5.5.4` (Unsloth Desktop's bundled tier), the tokenizer
config has no relative `tokenizer_file`, and the tokenizer and model both
declare 262,144 tokens.

- `hf/core.json` — 154M pure-core export (no sidecars): plain
  `AutoModelForCausalLM` load, tokenizer parity, labels loss, bounded last-token
  logits, one generation step, bit-exact native logits and state dict.
- `hf/non_moe.json` — 154M non-MoE export (nine open families): the same checks
  plus bit-exact native logits and state dict.
- `hf/1_785b_non_moe.json` — plain Transformers load, finite forward, labels
  loss, `num_logits_to_keep=1`, and one `generate()` step for the pruned
  non-MoE 1.785B 256K export. Native state-dict equality is skipped because
  this preset has no trained/native checkpoint.
- `hf/1_785b_with_moe.json` — the same checks for the all-family 1.785B 256K
  export.
- `hf/model_pair.json` — normalized shared-tensor comparison between the two
  1.785B exports: 326 base tensors and 62 shared-sidecar tensors are
  bit-identical, and all 31 MoE tensors are absent from the non-MoE file.

The 1.785B exports bundle the 65,536-token byte-level BPE built by
`scripts/build_tokenizer_65k.py`, matching the 65,536-row embedding table;
`tokenizer_vocab_within_model` records `exact: true` and every embedding row is
reachable. The corpus is 15.4M characters of open project text plus public
domain Gutenberg books and Wikitext-2, not the blueprint's 20-50 GB release
corpus; `reports/tokenizer-65k.json` records the exact sources and that limit.
The 154M interface fixtures still use the older 9,076-token smoke tokenizer.

### Unsloth 4-bit + fresh LoRA: inference and gradient contract

Each run loads with `load_in_4bit=True` and `max_seq_length=262144`, attaches an
in-memory LoRA adapter with `target_modules=auto`, performs one `no_grad`
forward and writes no adapter or checkpoint. `training` is `false` in every
report. This project performs no LLM training, optimizer step, or export weight
update; these are loadability checks for your own Unsloth run. The separate GNN
report fits a small NumPy model on synthetic data. The inference checks use
`max_seq_length=262144`; the final gradient smoke is memory-bounded at 128
tokens on the 12 GB RTX 3060 and does not claim a 256K backward pass.

The exported model defines Unsloth's `unsloth_lora_target_modules` hook, so the
default target modules (and `"all-linear"`) expand to every `nn.Linear`
projection, including the bus sidecars and the MoE router/experts. Both inference
reports record `lora_coverage_ok: true`, a non-zero sidecar count and, for the
all-family model, a non-zero MoE count. The separate no-optimizer gradient
reports (`reports/unsloth/*_gradient.json`) load each export with `FastModel`, a
fresh LoRA adapter and Unsloth gradient checkpointing, run one labelled forward,
call `loss.backward()` and check finite non-zero gradients in attention and
sidecars (and MoE when present). There is no optimizer, weight update,
checkpoint or saved adapter in that check.

- `unsloth/1_785b_non_moe_256k.json` — 12-token prompt, finite logits,
  `logits_shape [1, 12, 65536]`, 13,457,608 trainable LoRA parameters, of which
  1,587,400 are in 77 sidecar tensors.
- `unsloth/1_785b_with_moe_256k.json` — the same check for the all-family
  export, 13,930,760 trainable LoRA parameters, of which 2,060,552 are in 143
  sidecar tensors and 333,888 are MoE parameters (21,568 in routers, the rest in
  experts).
- `unsloth/1_785b_non_moe_gradient.json` / `..._with_moe_gradient.json` — one
  labelled forward, `loss.backward()`, no optimizer or update. Both `status:
  ok`; attention and sidecar gradients are finite and non-zero, and the MoE
  export also backpropagates through its router/experts.

### Neural families and cognitive runtime

All 19 families are accounted for in `bubba/modeling/families.py` and covered by
the architecture tests. The 1.785B with-MoE export instantiates 11 sidecars; the
non-MoE export instantiates the same set minus MoE and LatentMoE, leaving 9.
The remaining families are execution modes, kernels or layouts available through
the model config: encoder-only mode, sparse attention, the five recurrent
kernels, hybrid layout, H-Net byte front end and the core loop block. The
sidecar `looped_depth` is present in both exports; the core layer-repeat loop is
left disabled because the blueprint says not to promote an untrained loop.

- Six memory stores: `working`, `episodic`, `semantic`, `procedural`,
  `associative` and `raw` are in `KINDS`; `working_slot`, `procedure` and
  `raw_blob` back the special stores. `tests/test_memory.py` writes every kind.
- Knowledge graph: `GraphStore` nodes, aliases, typed edges, temporal validity,
  bounded traversal and contradiction assertions.
- GraphRAG: `bubba/cognition/memory/graphrag.py` expands vector/keyword seeds for
  at most two hops and appends cited `graph:` items to the same evidence pack;
  `compare()` returns a vector-only pack at the same budget.
- J-space: `bubba/cognition/jspace/` provides bounded forward-hook capture,
  logit lens, an exact autograd Jacobian row (labelled as a row, not a full
  Jacobian), opt-in direction interventions, a matched random-direction control
  and a restore check.
- Workspace and cognitive router: `bubba/cognition/workspace.py` is a typed,
  JSON-serializable blackboard; `bubba/cognition/cognitive_router.py` chooses a
  feasible plan from the 864-plan space, a cheap/standard/deep budget and the
  memory, graph and J-space flags, and logs its reason and cost.

These are runtime components, not model weights. They do not change either
export and perform no training.

### Other evidence

- `families/status.json` and `families/kernels.json` — family registry and
  recurrent-kernel matrix.
- `pass_*.json` — memory consolidation passes; each records `integrity: PASS`.
- `memory_bench.json` — memory component measurement.
- `data/smoke/jsonl/summary.json` (not a report) — 73 train / 10 validation
  text documents, 118,832 / 28,447 tokenizer tokens; the paired SFT files hold
  62,498 / 5,289 content tokens across 73 / 10 message records. SFT token
  counts exclude chat-template special tokens.

## Boundaries

The 1.785B weights are random initialization, not trained checkpoints. The
154M checkpoints are smoke/interface fixtures. No report here claims a trained
release model or a quality result, so these files cannot tell you which of the
two models is "better"; only your own training/evaluation can.

### Blueprint boundary

Included here: the 19 family implementations, both 1.785B 256K exports, six
memory stores, graph/GraphRAG, J-space, workspace, cognitive router, runtime and
loop machinery, the GNN experiment, compression/reconstruction, the evaluation
harness, the inference-only serving layer, the data-programme pipeline and both
§9.6 manifests. Not included: training (the user's Unsloth run), trained
benchmark scores, the 20–50 GB license-audited corpus, the 300M development
proof and the full 262,144-token evaluation gates. The MoE/LatentMoE families
are marked `user_trained` because they are present and receive gradients, but
this repository does not train them.

The 262,144-token maximum is the configured architectural and tokenizer limit.
The export sets `use_cache: false` because the core graph has no KV-cache
implementation yet; generation recomputes the prefix and is slower than a
cached implementation. Full-context training memory is handled by Unsloth and
your GPU, not asserted here.


## Blueprint coverage matrix

Status vocabulary: **implemented + exercised** means code, test, and a saved
report or an executed check exist; **excluded** means the item is intentionally
not claimed, with the concrete blocker. “Training” below is the user's Unsloth
run, never this repository.

| Blueprint item | Status | Evidence or exclusion |
|---|---|---|
| §0.1–0.3 design contract, boundaries, 256K everywhere | implemented + exercised (configuration); excluded (full 262,144-token forward — 12 GB RTX 3060) | `config.json`, `tokenizer_config.json`, `reports/hf/*`, `reports/unsloth/*`; serving rejects over-limit prompts with exact 413 |
| §0.4 two model sizes / 300M development proof | excluded (no 300M training run; the user owns training) | 1.785B exports exist; no trained 300M checkpoint |
| §0.5–0.6 honesty ledger, contents | implemented + exercised | this matrix, `reports/README.md`, root `README.md` |
| §1 system map | implemented + exercised | `bubba/modeling/`, `bubba/cognition/`, `bubba/evaluation/`, `bubba/serving/`, `bubba/data_pipeline/` |
| §2.1 decoder definition | implemented + exercised | `bubba/modeling/core.py`, `tests/test_architecture.py` |
| §2.2 reference configuration | implemented + exercised | `configs/architecture-release.json`, exported `config.json` |
| §2.3 parameter/cache arithmetic | implemented + exercised (parameters); excluded (KV cache — core graph has none) | `reports/hf/pair_1_785b_256k.json`; `use_cache:false` |
| §2.4 tokenizer | implemented + exercised; excluded (20–50 GB quality corpus) | `checkpoints/tokenizer-65k`, `reports/tokenizer-65k.json`; 15.4M-character open corpus caveat |
| §2.5 256K attention/training path | implemented + exercised (attention/config); excluded (256K training and context-parallel run) | `bubba/modeling/attention.py`, `ring.py`; training is the user's |
| §2.6 serving contract | implemented + exercised | `bubba/serving/`, `reports/serving/smoke.json`, `reports/serving/smoke_with_moe.json`; real HTTP completion on both exports |
| §3.1–3.4 latent bus and preservation | implemented + exercised | `bubba/modeling/bus.py`, `tests/test_architecture.py` |
| §4.1–4.17 all 19 neural families | implemented + exercised | `bubba/modeling/families.py`, family modules, `tests/test_architecture.py`; 11 sidecars with MoE, 9 without |
| §4.18 family promotion protocol | excluded (requires trained family runs and matched-FLOP promotion) | user training/evaluation; no promotion claimed |
| §5.1–5.4 864-plan router and layer map | implemented + exercised (feasibility filter and rule policy); excluded (learned router training) | `bubba/modeling/router.py`, `bubba/cognition/cognitive_router.py`, tests |
| §6 output heads | implemented + exercised (LM head and family heads); excluded (trained objective quality) | `bubba/modeling/core.py`, family modules; random-initialization limits |
| §7.1 cognitive architecture | implemented + exercised | `bubba/cognition/runtime.py`, `workspace.py`, `cognitive_router.py`, `tests/test_memory.py` |
| §7.2 six memory stores (working/episodic/semantic/procedural/associative/raw) | implemented + exercised | `bubba/cognition/memory/records.py`, `api.py`, `tests/test_memory.py` |
| §7.3 storage contract | implemented + exercised | raw blobs, SQLite, hashes, integrity tests |
| §7.3.1 compression and reconstruction | implemented + exercised (deterministic baselines); excluded (learned latent/compressive-Transformer variants) | `bubba/cognition/compression.py`, `reports/compression/experiment.json`, `tests/test_compression.py` |
| §7.4 memory write path | implemented + exercised | `bubba/cognition/memory/api.py`, consolidation tests |
| §7.5 memory read path | implemented + exercised | `retrieval.py`, GraphRAG, evidence packs |
| §7.6 knowledge graph | implemented + exercised | `graph.py`, temporal/alias/contradiction tests; every evidence citation resolves to raw ids |
| §7.7 GraphRAG | implemented + exercised | `graphrag.py`, GraphRAG tests, `GraphRAG.compare`; trained multi-hop quality is not claimed |
| §7.8 GNN experiment | implemented + exercised (positive synthetic edge AUC vs structural control; synthetic community-pair relation accuracy measured, not semantic relation extraction; node accuracy near chance and reported); optional, separated from GraphStore | `bubba/cognition/gnn.py`, `reports/gnn/experiment.json` |
| §7.9 J-space and Jacobian lens | implemented + exercised | `bubba/cognition/jspace/`, `tests/test_cognition.py`; read-only capture, lens, exact row, restored intervention |
| §7.10 unified workspace | implemented + exercised | `bubba/cognition/workspace.py`, tests |
| §7.11 cognitive router | implemented + exercised (memory/graph/J-space/budget and feasible plan); excluded (GNN/compression/cross-session are not default runtime flags) | `cognitive_router.py`, `runtime.py`; optional experiments are separate |
| §7.12 integrity service | implemented + exercised | full provenance, exhaustive raw check, deletion/injection tests |
| §7.13 infinite-context loop | implemented + exercised | `CognitionRuntime.unbounded_context` widens cheap→standard→deep and reports missing terms; `tests/test_memory.py` |
| §8.1 open pretraining corpora | excluded (20–50 GB license-audited corpus is not present) | `data/open/README.md`; only tokenizer smoke corpus exists |
| §8.2 instruction/preference data | implemented + exercised (small smoke JSONL); excluded (full licensed SFT/DPO corpus and training) | `data/smoke/`, `bubba/data_pipeline/`; user training |
| §8.3 long-context data | implemented + exercised (packing machinery); excluded (real 256K long corpus) | `bubba/data_pipeline/pipeline.py`, `tests/test_data_programme.py`; dry run report |
| §8.4 tokenizer training | implemented + exercised (65,536 BPE); excluded (20–50 GB release corpus) | `scripts/build_tokenizer_65k.py`, `reports/tokenizer-65k.json` |
| §8.5 data pipeline contract | implemented + exercised | `bubba/data_pipeline/`, `reports/data_pipeline/dry_run.json`; dry run is not a release corpus |
| §9.1–9.5 training stages, hyperparameters, loss, curriculum | excluded (the user trains in Unsloth Desktop) | no optimizer step, checkpoint, or adapter is written by this repo |
| §9.6 checkpoint and manifest | implemented + exercised (per-file hashes, code revision, module alphas, tokenizer-corpus and packed-data manifest hashes) | `bubba/release_manifest.py`, `exports/*/manifest.json`, `reports/release_manifest_*.json`, `reports/data_manifest.json`, `reports/data_pipeline/dry_run.json` |
| §10.1 Gate 0 core health | implemented + exercised (load, finite weights/logits, tokenizer round-trip); excluded (bit-exact 1.785B reload, training loss, 4K–8K trained generation) | `reports/hf/*`, `reports/unsloth/*`; random initialization |
| §10.2 Gate 1 short-context capability | implemented + exercised (held-out loss/perplexity + sidecar ablations); excluded (GSM8K/ARC/HellaSwag/MMLU/HumanEval/TriviaQA — no trained checkpoint or licensed benchmark data) | `bubba/evaluation/`, `reports/eval/evaluation.json` |
| §10.3 Gate 2 32K long context | excluded (no trained 32K checkpoint; RULER/LongBench not run) | harness/report lists the blocker |
| §10.4 Gate 3 256K long context | excluded (no trained 256K checkpoint; 12 GB card cannot run the full gate) | config/tokenizer/serving accept 262,144; no passkey/needle result claimed |
| §10.5 Gate 4 neural families | implemented + exercised (in-memory sidecar gate ablation on held-out text; 11 measured family rows on non-MoE and 13 on with-MoE because five recurrent family rows share one recurrent sidecar); excluded (parameter-matched FLOP protocol, 3 seeds, 256K family points) | `reports/eval/evaluation.json`, 19-row family table |
| §10.6 Gate 5 memory | implemented + exercised (six stores, recall/citation/deletion/injection, compression loss); excluded (1M-token recall-distance curve) | `tests/test_memory.py`, compression report |
| §10.7 Gate 6 graph/GraphRAG | implemented + exercised (entity/temporal/contradiction/citation tests, vector comparison); excluded (trained multi-hop benchmark) | `tests/test_memory.py` |
| §10.8 Gate 7 J-space | implemented + exercised (lens/Jacobian/control/restore tests); excluded (seed stability and 256K prompts) | `tests/test_cognition.py` |
| §10.9 Gate 8 integration | implemented + exercised (router→workspace→memory→J-space runtime); excluded (256K full integration) | `tests/test_memory.py` |
| §10.10 experiments A–E | partial: components exercised individually (memory, GraphRAG, compression, J-space controls); excluded (dedicated A–E trained-model controls and 1M-token history) | reports and tests above |
| §10.11 reporting format | implemented + exercised for new reports (claim, device, samples, control, result and limitations; model/tokenizer/data hashes where applicable); schemas vary by workstream and legacy HF reports use their older schema | `reports/eval/evaluation.json`, `reports/gnn/experiment.json`, `reports/compression/experiment.json`, `reports/serving/*.json`, `reports/data_pipeline/dry_run.json` |
| §11 repository layout | implemented + exercised | `bubba/{modeling,cognition,evaluation,serving,data_pipeline}`, `scripts/`, `reports/` |
| §12 build order | reference/plan; artifacts exist for Phases 0, 3, 4 and 5; excluded (Phases 1–2 training) | user training owns the missing phases |
| §13 risks and non-claims | implemented + exercised | README/report limitations; no consciousness or trained-quality claim |
| §14 starter prompt | reference only; not exercised | `BUBBA_CUSTOM_256K_BLUEPRINT.md` retained |
| Appendix A 19-family checklist | implemented + exercised | `reports/families/status.json` |
| Appendix B 864-plan space | implemented + exercised | `bubba/modeling/router.py`, feasibility tests |
| Appendix C 256K release checklist | implemented + exercised (config/tokenizer/serving/manifest); excluded (full 256K evaluation) | `reports/serving/smoke.json`, `reports/serving/smoke_with_moe.json`, `reports/eval/evaluation.json` |
| Appendix D glossary | reference only; not exercised | blueprint retained |

### User checklist

| Requested item | Status | Evidence |
|---|---|---|
| 19 neural families | implemented + exercised | `bubba/modeling/families.py`, `tests/test_architecture.py`, `reports/families/status.json` |
| Six memory stores: working/episodic/semantic/procedural/associative/raw | implemented + exercised | `bubba/cognition/memory/records.py`, `tests/test_memory.py` |
| Knowledge graph | implemented + exercised | `bubba/cognition/memory/graph.py`, `tests/test_memory.py` |
| GraphRAG | implemented + exercised | `bubba/cognition/memory/graphrag.py`, `tests/test_memory.py` |
| J-space | implemented + exercised | `bubba/cognition/jspace/`, `tests/test_cognition.py` |
| Workspace + cognitive router | implemented + exercised | `workspace.py`, `cognitive_router.py`, `runtime.py`, tests |
| Loops | implemented + exercised (sidecar looped-depth active; core layer-repeat configurable, promotion excluded until trained) | `bubba/modeling/looped.py`, `tests/test_architecture.py` |
| MoE 256K export | implemented + exercised | `exports/bubba-1_785b-256k-with-moe`, `reports/hf/1_785b_with_moe_final.json`, `reports/unsloth/1_785b_with_moe_gradient_final.json` |
| Non-MoE 256K export | implemented + exercised | `exports/bubba-1_785b-256k-non-moe`, `reports/hf/1_785b_non_moe_final.json`, `reports/unsloth/1_785b_non_moe_gradient_final.json` |
| Unsloth Desktop trainability | implemented + exercised (load, LoRA, 4-bit, no-update backward) | `reports/unsloth/*`, `scripts/unsloth_gradient_check.py` |
| 65,536-token / 262,144-context contract | implemented + exercised (configuration); full 256K forward excluded | `config.json`, `tokenizer_config.json`, `reports/hf/*` |
| Essential blueprint workstreams 7.8/7.3.1/10.2/2.6/8/9.6 | implemented + exercised with reports | `reports/gnn`, `reports/compression`, `reports/eval`, `reports/serving`, `reports/data_pipeline`, `reports/release_manifest_*.json` |
