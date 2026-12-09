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
| §7.9 J-space and Jacobian lens | partial: logit lens + one averaged exact autograd Jacobian row + additive steering with a matched random control; no averaged J-lens | `bubba/cognition/jspace/`, `tests/test_jspace.py`, `reports/jspace/eval.json` |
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
| §10.8 Gate 7 J-space | partial: lens/Jacobian-row/control/restore tests plus a saved eval report with stability across prompts and seeds; excluded (averaged J-lens, 256K prompts) | `tests/test_jspace.py`, `reports/jspace/eval.json` |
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
| J-space | partial: logit lens + one averaged Jacobian row + steering with a random control | `bubba/cognition/jspace/`, `tests/test_jspace.py` |
| Workspace + cognitive router | implemented + exercised | `workspace.py`, `cognitive_router.py`, `runtime.py`, tests |
| Loops | implemented + exercised (sidecar looped-depth active; core layer-repeat configurable, promotion excluded until trained) | `bubba/modeling/release.py`, `tests/test_architecture.py` |
| MoE 256K export | implemented + exercised | `exports/bubba-1_785b-256k-with-moe`, `reports/hf/1_785b_with_moe_final.json`, `reports/unsloth/1_785b_with_moe_gradient_final.json` |
| Non-MoE 256K export | implemented + exercised | `exports/bubba-1_785b-256k-non-moe`, `reports/hf/1_785b_non_moe_final.json`, `reports/unsloth/1_785b_non_moe_gradient_final.json` |
| Unsloth Desktop trainability | implemented + exercised (load, LoRA, 4-bit, no-update backward) | `reports/unsloth/*`, `scripts/unsloth_gradient_check.py` |
| 65,536-token / 262,144-context contract | implemented + exercised (configuration); full 256K forward excluded | `config.json`, `tokenizer_config.json`, `reports/hf/*` |
| Essential blueprint workstreams 7.8/7.3.1/10.2/2.6/8/9.6 | implemented + exercised with reports | `reports/gnn`, `reports/compression`, `reports/eval`, `reports/serving`, `reports/data_pipeline`, `reports/release_manifest_*.json` |
