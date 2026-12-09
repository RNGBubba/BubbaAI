# Decision log

One short record per irreversible choice. Newest last. Format: context,
decision, consequence.

## ADR-001 — 262,144 positions, unvalidated

**Context.** The blueprint asks for 256K context. The machine has one 12 GB card.
**Decision.** Configure `max_position_embeddings=262144` and accept it in the
tokenizer and the serving limits, but do not claim a validated 262,144-token
forward.
**Consequence.** Every document must repeat the caveat. A full-context test
needs a bigger card or a rented one.

## ADR-002 — `use_cache: false` in the exported HF path

**Context.** The exported `modeling_bubba.py` recomputes the prefix per token.
**Decision.** Keep it. The native `BubbaForCausalLM.generate` has its own KV
cache, but the exported graph does not.
**Consequence.** The export is correct and slow. Serving latency is dominated by
prefix recompute (audit `AI-10`, `FS-05`).

## ADR-003 — GGUF is core-only

**Context.** Stock llama.cpp cannot express the gated bus, the MoE routing or the
liquid/recurrent sidecars.
**Decision.** Export a dense 36-block Llama layout and label it core-only in
`export.json` and the UI.
**Consequence.** The GGUF is not a faithful export. A faithful one needs a C++
architecture port.

## ADR-004 — Memory is not wired into inference yet

**Context.** `EvidencePack.prompt_block()` has no caller; `CognitionRuntime` is
constructed only in tests.
**Decision.** Record the gap rather than fake a pipeline. The fix is a real
chat endpoint that inserts the pack, tracked in `audit/fix-plan.md`.
**Consequence.** The product cannot yet answer with citations. Do not claim it.

## ADR-005 — Nine sidecars without MoE, eleven with MoE

**Context.** The release manifest lists eleven modules; the non-MoE export ships
nine.
**Decision.** Ship both folders and state the difference in the README.
**Consequence.** The non-MoE folder's `parameter_budget` metadata must describe
nine sidecars, not eleven (audit `FS-02`).

## ADR-006 — Two Python environments, 3.12 is supported

**Context.** `.venv` runs 3.15.2; `.venv-unsloth` runs 3.12.10; the exports stamp
`transformers_version: 5.5.4`.
**Decision.** Support 3.12 (`.python-version`), keep 3.15 working for the library
tests, and lock dependencies in `requirements.lock`.
**Consequence.** A fresh install must use 3.12 for the model stack.

## ADR-007 — No auth on the local console

**Context.** `TrainWebsite` binds loopback and is used by one person.
**Decision.** No login, no Host allowlist. Accepted risk, recorded in
`audit/consolidated-findings.md`.
**Consequence.** The console must never bind a non-loopback interface. If that
changes, this decision is void.
