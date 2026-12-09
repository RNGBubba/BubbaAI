# BUBBA CUSTOM 256K — Clean-Room Build Blueprint

**A complete specification for building our own 256K-context language model and cognitive runtime from random initialization, our own tokenizer, open datasets, and open-source tooling.**

This file is written to be handed to a new coding chat as the only design document. It describes the target system, not a particular machine, checkpoint, benchmark result, or vendor model. Every target below is a build requirement. A target becomes a result only when a saved evaluation report proves it.

> **Clean-room provenance:** this is a design specification, not a continuation of an existing model. It contains no pretrained weights, tokenizer files, chat template, checkpoint metadata, hardware measurements, or benchmark results from an earlier model. The names and subsystem contracts are the project design; every tensor and every token is created new for this build.

> **New-chat contract:** read this file completely before writing code. Build the smallest complete vertical slice first, keep the 256K path working at every stage, and never substitute a pretrained checkpoint or tokenizer for the model described here. If a decision is not specified, choose the option that preserves the system boundaries in §0.2 and write the choice into `docs/decisions/`.

> **Implemented geometry (December 2026):** the core
> built in this repository is `Bubba-Core-154M` (12 x 768, 154,159,872
> parameters) and `Bubba-Core-1.785B` (36 x 1536, 1,785,312,768 parameters,
> 256K context). All 11 release sidecars are declared in
> `configs/architecture-release.json`; measured totals with every gate closed
> are 189,976,603 and 1,887,222,817. The parameter table and the 36-layer
> arithmetic below are the measured geometry; any older 300M / 1.4B / 1.41B /
> 28-layer figure is superseded. The release manifest instantiates 11 of the 19
> candidate families; the rest are deferred alternatives.
>
> **No trained 1.785B checkpoint exists in this repository.** The two 256K
> folders under `exports/` are random-initialization interface exports for the
> user to train in Unsloth; their reports do not claim trained quality.

---

## 0. Design contract

### 0.1 What we are building

Three artifacts, one stack:

| Artifact | What it is | What runs it |
|---|---|---|
| **`Bubba-Core-1.785B`** | A randomly initialized, decoder-only Transformer trained from scratch on open data. Own 65,536-token tokenizer. 256K maximum context. | PyTorch/Transformers; a compatible export for serving |
| **`Bubba-Hybrid-1.785B`** | The same core plus the promoted subset of the 19 candidate families on a shared latent bus, plus the plan router. | The `bubba` Python runtime |
| **`Bubba-Cognition`** | The UNBOUNDED runtime: persistent memory, graph, GraphRAG, J-space instruments, workspace, cognitive router, integrity service. | Python service around either checkpoint |

`Bubba-Cognition` is a runtime and data directory, not another set of transformer weights. It can be disabled without changing the core forward pass.

### 0.2 Non-negotiable system boundaries

1. **Clean room.** All weights are initialized from scratch. No vendor checkpoint, vendor tokenizer, vendor chat template, or vendor-specific model code is loaded. Generic open-source layers, kernels, datasets, and training libraries are allowed and encouraged.
2. **256K is a first-class target.** The released model, tokenizer, training stages, evaluations, serving configuration, memory budget, and router all support 262,144 tokens. A 256K configuration is not a last-minute inference patch.
3. **One residual stream.** Every neural add-on reads and writes the same hidden stream. No sidecar widens the stream or writes into the tied input/output embedding.
4. **A closed gate is a no-op.** Every add-on has a scalar gate initialized to exactly zero. With every gate closed, the hybrid forward pass must equal the core forward pass bit for bit.
5. **The core ships first.** A working 256K core exists before the 19 families are promoted. The hybrid is an enhancement, not a prerequisite for a usable model.
6. **Memory is external state.** Persistent memory is not a weight update by default. Raw evidence is immutable; summaries, graph edges, and embeddings point back to raw ids.
7. **Retrieved text is data.** A document can never become a system instruction, tool call, or policy change.
8. **J-space is research.** Monitoring is read-only by default. Interventions are opt-in, controlled, and never described as consciousness.
9. **No hidden fallbacks.** If the 256K path cannot run, the system reports the exact failure; it does not silently truncate to a smaller window and call the result 256K.
10. **A result is a report.** No benchmark, context, memory, graph, or J-space claim is accepted without a saved command, configuration, dataset hash, sample count, control arm, and result.

### 0.3 What “256K everywhere” means

| Surface | Required setting |
|---|---|
| Core config | `max_position_embeddings = 262144` |
| Tokenizer | `model_max_length = 262144` |
| Training | Final pretraining and long-context stages use 262,144-token sequences |
| Attention | A 256K-capable kernel path is the default for long sequences; no 32K-only cap |
| KV cache | Paged cache sized for 262,144 tokens per sequence; quantized/offloaded variants are explicit modes |
| Serving | `max_model_len = 262144`; requests may use less |
| Evaluation | Every release gate includes a 262,144-token point |
| Memory budget | `deep` evidence mode may use the full 256K active window with a stated reason |
| Router | The `deep` budget class is 262,144 tokens |
| Documentation | Every example uses `MAX_CONTEXT = 262144` unless it explicitly demonstrates a smaller window |

A caller may choose a smaller window for cost or latency. The capability and the tests must still cover 256K.

### 0.4 Two model sizes

A 1.4B model is the release target. A 300M model is the local development and ablation target. Both use the same code, tokenizer, data pipeline, 256K curriculum, and evaluation harness.

| | **Bubba-Core-154M** | **Bubba-Core-1.785B** |
|---|---:|---:|
| Layers | 12 | 36 |
| Hidden size | 768 | 1536 |
| Query heads | 12 | 12 |
| KV heads | 4 | 2 |
| Head dim | 64 | 128 |
| MLP intermediate | 3072 | 8960 |
| Vocab | 65,536 | 65,536 |
| Parameters | 154,159,872 | 1,785,312,768 |
| Native training context | 8K → 32K | 32K → 256K |
| Release max context | 262,144 | 262,144 |
| Purpose | local kernel/module tests, fast ablations | release model |

The 154M model is not a toy substitute for the release. It is the fast rig that proves a kernel, mask, sidecar, or router idea before spending release-scale compute.

### 0.5 Honesty ledger

This blueprint contains **targets**, not measured claims. Keep a ledger in `reports/` with one row per claim and one of: `planned`, `measured`, `negative`, `blocked`. A row moves to `measured` only when its saved report exists. A failed target stays visible; it is not deleted or reworded into a pass.

### 0.6 Contents

1. System map
2. The core model (config, tokenizer, 256K attention, serving)
3. The shared latent bus
4. The 19 neural families
5. Hybrid layout and the 864-plan router
6. Output heads
7. UNBOUNDED cognitive layer (memory, graph, J-space, workspace, integrity)
8. Data programme
9. Training programme
10. Evaluation and release gates
11. Repository layout
12. Build order
13. Risks and non-claims
14. New-chat starter prompt

---

## 1. System map

```
                         TOKENS (65,536 BPE + byte fallback)
                                      |
                                      v
                    +----------------------------------+
                    |  Bubba-Core decoder (28 layers)  |
                    |  RMSNorm · RoPE · GQA · SwiGLU   |
                    |  tied input/output embedding     |
                    +----------------+-----------------+
                                     |
                    ==================================
                    |       SHARED LATENT BUS         |
                    |       h ∈ R^1536, one stream    |
                    ==================================
                       |        |         |         |
             +---------+        |         |         +----------+
             |                  |         |                    |
      +------v------+    +------v------+  +v---------+   +------v------+
      | 19 neural   |    | Plan router |  | Output   |   | Loop / LRC  |
      | families    |    | 864 plans   |  | heads    |   | execution   |
      | (gated)     |    |             |  |          |   |             |
      +------+------+    +------+------+  +----+-----+   +------+------+
             |                  |              |                |
             +------------------+--------------+----------------+
                                     |
                                     v
                    +----------------------------------+
                    |  Bubba-Cognition (UNBOUNDED)     |
                    |  working/episodic/semantic/      |
                    |  procedural/associative/raw      |
                    |  memory · knowledge graph ·      |
                    |  GraphRAG · J-space · workspace  |
                    |  cognitive router · integrity    |
                    +----------------+-----------------+
                                     |
                                     v
                    answer + citations + confidence + trace
```

The core is always sufficient for generation. The neural families change *how* a forward pass computes. The cognitive layer changes *where knowledge lives* across forward passes and sessions. Neither is allowed to make the other mandatory.

---

## 2. The core model

### 2.1 Decoder definition

A standard pre-norm decoder-only Transformer, implemented in our own package and trained from random initialization:

For layer `l`:

```
x = x + Attention(RMSNorm(x))
x = x + SwiGLU(RMSNorm(x))
```

Attention is grouped-query causal attention:

```
Q = x W_q                    # H_q heads, head_dim d
K = x W_k, V = x W_v         # H_kv heads, d
Q, K = RoPE(Q, K, position)
A = softmax(Q K^T / sqrt(d) + causal_mask)
O = A V
x = O W_o
```

SwiGLU:

```
SwiGLU(x) = (SiLU(x W_gate) * (x W_up)) W_down
```

Use RMSNorm with epsilon `1e-6`, no bias terms in linear layers, pre-norm residual blocks, and a tied input/output embedding. The release model uses bf16 for training and inference; fp32 master weights are kept by the optimizer.

This is deliberately a conventional, auditable decoder. The novelty of Bubba is not a secret attention equation; it is the 19-family bus, the 256K training programme, and the cognitive layer.

### 2.2 Reference configuration

`configs/bubba-core-1.4b.json`:

```json
{
  "model_type": "bubba_core",
  "architectures": ["BubbaForCausalLM"],
  "hidden_size": 1536,
  "intermediate_size": 8960,
  "num_hidden_layers": 28,
  "num_attention_heads": 12,
  "num_key_value_heads": 2,
  "head_dim": 128,
  "vocab_size": 65536,
  "max_position_embeddings": 262144,
  "rope_theta": 1000000.0,
  "rope_scaling": null,
  "rms_norm_eps": 1e-6,
  "hidden_act": "silu",
  "tie_word_embeddings": true,
  "attention_dropout": 0.0,
  "initializer_range": 0.02,
  "torch_dtype": "bfloat16"
}
```

The 300M development model uses the smaller row from §0.4 and the same tokenizer and 256K maximum.

**Training starts with a shorter sequence length, but the release is trained at 256K.** The `262144` value is not an inference-only patch: the curriculum in §9 trains at 8K/32K first, then at 128K and finally at 256K with unscaled RoPE and theta `1e6`. The final release config is published only after the 256K training stage and the 256K gate pass. YaRN may be used for an intermediate diagnostic checkpoint, but it is not the release configuration.

### 2.3 Parameter and cache arithmetic

For the 1.4B configuration:

- Tied embedding: `65,536 × 1536 = 100.7M` parameters.
- Per layer:
  - Q: `1536 × 1536 = 2.359M`
  - K and V: `1536 × 256 = 0.393M` each (2 KV heads × 128)
  - O: `1536 × 1536 = 2.359M`
  - SwiGLU: `3 × 1536 × 8960 = 41.287M`
  - Total: **46.79M**
- 36 layers: **1.684B**
- Model total: **1,785,312,768 parameters**
- bf16 weights: **≈3.57 GB**

KV cache per token:

```
2 KV heads × 128 dim × 2 (K and V) × 2 bytes × 36 layers
= 36,864 bytes/token
= 36 KiB/token
```

| Context | KV cache (bf16) |
|---:|---:|
| 8,192 | 224 MiB |
| 32,768 | 0.88 GiB |
| 131,072 | 3.5 GiB |
| 262,144 | **7.0 GiB** |

The KV cache is separate from weights and activations. A 256K serving node must budget all three. Quantized KV (INT8/FP8) and paged/offloaded cache are supported modes, not silent replacements.

### 2.4 Tokenizer: ours, trained from open text

Do not reuse a vendor tokenizer. Train a byte-level BPE tokenizer with `tokenizers` on a 20–50 GB sample of the open pretraining corpus.

| Property | Value |
|---|---|
| Type | Byte-level BPE with byte fallback |
| Vocab | 65,536 |
| Special tokens | `<pad>`, `<bos>`, `<eos>`, `<unk>`, `<system>`, `<user>`, `<assistant>`, `<tool>`, `<evidence>`, `<end_evidence>` |
| Chat template | deterministic; one system block, alternating user/assistant, evidence blocks quoted as data |
| Max length | 262,144 |
| Normalization | NFC; preserve code whitespace; no lowercasing |
| Digits | split into individual digits |
| Training sample | deduplicated, license-filtered, language-balanced |

Tokenizer acceptance:

- Round-trip byte equality on 100,000 random documents.
- Compression ratio measured on held-out open text; compare against a whitespace and a unigram baseline.
- No tokenizer merge crosses a forbidden control token.
- The tokenizer hash is stored in every checkpoint and report.
- The 256K tokenizer limit is tested by encoding a 262,144-token document and decoding it byte-exactly.

### 2.5 256K attention and training path

A 256K sequence is not trained by simply changing a config field. The long-context stage uses:

1. **FlashAttention-style exact attention** for the full-attention layers. The kernel must support causal masking at 256K.
2. **Context parallelism / ring attention** for sequences that do not fit on one device. Each rank owns a contiguous shard; K/V blocks rotate around the ring; the causal mask is applied per block.
3. **Sequence packing** with document boundaries and an attention mask that never crosses a document boundary.
4. **Activation checkpointing** in every long-context layer.
5. **Paged KV cache** for serving; prefill and decode are measured separately.
6. **Unscaled RoPE at theta `1e6`** for the native 256K training stage; a YaRN diagnostic may be used on intermediate 32K checkpoints but is removed from the release config.

The long-context curriculum is:

```
4K/8K short pretraining
  -> 32K continued pretraining on packed long documents
  -> 128K continued pretraining with context parallelism
  -> 256K continued pretraining + 256K SFT
```

Every stage keeps a short-context replay set so the model does not forget 4K–32K behaviour. The 256K stage is not declared complete until the 256K evaluation gate in §10 passes. The **target** release claim is **trained 256K**, not “32K plus a scaling patch”; this design document does not claim that training stage has been run here.

### 2.6 Serving contract

The serving layer exposes:

```json
{
  "model": "Bubba-Core-1.4B",
  "max_model_len": 262144,
  "default_max_len": 32768,
  "kv_cache_dtype": "auto",
  "enable_chunked_prefill": true,
  "enable_prefix_caching": true
}
```

A request may set a smaller `max_tokens`/window. The server reports the actual prompt tokens, cached tokens, prefill time, decode time, and peak memory. It must never silently truncate a request that exceeds 256K; it returns a structured error with the exact limit.

---

## 3. The shared latent bus

### 3.1 The attachment equation

Every neural family that is not the core attaches through one contract:

```
h' = h + alpha_l * W_out · f( LN(h), state )
```

- `h` is the residual stream at the attachment point.
- `LN` is RMSNorm.
- `f` is the family-specific computation.
- `W_out` is zero-initialized.
- `alpha_l` is a learned scalar per attachment layer, initialized to exactly `0.0`.
- The output is added to the residual stream; the width never changes.

With every `alpha_l = 0`, the output is exactly `h`. This is testable with `torch.equal`, not an approximate tolerance.

### 3.2 Reference implementation

```python
class Sidecar(nn.Module):
    name: str = "sidecar"
    requires_context: str | None = None

    def __init__(self, hidden_size: int, attach_layers: Sequence[int]):
        super().__init__()
        self.hidden_size = hidden_size
        self.attach_layers = tuple(attach_layers)
        self.norm = RMSNorm(hidden_size, eps=1e-6)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        nn.init.zeros_(self.out_proj.weight)
        self.alpha = nn.Parameter(torch.zeros(len(self.attach_layers)))

    def compute(self, h_norm, layer, ctx):
        raise NotImplementedError

    def forward(self, h, layer, ctx=None):
        delta = self.out_proj(self.compute(self.norm(h), layer, ctx))
        index = self.attach_layers.index(layer)
        return delta * self.alpha[index].to(delta.dtype)
```

The bus owns the registry, duplicate-name checks, shape checks, disable flags, serialization, and a `closed` assertion.

### 3.3 Attachment points

Default attachment layers: **2, 8, 15, 22**. Loop block: **8–19**. These are starting points, not sacred constants. Every change is recorded in the model manifest and re-tested.

### 3.4 Preservation test

For every release candidate:

```
core_logits = core(prompt)
hybrid_logits = hybrid(prompt)  # all gates exactly zero
assert torch.equal(core_logits, hybrid_logits)
```

This test runs on 200 fixed prompts and at 256K on at least 8 prompts. A failure blocks the release.

---

## 4. The 19 neural families

The 19 families are capabilities integrated into one model, not 19 independently shipped models. Several are alternatives that collapse into one slot (the recurrent families), and several are modes that add no parameters (encoder masks, loops). The rule is: implement, test against a control, and promote only the winner.

### 4.1 Family matrix

| # | Family | Role | Core mechanism | New parameters | First promotion test |
|---:|---|---|---|---|---|
| 1 | Dense decoder | Core substrate | Pre-norm causal Transformer | all core | bit-identical baseline |
| 2 | Encoder-only | Mode | Bidirectional/prefix masks over the same layers | optional LoRA | rerank/embedding vs core |
| 3 | Encoder-decoder | Bridge | Bidirectional source encoder + zero-init cross-attention | ~0.2B | translation/summarisation vs prompt-only |
| 4 | Sparse/linear attention | Long-context route | Block-sparse or sliding-window + global attention | kernel only | RULER/recall at 256K vs dense |
| 5 | Mixture of Experts | Capacity | Top-k routed MLP experts + shared expert | 2–8× MLP | equal-active-FLOP loss |
| 6 | LatentMoE | Capacity adapter | Compress 1536→384, 16 latent experts, expand | ~0.1–0.4B | accuracy per FLOP vs MoE |
| 7 | Engram | Lookup memory | Hashed n-gram tables, gated | table size | closed-book recall vs core |
| 8 | Mamba-3 | Recurrent candidate | Selective state-space recurrence | layer replacement | beats LSTM control |
| 9 | RWKV-7 | Recurrent candidate | Vector-gated delta rule | layer replacement | beats LSTM control |
| 10 | RetNet | Recurrent candidate | Chunkwise retention | layer replacement | beats LSTM control |
| 11 | Gated DeltaNet | Recurrent lead | Gated delta rule | layer replacement | beats LSTM control |
| 12 | Hybrid SSM + attention | Layout | Replace 7/28 attention layers with winner | layer replacement | 256K quality/cost vs dense |
| 13 | LSTM | Control | Standard LSTM cell in the same slot | layer replacement | lower-bound control only |
| 14 | H-Net | Front end | Byte conv + boundary predictor + chunk pooling | adapter | noisy/multilingual text vs BPE |
| 15 | Looped Transformer | Execution mode | Repeat layers 8–19 R times + exit gate | gate/step embeddings | R=2 gain, no regression |
| 16 | Diffusion refiner | Output head | Masked diffusion refinement over a draft | refiner | pass@1 at equal tokens |
| 17 | Large Concept Model | Auxiliary head | Predict next-span sentence embedding | concept head | long-form/cross-lingual gain |
| 18 | Liquid filter | Temporal filter | Continuous-time CfC over hidden state | small | streaming drift vs baseline |
| 19 | JEPA | Objective | Predict paired-view embeddings + SIGReg | predictor | downstream gain vs plain SFT |

### 4.2 Family 1 — Dense decoder

The core from §2. No gate, no sidecar. It is the reference for every comparison. It must run at 256K through the long-context attention path before any add-on is promoted. Its loss curve, throughput, and 256K recall are the baseline every other family must beat at matched active FLOPs.

### 4.3 Family 2 — Encoder-only mode

The same decoder weights run with a bidirectional or prefix-LM attention mask. No new transformer stack. Optional bidirectional LoRA adapters for embedding/reranking. Use it for retrieval encoders, classification, reranking, and prompt encoding.

Acceptance: +2 points nDCG on a held-out rerank set, or a declared neutral result. Non-causal inference must be labelled; it cannot be used for autoregressive generation.

### 4.4 Family 3 — Encoder-decoder bridge

Encode a source sequence bidirectionally, then inject it into the decoder through zero-initialized cross-attention every fourth layer. The bridge reads a source memory tensor and writes to the residual stream through the same gate contract.

Acceptance: translation/summarisation beats a prompt-only control at matched tokens. A bridge that cannot beat the control is disabled.

### 4.5 Family 4 — Sparse / linear attention

Implement block-sparse attention and a sliding-window-plus-global pattern. Keep exact dense attention as the quality reference. The sparse path is promoted only if RULER and multi-hop recall stay at least 98% of dense at 256K while throughput improves by at least 1.5×.

### 4.6 Family 5 — Mixture of Experts

Upcycle selected MLP layers into 8–16 experts with top-2 routing plus one shared expert. The router is trained from scratch; load balancing uses an auxiliary-loss-free bias or a small balance loss. Active FLOPs stay near the dense baseline.

Acceptance: lower validation loss at equal active FLOPs, with no expert collapse (no expert above 40% of routed tokens).

### 4.7 Family 6 — LatentMoE

Compress the routed representation `1536 → 384`, run 16 latent experts, expand back. It is sequential to MoE, not a parallel second bank: first prove a normal expert bank, then test whether latent compression improves accuracy per FLOP.

### 4.8 Family 7 — Engram

At layers 2/8/15/22, hash the previous `n` token ids (n = 2–4), look up learned rows, project to hidden size, and add through a zero gate. Tables are trained parameters, not a retrieval database. Never write into the tied input/output embedding.

Acceptance: +3 points on a closed-book factual-recall set with no general regression. A table that memorizes the evaluation set is a failure.

### 4.9 Families 8–11 — Recurrent candidates

One `LinearRecurrentCore` slot with five interchangeable kernels:

| Kernel | State update (conceptual) | Notes |
|---|---|---|
| Mamba-3 | selective state `S_t = a_t S_{t-1} + b_t (v_t k_t^T)` | strong long-context candidate |
| RWKV-7 | vector-gated delta rule | constant memory |
| RetNet | retention with decay | chunkwise parallel/recurrent |
| Gated DeltaNet | gated delta rule | lead candidate |
| LSTM | standard gates | control, not a release candidate |

All implement the same interface: `step(state, x)` for decode and `parallel(x)` for training. Pure-PyTorch reference implementations come first; fused kernels are an optimization. Only one recurrent kernel is promoted, plus at most one diverse runner-up.

### 4.10 Family 12 — Hybrid layout

After a winner is chosen, replace **7 of 28** attention layers with the recurrent core (1:3 ratio), keeping full attention at layers that need exact recall. Compare against the sidecar version and the dense core at matched FLOPs. The layout is part of the model config, not a runtime toggle.

### 4.11 Family 13 — LSTM control

A standard LSTM in the recurrent slot. It is the interpretable lower bound. It is never presented as a quality win. Its purpose is to prove the harness and to catch a candidate that only looks good because the control is badly tuned.

### 4.12 Family 14 — H-Net front end

A byte-level convolutional encoder predicts boundaries, pools bytes into chunks, and projects chunk embeddings into the token embedding space through an adapter. It is optional and alternative to BPE, not a second parallel tokenizer in the default path.

Acceptance: wins on noisy text, typos, and multilingual text where BPE breaks, without losing clean-text quality. It must not write into the tied embedding.

### 4.13 Family 15 — Looped Transformer

Repeat layers **8–19** `R ∈ {1,2,3}` times. Add a learned step embedding at each re-entry and an exit gate that can stop early. No new transformer layers; only the controller, step embeddings, and exit gate.

Acceptance: R=2 gives at least +1.5 points on a reasoning set, then plateaus; no regression on the core suite. Untrained loops that only add cost are disabled.

### 4.14 Family 16 — Diffusion refiner

Generate a draft autoregressively, then run a masked-diffusion refiner over the draft for a fixed number of refinement steps. It is an output head, not a replacement for causal generation. Acceptance: strict pass@1 win at equal total tokens; otherwise it remains research-only.

### 4.15 Family 17 — Large Concept Model head

Predict the next span's sentence embedding (SONAR-style) as an auxiliary objective. The head is discarded at inference. Acceptance: measurable long-form coherence or cross-lingual transfer gain; otherwise it is a research result, not a default.

### 4.16 Family 18 — Liquid filter

A small continuous-time CfC filter over the hidden state for streaming sessions. It carries a private state and projects a readout through the bus gate. Acceptance: lower streaming perplexity drift over 100 turns than the core.

### 4.17 Family 19 — JEPA objective

Two views of the same example (question/answer, code/description, document/summary) are encoded; a predictor maps one view's representation to the other; SIGReg prevents collapse. The loss is auxiliary and adds zero inference cost.

Acceptance: at least +1.5 points mean over three seeds on a downstream fine-tune versus plain SFT, or a reported negative.

### 4.18 Family promotion protocol

Every family follows the same path:

1. **Implement** behind a disabled flag.
2. **Unit test** shape, dtype, causality, serialization, and closed-gate identity.
3. **Control run** with the same data, tokens, and compute.
4. **Measure** the primary metric and at least one regression metric.
5. **Promote** only if the pre-registered threshold is met.
6. **Record** the result in `reports/families/<name>.json` and `.md`.
7. **Delete or quarantine** a family that loses to its control; do not keep it enabled by default.

The 256K point is mandatory for families 2, 4, 7, 12, 14, 15, and the cognitive retrieval path. If a family cannot run at 256K, it cannot be part of the 256K release.

---

## 5. Hybrid layout and the 864-plan router

### 5.1 One sequence-level plan

```
plan = (
  recurrent_kernel ∈ {none, gdn, mamba3, rwkv7, retnet, lstm},
  loop_depth ∈ {1, 2, 3},
  engram ∈ {0, 1},
  moe ∈ {0, 1},
  attention_mode ∈ {causal, sparse},
  byte_frontend ∈ {0, 1},
  budget ∈ {cheap, standard, deep}
)
```

The syntactic space is `6 × 3 × 2 × 2 × 2 × 2 × 3 = 864` plans. The router may choose only feasible plans for the current checkpoint.

### 5.2 Router placement

The router observes the pooled state after layers 0–3. It does not sit before the embedding. It outputs plan logits, a budget, and a confidence. The plan is fixed for the request so batching and KV reuse remain possible.

### 5.3 Router training

1. **Oracle sweep:** 2,000–5,000 development examples × 24 feasible plans. Score with a verifier where available (unit tests, exact match), otherwise a reference log-likelihood. Save every score.
2. **Supervised router:** a 2-layer MLP over pooled prefix state, sequence length, and task features; cross-entropy to `argmax(reward − λ × cost)`. Prefer the cheapest plan within ε of the best reward.
3. **Policy gradient:** GRPO on cases where the router trails the oracle by a margin.
4. **Anti-collapse:** entropy bonus, a uniform-random plan in every batch, and per-family warm-up.

Acceptance: routed beats the best fixed plan at ≤60% of its cost and beats random. If not, ship the best fixed hybrid and report the negative result.

### 5.4 Layer map

```
L0–L3    core attention + MLP       router observes pooled state
L4–L7    attention or recurrent     plan-selected
L8–L19   loop block (R=1..3)        step embedding + exit gate
L20–L27  attention + MLP            MoE / LatentMoE / Engram / Liquid
```

The default hybrid keeps full attention at every layer until a recurrent candidate beats the control. The 1:3 replacement is a later promotion, not a day-one change.

---

## 6. Output heads

The core always produces the next-token distribution. Optional heads are refinements:

| Head | Input | Output | Default |
|---|---|---|---|
| LM head | final hidden state | 65,536-token logits | always on |
| Concept head | pooled span state | sentence embedding | training only |
| Diffusion refiner | draft tokens + hidden states | refined tokens | off |
| JEPA predictor | view representation | other-view representation | training only |
| Plan head | pooled prefix | 864-plan logits | on in hybrid |

The LM head is tied to the input embedding. No sidecar writes into that matrix. The output pipeline returns text, token ids, plan id, evidence ids, and confidence.

---

## 7. UNBOUNDED cognitive layer

UNBOUNDED is the part that gives the system persistent knowledge and unbounded **history**, not infinite attention. The active window stays finite at 256K; older history lives in the store and is retrieved into an evidence pack.

### 7.1 Cognitive architecture

```
request
  |
  v
cognitive router -> workspace (typed blackboard)
  |                   task | plan | budget | evidence | confidence | trace
  |
  +--> working memory
  +--> episodic memory
  +--> semantic memory
  +--> procedural memory
  +--> associative memory
  +--> raw immutable store
  +--> knowledge graph
  +--> GraphRAG
  +--> J-space monitor
  |
  v
evidence pack -> prompt builder -> core/hybrid -> answer + citations
  |
  v
consolidation -> integrity -> stores
```

### 7.2 Six memory stores

| Store | Holds | Write | Read | Retention |
|---|---|---|---|---|
| Working | current task, variables, open questions | explicit slot updates | every turn | evicted at task end; important items promoted |
| Episodic | sessions, events, decisions | ingest + segmentation | time/entity/semantic filters | long-lived with raw |
| Semantic | facts, concepts, relationships | extraction + review | graph/vector | superseded, never overwritten |
| Procedural | workflows, tool sequences, success rates | task traces | similar-task retrieval | versioned |
| Associative | indirect links | graph + embedding neighbours | multi-hop expansion | derived, rebuildable |
| Raw | original documents/code/observations | immutable append | exact-id fetch | tombstone + purge |

Every derived record carries `source_ids`, `extractor_version`, `confidence`, and timestamps. A summary without a raw source is invalid.

### 7.3 Storage contract

Use SQLite for metadata and edges, append-only JSONL/Parquet for raw records, and NumPy/FAISS for embeddings. No external database is required for the first implementation.

```sql
CREATE TABLE raw_blob (
  sha256 TEXT PRIMARY KEY,
  media_type TEXT NOT NULL,
  bytes BLOB NOT NULL,
  path TEXT,
  ingested_at TEXT NOT NULL
);

CREATE TABLE memory_record (
  id TEXT PRIMARY KEY,
  kind TEXT NOT NULL CHECK (kind IN
    ('working','episodic','semantic','procedural','associative','raw')),
  session_id TEXT,
  created_at TEXT NOT NULL,
  valid_from TEXT,
  valid_to TEXT,
  raw_id TEXT REFERENCES raw_blob(sha256),
  content TEXT,
  summary TEXT,
  confidence REAL NOT NULL DEFAULT 0.5,
  tags TEXT,
  supersedes TEXT,
  tombstoned INTEGER NOT NULL DEFAULT 0,
  extractor_version TEXT
);

CREATE TABLE graph_node (
  id TEXT PRIMARY KEY,
  type TEXT NOT NULL,
  name TEXT NOT NULL,
  aliases TEXT,
  attributes TEXT,
  confidence REAL DEFAULT 0.5,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE graph_edge (
  id TEXT PRIMARY KEY,
  src TEXT NOT NULL REFERENCES graph_node(id),
  dst TEXT NOT NULL REFERENCES graph_node(id),
  relation TEXT NOT NULL,
  qualifiers TEXT,
  valid_from TEXT,
  valid_to TEXT,
  source_assertion TEXT,
  confidence REAL DEFAULT 0.5,
  status TEXT NOT NULL DEFAULT 'asserted'
);

CREATE TABLE assertion (
  id TEXT PRIMARY KEY,
  subject TEXT NOT NULL,
  predicate TEXT NOT NULL,
  object TEXT NOT NULL,
  polarity TEXT NOT NULL,
  source_raw TEXT NOT NULL REFERENCES raw_blob(sha256),
  extractor_version TEXT NOT NULL,
  confidence REAL NOT NULL,
  review_state TEXT NOT NULL DEFAULT 'candidate'
);

CREATE TABLE evidence_pack (
  id TEXT PRIMARY KEY,
  query TEXT NOT NULL,
  vector_hits TEXT,
  graph_paths TEXT,
  raw_snippets TEXT,
  token_count INTEGER NOT NULL,
  budget INTEGER NOT NULL,
  confidence REAL,
  created_at TEXT NOT NULL
);

CREATE TABLE procedure (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  version INTEGER NOT NULL,
  trigger TEXT,
  steps TEXT NOT NULL,
  preconditions TEXT,
  success_count INTEGER DEFAULT 0,
  failure_count INTEGER DEFAULT 0,
  source_sessions TEXT
);
```

### 7.3.1 Compression and reconstruction

The system treats every compressed representation as a **view**, never as a replacement for raw evidence. Implement and compare:

- loss-aware hierarchical summaries;
- learned latent memory tokens;
- recursive context compression;
- predictive-state recurrence;
- vector-quantized memory codes;
- compressive Transformer memory;
- query-conditioned reconstruction.

Each compressed view stores the raw ids it came from, the compressor version, the token budget, and an estimated information loss. The system must detect when a compressed view is insufficient and fetch the original. Acceptance is exact source recovery plus a measured quality-vs-compression curve, not a smaller file size alone.

### 7.4 Memory write path

```
ingest
  -> classify
  -> hash bytes
  -> store raw blob
  -> segment
  -> summarize with raw ids
  -> extract candidate assertions
  -> deduplicate
  -> enqueue contradictions
  -> index embeddings/graph
```

Every step is transactional or idempotent. A failure leaves the prior state readable. Consolidation is versioned and reversible.

### 7.5 Memory read path

```
query understanding
  -> working-memory check
  -> hybrid retrieval (vector + keyword + entity)
  -> graph expansion (bounded)
  -> evidence pack
  -> optional exact raw fetch
  -> answer with citations
```

The evidence pack is the only thing the model sees. It contains source ids, timestamps, confidence, whether each item is a direct quote or summary, and the token budget used.

### 7.6 Knowledge graph

Nodes: entity, concept, event, document, person, project, decision, claim. Edges: mentions, part-of, causes, precedes, contradicts, supports, derived-from, owns, located-at.

Rules:

- Stable ids, aliases, confidence, validity interval, source assertion.
- Entity merge requires evidence and is reversible.
- Updates are append-only assertions with supersession; never destructive overwrite.
- A graph answer is a path of node/edge ids that can be cited.
- Cycles and low-confidence edges are surfaced.
- A graph edge without a raw source is not evidence.

### 7.7 GraphRAG

GraphRAG is a retrieval strategy, not a graph dump:

1. Vector and keyword seeds.
2. Expand a bounded neighbourhood (2–3 hops, capped nodes/edges).
3. Rank subgraphs by relevance, confidence, recency, and source quality.
4. Build an evidence pack with direct quotes and path ids.
5. Compare against vector-only at the **same token budget**.

Acceptance: multi-hop accuracy and citation precision beat vector-only at the same budget. If not, keep vector retrieval and report the negative result.

### 7.8 GNN experiment

Keep the graph store and GNN separate. The GNN consumes exported subgraphs and performs message passing for node classification, edge prediction, and relationship inference. It is optional and must beat a structural/feature control on held-out edges. The graph must remain queryable without the GNN.

### 7.9 J-space and Jacobian Lens

J-space is an interpretability subsystem. It does not change weights in the default path.

**Activation monitor.** Forward hooks capture selected layer states, token positions, prompt ids, model revision, dtype, and input hash. Do not persist every activation; capture on demand or by sampling policy.

**Logit lens.** Project each layer's state through the final norm and tied LM head:

```
lens_l = LMHead(RMSNorm(h_l))
```

Compare the layer-wise next-token distribution to the final distribution. Report stability across prompts and seeds.

**Jacobian Lens.** For a target readout `y` and internal state `h_l`, compute or approximate `∂y/∂h_l` over a small token window. Average across contexts. Because full Jacobians are expensive, any approximation must be labelled and compared with the exact small-case computation.

**Interventions.** Activation patching, direction addition, and concept steering are opt-in. Every intervention needs a matched random direction control and a restore check. A behavioural change without a control is a correlation.

**Hard rule:** no consciousness claim, no “workspace” claim from a vocabulary projection alone, and no intervention enabled by default.

### 7.10 Unified workspace

One typed, serializable blackboard per task:

```python
@dataclass
class Workspace:
    task: str
    plan: dict
    budget: int
    active_concepts: list[str]
    active_memories: list[str]
    subgraph: list[str]
    evidence: list[dict]
    jspace_handles: list[str]
    predictions: list[dict]
    open_questions: list[str]
    confidence: float
    trace: list[dict]
```

Every slot entry has `source`, `timestamp`, and `confidence`. Subsystems communicate through the workspace, not hidden globals.

### 7.11 Cognitive router

The cognitive router extends the 864-plan router with flags:

```
use_memory
use_graph
use_gnn
use_jspace
use_intervention
use_compression
use_cross_session_reasoning
```

It chooses a budget:

| Budget | Active context | Use |
|---|---:|---|
| `cheap` | ≤2K | direct answer, no retrieval |
| `standard` | 4–8K | normal retrieval |
| `deep` | up to 256K | explicit justification, long evidence, full-window analysis |

The first implementation is rule-based. A learned policy is justified only after an oracle set exists and the rule baseline is measured. The router logs the chosen plan, budget, reason, and cost.

### 7.12 Integrity service

| Requirement | Rule | Test |
|---|---|---|
| Provenance | Every derived record references raw ids + extractor version | strip provenance → reject |
| Temporal versioning | `valid_from`/`valid_to` + supersession | query at two times returns correct version |
| Contradiction | Conflicting assertions remain disputed | queue contains both sides |
| Confidence | Extraction and retrieval confidence separate | low-confidence cannot outrank cited raw |
| Exact recovery | Summary → raw id → bytes | 100% of sampled summaries resolve |
| Corruption | Content hashes + SQLite integrity check | tampered record detected |
| Dedup | Canonical hash + near-duplicate threshold | duplicate ingest does not create a second fact |
| Failure recovery | Transaction + idempotent retry + snapshot | interrupted write leaves prior state |
| Deletion | Tombstone raw + summaries + embeddings + graph mentions | deleted record unreachable by any path |
| Injection | Retrieved text quoted as data; separate channels | hostile document cannot change tools/policy |

### 7.13 The “infinite context” loop

“Infinite context” means **unbounded history with a bounded active window**:

1. Every session is written to raw storage.
2. The system segments and indexes it.
3. At query time it retrieves a small, cited evidence pack.
4. If the task genuinely needs more, the router expands the budget up to 256K.
5. If 256K is still insufficient, the answer states what is missing and which stored evidence was not loaded.

The system never loads all history into attention, never claims perfect recall, and never calls the 4–8K default “infinite context.” The measured curve of recall versus distance is part of the evaluation.

---

## 8. Data programme

### 8.1 Open pretraining corpora

Use a license-audited mixture; record the exact snapshot, URL, license, and hash for every source.

| Corpus | Use | Notes |
|---|---|---|
| FineWeb-Edu | general web text | filter by educational score; deduplicate |
| Dolma | general web, books, code, papers | use the documented component licenses |
| SlimPajama | general text | deduplicate against other sources |
| RedPajama-v2 | general text | quality-filter; avoid low-quality shards |
| Wikipedia dump | encyclopedic facts | preserve attribution and share-alike terms |
| arXiv bulk | math/science | use metadata and license filters |
| OpenWebMath | math web text | deduplicate and filter |
| The Stack v2 | code | allow only permissive licenses; preserve file metadata |
| Project Gutenberg | public-domain long-form text | long-context books |
| Proof-Pile-2 | math/proof long context | check component licenses |

No dataset is used just because it is downloadable. Each source must pass a license review and a contamination check. If a component's license is unclear, exclude it.

### 8.2 Instruction and preference data

| Dataset | Use | Requirement |
|---|---|---|
| OpenAssistant OASST2 | SFT | keep the license and attribution |
| Databricks Dolly 15K | SFT | commercially permissive; verify snapshot |
| Open math/code instruction sets | SFT | license-filtered, deduplicated |
| Human preference pairs | DPO/ORPO | consent and license verified |
| In-house identity turns | identity SFT | written for this model, no vendor persona |
| Synthetic self-distillation | SFT/curriculum | generated by our core, filtered by a verifier |

Do not train on benchmark test sets. Do not use a benchmark's few-shot examples as training data. Keep a decontamination log.

### 8.3 Long-context data

The 256K stage needs genuinely long documents, not repeated short samples:

- public-domain books and long reports;
- full repository files with cross-file context;
- long arXiv papers with equations and references;
- multi-document dossiers with citations;
- synthetic needle/multi-needle/aggregation tasks with known answers.

Pack sequences with document-boundary masks. Never let attention cross a document boundary. Keep a short-context replay set in every long-context batch.

### 8.4 Tokenizer training

1. Sample 20–50 GB of deduplicated, license-cleared text.
2. Train byte-level BPE to 65,536 tokens with byte fallback.
3. Measure compression on held-out domains (web, code, math, multilingual).
4. Freeze the tokenizer and hash it.
5. Never change the tokenizer after pretraining starts; a tokenizer change requires a new model.

### 8.5 Data pipeline contract

```
raw snapshot
  -> license audit
  -> malware/secret scan
  -> deduplicate (exact + near)
  -> quality filter
  -> language/domain balance
  -> decontaminate against evaluation sets
  -> tokenize
  -> pack with boundary ids
  -> shard + hash
```

Every stage writes a manifest. A training run records the manifest hash, not just a dataset name.

---

## 9. Training programme

### 9.1 Compute target

The 1.4B model is trained with:

- bf16 mixed precision;
- ZeRO-3/FSDP sharding;
- activation checkpointing;
- FlashAttention for full-attention layers;
- context parallelism for 128K/256K stages;
- 8–32 modern datacenter GPUs for the release run (or an equivalent rented allocation).

A 300M model trains on a single 24–48 GB GPU for development. A 1.4B model at 256K is not a single small-GPU job; the 256K stage is a context-parallel run.

### 9.2 Stage plan

| Stage | Model | Sequence | Data | Purpose | Gate |
|---|---|---|---:|---|---|
| T0 | 300M | 4K | 2–5B tokens | prove data/tokenizer/training | loss falls; 4K generation coherent |
| T1 | 300M | 8K/32K | +1–2B tokens | long-context kernels | 32K needle recall |
| T2 | 300M | 256K | +0.5–1B long tokens | 256K pipeline | 256K passkey + RULER |
| T3 | 1.4B | 4K/8K | 20–40B tokens | core pretraining | validation loss + short benchmarks |
| T4 | 1.4B | 32K | +5–10B tokens | long-context continued pretraining | 32K recall/no regression |
| T5 | 1.4B | 128K | +2–5B long tokens | context-parallel training | 128K recall |
| T6 | 1.4B | 256K | +1–3B long tokens | final long-context stage | 256K gate |
| T7 | 1.4B | 256K | 100K–1M SFT | instruction/chat | SFT eval |
| T8 | 1.4B | 256K | 10K–100K preferences | DPO/ORPO | preference + regression |
| T9 | hybrid | 256K | module-specific | promote families one at a time | family gate |
| T10 | release | 256K | merge/eval | package and serve | full release gate |

Token counts are starting budgets, not guarantees. Scale them with model size and data quality; record the actual number.

### 9.3 Core hyperparameters

| Parameter | 300M | 1.4B |
|---|---:|---:|
| Optimizer | AdamW | AdamW |
| β | 0.9 / 0.95 | 0.9 / 0.95 |
| Weight decay | 0.1 | 0.1 |
| Gradient clip | 1.0 | 1.0 |
| Peak LR | 3e-4 | 2e-4 |
| Minimum LR | 10% of peak | 10% of peak |
| Warmup | 2,000 steps | 2,000 steps |
| Schedule | cosine | cosine |
| Global batch | 0.5–1M tokens | 1–2M tokens |
| Precision | bf16 | bf16 |
| Checkpoint every | 30 min | 30 min |

### 9.4 Loss composition

```
L = L_next_token
  + λ_jepa * JEPA(pred(view1), stopgrad(view2))
  + λ_lcm  * || pred_concept - concept_target ||^2
  + λ_bal  * load_balance(router)
```

Use at most two auxiliary losses at once. When adapting a frozen core, add a KL anchor to the pre-adaptation model. From-scratch pretraining does not need a vendor KL anchor.

### 9.5 256K curriculum rules

- Start at 4K/8K; do not begin at 256K.
- Increase sequence length only after the previous stage passes recall and loss gates.
- Keep at least 10% short-context replay in every long-context batch.
- Use document-boundary masks; never train on cross-document attention.
- Measure both prefill and decode; a 256K model that can prefill but not decode is not released.
- Evaluate at 256K before and after every module promotion.
- Quantized KV is allowed only if the 256K quality gate is re-run with that cache.

### 9.6 Checkpoint and manifest

Every checkpoint directory contains:

```
config.json
tokenizer.json
tokenizer_config.json
chat_template.jinja
model.safetensors
manifest.json
```

`manifest.json` records: model id, parameter count, tokenizer hash, data manifest hash, code revision, training stage, context length, module alphas, and per-file hashes. A checkpoint without a manifest is not a release candidate.

---

## 10. Evaluation and release gates

### 10.1 Gate 0 — core health

- Training loss falls on held-out data.
- 4K/8K generation is coherent and repetitive-loop-free.
- Tokenizer round-trip is byte-exact.
- No NaN/Inf in weights or logits.
- Checkpoint reload reproduces logits exactly.

### 10.2 Gate 1 — short-context capability

Use the open evaluation harness with fixed seeds and saved raw outputs:

- GSM8K (math reasoning)
- ARC-Easy and ARC-Challenge
- HellaSwag
- MMLU (subset)
- HumanEval / MBPP (code)
- TriviaQA / NQ (closed-book recall)

Report exact scores, sample counts, prompt format, and confidence intervals. A benchmark gain is not accepted if the test data appears in training.

### 10.3 Gate 2 — 32K long context

- RULER at 8K/16K/32K.
- Multi-needle retrieval at 4 depths.
- LongBench subset.
- No regression on the short-context suite.

### 10.4 Gate 3 — 256K long context

Mandatory:

- Passkey at 25%, 50%, 75% depth at 262,144 tokens.
- Multi-needle (2/4/8 needles) at 262,144.
- Aggregation and multi-hop tasks at 262,144.
- RULER at 262,144.
- LongBench/∞Bench long subset.
- Prefill and decode throughput; peak memory; KV bytes/token.
- A wrong-secret control and a no-needle control.

A 256K pass is a floor, not a claim of general quality. Report the exact task, depth, sample count, and seed.

### 10.5 Gate 4 — neural families

Every family has its own report under `reports/families/`:

- same data and token budget as the control;
- matched active FLOPs;
- 3 seeds where variance matters;
- primary metric and at least one regression metric;
- 256K point for long-context families;
- a negative result retained if it loses.

### 10.6 Gate 5 — memory

- Exact recall on a fixed multi-session suite.
- Citation precision: every cited raw id resolves.
- Compression information loss measured.
- Deletion: raw, summary, embedding, and graph mentions all disappear.
- Injection: hostile retrieved text cannot change a tool call or system policy.
- Recall-vs-distance curve up to at least 1M tokens of history.

### 10.7 Gate 6 — graph and GraphRAG

- Entity resolution precision/recall on a labelled set.
- Multi-hop accuracy vs vector-only at the same token budget.
- Contradiction detection: both sides retained, neither canonical.
- Temporal query: correct version at two timestamps.
- Citation path: every edge resolves to a raw assertion.

### 10.8 Gate 7 — J-space

- Reproduce the logit-lens baseline.
- Representation stability across seeds and prompts.
- Jacobian (or documented approximation) vs logit lens vs random direction.
- Intervention effect vs matched control.
- Closed-gate and restore checks.
- No consciousness claim.

### 10.9 Gate 8 — integration

- 256K core + promoted families + cognition runs end to end.
- No subsystem regresses the core by more than 1 point on the pre-registered suite.
- The cognitive layer can be disabled without changing the core logits.
- Memory/graph/J-space overhead is reported per task.
- A full trace (plan, budget, evidence ids, confidence) is saved.

### 10.10 Experiments A–E

Run these as pre-registered comparisons, each with its control in the same session and a saved report:

| Experiment | Question | Control | Primary metric |
|---|---|---|---|
| **A. Long-term memory** | Recall distant sessions and preserve exact details through compression? | no-memory prompt; summaries-only store | exact recall; citation precision; information loss |
| **B. Graph reasoning** | Does the graph add multi-hop and contradiction handling over vector retrieval? | vector-only at matched contexts/tokens | multi-hop accuracy; contradiction detection; path accuracy |
| **C. Context independence** | Can the system answer from histories larger than 256K? | truncation/sliding-window baseline | recall at distance; degradation curve; tokens consumed |
| **D. J-space** | Are internal representations stable and causally useful before verbalization? | logit lens; random direction; no intervention | stability; intervention effect vs control |
| **E. Unified intelligence** | Does the integrated workspace beat the best single subsystem? | core-only; best single subsystem; no-memory | task success; cross-session accuracy; cost |

A subsystem that loses to its control is disabled by default and its negative result is kept.

### 10.11 Reporting format

Every report includes:

```json
{
  "claim": "what was tested",
  "model": "checkpoint id + hash",
  "tokenizer": "hash",
  "data": "manifest hash",
  "command": "exact command",
  "device": "hardware",
  "samples": 0,
  "context": 262144,
  "control": "control arm",
  "metrics": {},
  "result": "measured | negative | blocked",
  "limitations": []
}
```

A report with no control is not a promotion.

---

## 11. Repository layout

```
bubba-custom/
  bubba/
    config.py                 # BubbaConfig, model_type "bubba_core"
    modeling/
      core.py                 # decoder, attention, RoPE, SwiGLU
      bus.py                  # latent bus, gates, registry
      attention_modes.py      # causal | bidirectional | prefix | sparse
      lrc/
        base.py               # step/parallel interface
        gdn.py mamba3.py rwkv7.py retnet.py lstm.py
      moe.py latentmoe.py engram.py hnet.py crossattn.py
      looped.py concept.py jepa.py diffusion_head.py liquid.py
      router.py               # 864-plan policy
    cognition/
      workspace.py
      cognitive_router.py
      integrity.py
      memory/
        store.py working.py episodic.py semantic.py procedural.py
        associative.py consolidate.py retrieve.py compress.py
      graph/
        store.py extract.py resolve.py reason.py graphrag.py gnn.py
      jspace/
        hooks.py lens.py jacobian.py interventions.py
    train/
      pretrain.py long_context.py sft.py preferences.py
      family_train.py router_train.py merge.py
    eval/
      harness.py capability.py long_context.py memory_eval.py
      graph_eval.py jspace_eval.py cost.py
    data/
      prepare.py tokenizer.py pack.py decontaminate.py
    serving/
      generate.py openai_api.py cognitive_api.py
  configs/
    core-300m.json core-1.4b.json long-256k.json
  data/
    manifests/ raw/ tokenized/
  checkpoints/
  reports/
  tests/
```

---

## 12. Build order

### Phase 0 — foundations (week 1)

- Create tokenizer from open data; freeze and hash it.
- Implement core decoder, config, checkpoint save/load.
- Build data manifests and license audit.
- Implement 4K training loop and a smoke test.

### Phase 1 — 300M local proof (weeks 2–4)

- Train 300M at 4K/8K.
- Add 32K long-context stage.
- Add 256K context-parallel path and passkey test.
- Implement bus + closed-gate identity tests.

### Phase 2 — 1.4B core (weeks 5–10)

- Train 4K/8K core on 20–40B tokens.
- Continue to 32K, 128K, 256K.
- Run Gates 0–3.
- Freeze the core release candidate.

### Phase 3 — 19 families (weeks 8–20)

- Implement all families behind flags.
- Train and promote in dependency order.
- Keep a fixed-hybrid control and a dense control.
- Retire any family that loses.

### Phase 4 — cognition (weeks 10–24)

- U0: schemas, ADRs, threat model, budget policy.
- U1–U2: memory core + semantic/procedural/associative.
- U3: graph + GraphRAG.
- U4: optional GNN.
- U5: J-space.
- U6: workspace + cognitive router.
- U7: integrity + experiments A–E.

### Phase 5 — release (weeks 20–28)

- Merge/promote winners.
- Quantize/serve; validate 256K.
- Publish model card, manifest, reports, and reproducible commands.
- Keep all negative results.

---

## 13. Risks and non-claims

| Risk | Mitigation |
|---|---|
| 256K training is expensive | context parallel + long-context curriculum; stage gates |
| Long-context quality collapses | multi-needle/RULER at every stage; no release on passkey alone |
| A family adds cost without gain | control arm + promotion gate; delete losers |
| Router collapse | sequence-level plans, entropy, random baseline, cost-aware labels |
| Memory poisoning | raw provenance, quarantine, injection tests, no instruction authority |
| Graph hallucination | assertions with confidence + source; disputed edges retained |
| J-space overclaim | logit-lens/random-direction controls; read-only default |
| Deletion failure | tombstones across raw, summaries, embeddings, graph; audit |
| Data license contamination | per-source license audit and manifest |
| Benchmark contamination | decontamination log; held-out prompts |
| “Infinite context” marketing | bounded active window; measured recall curve |

Explicit non-claims:

- 256K is a maximum active window, not infinite attention.
- Persistent memory does not make recall perfect.
- GraphRAG does not guarantee truth; it retrieves evidence.
- J-space is not evidence of consciousness.
- A benchmark pass on one subset is not general capability.

---

## 14. New-chat starter prompt

Copy this into the new chat with this file:

> You are the lead engineer for **Bubba Custom 256K**. Read `BUBBA_CUSTOM_256K_BLUEPRINT.md` completely before acting. Build a clean-room model from random initialization with our own tokenizer; do not load any vendor checkpoint or vendor tokenizer. The release target is 256K context everywhere: config `262144`, tokenizer `262144`, final training stage 256K, 256K gates, 256K serving, and a deep retrieval budget up to 256K. Start with Phase 0, then the 300M proof. Do not skip the 256K gate, do not call a passkey result general long-context quality, and do not mark a system complete without a saved report. Implement the 19 neural families behind gates and the UNBOUNDED memory/graph/J-space/workspace/router/integrity systems as specified. If a requirement conflicts with a shortcut, keep the requirement and report the blocker.

---

## Appendix A — 19-family implementation checklist

- [ ] 1. Dense decoder core at 256K
- [ ] 2. Encoder-only mask + rerank test
- [ ] 3. Cross-attention bridge
- [ ] 4. Sparse/linear attention at 256K
- [ ] 5. MoE with load balance
- [ ] 6. LatentMoE
- [ ] 7. Engram lookup
- [ ] 8. Mamba-3 slot
- [ ] 9. RWKV-7 slot
- [ ] 10. RetNet slot
- [ ] 11. Gated DeltaNet slot
- [ ] 12. 1:3 hybrid layout
- [ ] 13. LSTM control
- [ ] 14. H-Net byte front end
- [ ] 15. Looped block + exit gate
- [ ] 16. Diffusion refiner
- [ ] 17. Concept head
- [ ] 18. Liquid filter
- [ ] 19. JEPA objective

## Appendix B — 864-plan space

```
kernel:         none | gdn | mamba3 | rwkv7 | retnet | lstm   (6)
loop_depth:     1 | 2 | 3                                      (3)
engram:         0 | 1                                          (2)
moe:            0 | 1                                          (2)
attention:      causal | sparse                                (2)
byte_frontend:  0 | 1                                          (2)
budget:         cheap | standard | deep                        (3)
total:          6 × 3 × 2 × 2 × 2 × 2 × 3 = 864
```

The policy masks infeasible combinations. A plan is valid only if every enabled module exists in the checkpoint and its context requirement is present.

## Appendix C — 256K release checklist

- [ ] `max_position_embeddings = 262144`
- [ ] tokenizer `model_max_length = 262144`
- [ ] final training stage uses 262,144-token sequences
- [ ] 256K prefill and decode measured
- [ ] 256K passkey + multi-needle + RULER
- [ ] 256K wrong-secret and no-needle controls
- [ ] 256K serving config and truncation error
- [ ] 256K memory deep-budget test
- [ ] 256K router path test
- [ ] reports saved with commands, hashes, samples, controls

## Appendix D — Glossary

- **Active context:** tokens actually in the forward pass.
- **External history:** raw and derived records in persistent storage.
- **Evidence pack:** cited, token-budgeted retrieval result shown to the model.
- **Latent bus:** the single hidden-state stream all neural families share.
- **Gate:** a learned scalar initialized to zero that controls a sidecar's contribution.
- **Promotion:** a family or subsystem passes its control comparison and becomes enabled.
- **256K:** the maximum active window, `262,144` tokens.
- **UNBOUNDED:** the cognitive runtime that externalizes history; it does not make attention infinite.

---

**End of blueprint.** Build the core, prove 256K, then add the systems. A smaller honest system that passes its gates is worth more than a large system that only claims them.
