# Architecture

Bubba is a decoder-only language model with a gated sidecar bus, plus a separate
persistent memory system. The two are connected by `bubba/cognition/runtime.py`,
which is the only object that combines routing, retrieval and J-space capture.

## Layers

| Layer | Path | What it does |
|---|---|---|
| Core decoder | `bubba/modeling/core.py` | 36 pre-norm blocks, hidden 1536, 12 query heads / 2 KV heads, SwiGLU 8960, RMSNorm, RoPE theta 1e6, tied 65,536-token embedding |
| Attention | `bubba/modeling/attention.py`, `ring.py` | GQA with SDPA; optional sparse window (4096 + 64 global) and ring paths |
| Sidecar bus | `bubba/modeling/bus.py` | A gated residual bus. Each sidecar has a zero-initialised output projection and a per-layer `alpha`. With every gate closed the graph is bit-exact to the core |
| Sidecars | `bubba/modeling/release.py` + one module per family | `moe`, `latent_moe`, `engram`, `hypernetwork`, `looped_depth`, `cross_attention`, `concept`, `diffusion`, `jepa`, `liquid`, `recurrent` |
| Recurrent kernels | `bubba/modeling/lrc/` | GatedDeltaNet (exported), Mamba3, RWKV7, RetNet, LSTM (control) |
| HF adapter | `bubba/modeling/hf.py` | `BubbaHFConfig` / `BubbaHFForCausalLM` for Transformers and Unsloth. Needs the `model` extra |
| Memory | `bubba/cognition/memory/` | Six stores over one SQLite file plus raw blobs and a vector shard |
| Cognition | `bubba/cognition/` | Router, workspace, GraphRAG, J-space, compression, GNN experiment |
| Serving | `bubba/serving/` | HTTP server, backend protocol, smoke runner |
| Training console | `TrainWebsite/` | FastAPI + vanilla JS app that trains QLoRA adapters and exports them |

## Request path (as built)

```
prompt -> CognitiveRouter.route -> Workspace -> MemoryFabric.graphrag
       -> EvidencePack -> (prompt_block) -> model -> text
```

Only the first three steps exist in product code. `EvidencePack.prompt_block()`
has no caller today; the serving layer accepts a bare string. See
`docs/DECISIONS.md` (ADR-004) and `audit/findings/cross-links.md`.

## Data flow for a memory write

```
observe(text) -> raw blob (sha256) -> memory_record -> FTS5 index
              -> vector shard -> optional graph node/edge -> vault mirror
```

All of it happens in one transaction (`bubba/cognition/memory/api.py`).

## Invariants

1. With every gate closed, the full graph equals the dense core bit-for-bit
   (`tests/test_architecture.py`).
2. A memory citation must resolve to a raw blob id (`graph.py`, blueprint §7.6).
3. The training console never writes into `exports/`.
4. The memory store is the only writable state under `store/`.
