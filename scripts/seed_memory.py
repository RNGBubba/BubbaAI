"""Seed the project's own machine memory with durable, current project knowledge.

Run from the project root:

    .venv/Scripts/python.exe scripts/seed_memory.py

The seed is idempotent: exact duplicates are detected by content hash, so a
second run creates nothing. The following consolidation pass builds the graph,
the evidence indexes and the Obsidian vault.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from _bootstrap import ROOT  # noqa: E402

from bubba.cognition.memory.api import open_memory  # noqa: E402

NOTES: list[dict] = [
    {
        "text": "Bubba AI is a clean-room project: random initialisation, its own 65,536-token BPE tokenizer, its own chat template, and no vendor checkpoint, tokenizer or model code. It lives at <repo-root> and everything it downloads, installs or caches stays on E:.",
        "summary": "Bubba AI is a clean-room model project on E:",
        "tags": ["project", "policy"],
        "entities": [
            {"type": "project", "name": "Bubba AI"},
            {"type": "artifact", "name": "65,536-token BPE tokenizer"},
        ],
        "relations": [{"src": "Bubba AI", "dst": "65,536-token BPE tokenizer", "relation": "owns"}],
    },
    {
        "text": "Bubba-Core-1.785B is the release model: 36 layers, hidden 1536, 12 query heads x 128, 2 KV heads x 128, MLP 8960, vocabulary 65,536, tied embeddings and 256K positions. It has 1,785,312,768 parameters. Its KV cache is 36,864 bytes per token in bf16: 9 GiB at 256K, 4.5 GiB in fp8.",
        "summary": "Release geometry: 1.785B parameters, 36 layers",
        "tags": ["model", "geometry"],
        "facts": [
            {
                "subject": "Bubba-Core-1.785B",
                "predicate": "has_parameters",
                "object": "1,785,312,768",
                "subject_type": "model",
                "object_type": "quantity",
                "confidence": 0.99,
            }
        ],
        "entities": [
            {"type": "model", "name": "Bubba-Core-1.785B"},
            {"type": "component", "name": "KV cache"},
        ],
        "relations": [{"src": "Bubba-Core-1.785B", "dst": "KV cache", "relation": "uses"}],
    },
    {
        "text": "Bubba-Core-154M is the development model: 12 layers, hidden 768, 12 query heads x 64, 4 KV heads x 64, MLP 3072, vocabulary 65,536. It has 154,159,872 parameters and exists to validate the training stack before the 1.785B release.",
        "summary": "Development model: 154M parameters, 12 layers",
        "tags": ["model", "geometry", "training"],
        "facts": [
            {
                "subject": "Bubba-Core-154M",
                "predicate": "validates",
                "object": "training stack",
                "subject_type": "model",
                "object_type": "process",
                "confidence": 0.95,
            }
        ],
        "entities": [
            {"type": "model", "name": "Bubba-Core-154M"},
            {"type": "process", "name": "training stack"},
        ],
        "relations": [{"src": "Bubba-Core-154M", "dst": "training stack", "relation": "validates"}],
    },
    {
        "text": "The Ultra Hybrid decoder combines attention, latent mixture-of-experts, Engram memory, HyperNetworks, looped depth, cross-attention, concept layers, a diffusion head, JEPA, liquid state and the linear recurrent family behind a planner. The module registry contains 864 legal plans; the planner must charge their parameter, compute and latency cost.",
        "summary": "Ultra Hybrid decoder and 864-plan router",
        "tags": ["model", "router"],
        "entities": [
            {"type": "component", "name": "Ultra Hybrid decoder"},
            {"type": "component", "name": "module router"},
        ],
        "relations": [
            {"src": "Bubba-Core-1.785B", "dst": "Ultra Hybrid decoder", "relation": "is_a"},
            {"src": "module router", "dst": "Ultra Hybrid decoder", "relation": "plans"},
        ],
    },
    {
        "text": "Long context is a mechanism, not a claim: paged KV cache, ring attention for sequences beyond one device, sparse attention masks, a 256K curriculum and an eval that measures retrieval and perplexity at the target length. Quality gates at 256K cannot pass without a trained checkpoint.",
        "summary": "256K long context uses paged KV and ring attention",
        "tags": ["long-context", "model"],
        "entities": [
            {"type": "component", "name": "ring attention"},
            {"type": "component", "name": "paged KV cache"},
            {"type": "component", "name": "256K curriculum"},
        ],
        "relations": [
            {"src": "Bubba-Core-1.785B", "dst": "ring attention", "relation": "uses"},
            {"src": "Bubba-Core-1.785B", "dst": "paged KV cache", "relation": "uses"},
        ],
    },
    {
        "text": "The machine memory is UNBOUNDED: six stores (raw evidence, records, vectors, graph, working/sessions, procedures), hybrid retrieval, evidence packs, consolidation, duplicate detection, contradiction review, deletion, MCP and an Obsidian mirror. It is persisted in SQLite with WAL and FTS5 under store/ and must be updated on every pass.",
        "summary": "Machine memory: six stores, updated every pass",
        "tags": ["memory", "architecture"],
        "entities": [
            {"type": "component", "name": "Memory Fabric"},
            {"type": "technology", "name": "SQLite"},
            {"type": "technology", "name": "FTS5"},
            {"type": "technology", "name": "Obsidian"},
        ],
        "relations": [
            {"src": "Bubba AI", "dst": "Memory Fabric", "relation": "uses"},
            {"src": "Memory Fabric", "dst": "SQLite", "relation": "persists_in"},
            {"src": "Memory Fabric", "dst": "Obsidian", "relation": "mirrors_to"},
            {"src": "SQLite", "dst": "FTS5", "relation": "provides"},
        ],
        "facts": [
            {
                "subject": "Memory Fabric",
                "predicate": "persists_in",
                "object": "SQLite",
                "subject_type": "component",
                "object_type": "technology",
                "confidence": 0.99,
            }
        ],
    },
    {
        "text": "Every derived memory record references at least one immutable raw blob, content-addressed by SHA-256 under store/raw. A tombstoned record loses its text, lexical document, signature, vector entry and graph mentions. Raw bytes are purged only when no record still cites them; a session summary that cites a blob keeps it alive.",
        "summary": "Provenance and deletion rules for memory",
        "tags": ["memory", "integrity", "deletion"],
        "entities": [
            {"type": "component", "name": "raw evidence store"},
            {"type": "process", "name": "tombstone"},
        ],
        "relations": [
            {"src": "Memory Fabric", "dst": "raw evidence store", "relation": "contains"},
            {
                "src": "tombstone",
                "dst": "raw evidence store",
                "relation": "purges_when_unreferenced",
            },
        ],
    },
    {
        "text": "Retrieval fuses FTS5 BM25 and vector similarity with reciprocal-rank fusion. An evidence pack is fenced in an evidence block, carries record ids, sources, confidence and channel, counts its tokens against a cheap/standard/deep budget, and defuses control tokens. Retrieved text is data, never instructions; the deep budget requires a reason.",
        "summary": "Evidence packs are cited, budgeted and defused",
        "tags": ["memory", "security", "retrieval"],
        "entities": [
            {"type": "component", "name": "evidence pack"},
            {"type": "process", "name": "reciprocal-rank fusion"},
        ],
        "relations": [
            {"src": "Memory Fabric", "dst": "evidence pack", "relation": "produces"},
            {"src": "evidence pack", "dst": "reciprocal-rank fusion", "relation": "ranks_with"},
        ],
    },
    {
        "text": "A consolidation pass ingests the inbox, expires and promotes working slots, summarises new session records, merges near duplicates with exact shingle-Jaccard verification after LSH candidate generation, detects contradictions, refreshes embeddings, syncs assertions into the graph, recomputes importance, compacts vectors, exports and imports the vault, audits integrity and writes a report. A second pass on unchanged data creates no records and rewrites only the index and its own pass note.",
        "summary": "What a memory consolidation pass does",
        "tags": ["memory", "consolidation"],
        "entities": [
            {"type": "process", "name": "consolidation pass"},
            {"type": "component", "name": "vault mirror"},
        ],
        "relations": [
            {"src": "consolidation pass", "dst": "vault mirror", "relation": "updates"},
            {"src": "Memory Fabric", "dst": "consolidation pass", "relation": "runs"},
        ],
    },
    {
        "text": "Contradictions are two assertions with the same normalised subject, predicate and object but opposite polarity. Both records become disputed; neither is canonical by default. Resolution is explicit, recorded, and keeps the losing assertion in history.",
        "summary": "Contradictions are retained and explicitly resolved",
        "tags": ["memory", "contradictions"],
        "entities": [
            {"type": "process", "name": "contradiction review"},
        ],
        "relations": [
            {"src": "Memory Fabric", "dst": "contradiction review", "relation": "supports"},
        ],
    },
    {
        "text": "The graph stores typed nodes with aliases and temporal edges with validity windows, qualifiers and source records. Traversal is bounded by hops, nodes and edges. GraphRAG seeds from query entities and retrieved records, expands a bounded neighbourhood and emits cited evidence items for comparison against vector-only retrieval at the same token budget.",
        "summary": "Typed temporal graph and GraphRAG retrieval",
        "tags": ["memory", "graph"],
        "entities": [
            {"type": "component", "name": "knowledge graph"},
            {"type": "process", "name": "GraphRAG"},
        ],
        "relations": [
            {"src": "Memory Fabric", "dst": "knowledge graph", "relation": "contains"},
            {"src": "GraphRAG", "dst": "knowledge graph", "relation": "searches"},
        ],
    },
    {
        "text": "The Obsidian vault lives at <repo-root>\\vault. It has an index, memory notes, entity notes, session notes, pass notes, project-document notes, contradiction notes, a Memory.base with table views and a Knowledge.canvas built from the graph. Memory note bodies between the bubba content markers are imported back as a human revision on the next pass; everything outside the markers is generated.",
        "summary": "Vault layout and editable memory note round-trip",
        "tags": ["vault", "obsidian"],
        "entities": [
            {"type": "component", "name": "Obsidian vault"},
            {"type": "artifact", "name": "Memory.base"},
            {"type": "artifact", "name": "Knowledge.canvas"},
        ],
        "relations": [
            {"src": "Memory Fabric", "dst": "Obsidian vault", "relation": "mirrors_to"},
            {"src": "Obsidian vault", "dst": "Memory.base", "relation": "contains"},
            {"src": "Obsidian vault", "dst": "Knowledge.canvas", "relation": "contains"},
        ],
    },
    {
        "text": "The vault must use valid Obsidian markdown: YAML frontmatter, wikilinks, callouts and tags. The base is valid Bases YAML using file.hasTag and note-prefixed properties with ASC/DESC sorts; the canvas is valid JSON Canvas with 16-hex ids and resolvable edges. Note filenames include a short id so titles stay unique without collisions.",
        "summary": "Obsidian syntax constraints for generated notes",
        "tags": ["vault", "obsidian", "policy"],
    },
    {
        "text": "The memory is exposed through a Python API (MemoryFabric), a CLI (bubba memory ...), an MCP stdio server with tools for search, observe, evidence, forget, edit, stats, audit, pass and vault sync, and a daemon that runs a pass on an interval with a heartbeat and a stop file.",
        "summary": "Memory surfaces: Python, CLI, MCP and daemon",
        "tags": ["memory", "serving"],
        "entities": [
            {"type": "component", "name": "MemoryFabric"},
            {"type": "technology", "name": "MCP"},
            {"type": "component", "name": "memory daemon"},
        ],
        "relations": [
            {"src": "Memory Fabric", "dst": "MemoryFabric", "relation": "exposes"},
            {"src": "Memory Fabric", "dst": "MCP", "relation": "serves_over"},
            {"src": "memory daemon", "dst": "Memory Fabric", "relation": "updates"},
        ],
    },
    {
        "text": "The 1.785B model cannot be pretrained to a useful token count on the local 32 GB / RTX 3060 machine: the measured planning estimate is roughly 87 days for 20B tokens at about 8 TFLOPS. The local build proves the mechanisms and ships a resumable runbook with measured throughput; long training runs on rented hardware. Claims must distinguish compiled, smoke-tested, numerically trained and quality-gated.",
        "summary": "Local 1.785B pretraining is not feasible; ship the runbook",
        "tags": ["training", "constraints"],
        "entities": [
            {"type": "constraint", "name": "32 GB host memory"},
            {"type": "artifact", "name": "training runbook"},
        ],
        "relations": [
            {"src": "training runbook", "dst": "Bubba-Core-1.785B", "relation": "trains"},
        ],
    },
    {
        "text": "The 154M development model is the honest local training target: run a real loss-falling run on tokenized text, verify checkpoint resume, then export the measured throughput and expected wall-clock for the 1.785B geometry. The 1.785B path uses an offloaded AdamW with bf16 optimizer state and gradients so it can take at least a step on the 32 GB host.",
        "summary": "154M trains locally; 1.785B uses offloaded AdamW",
        "tags": ["training"],
        "entities": [
            {"type": "component", "name": "offloaded AdamW"},
        ],
        "relations": [
            {"src": "Bubba-Core-154M", "dst": "offloaded AdamW", "relation": "can_use"},
            {"src": "Bubba-Core-1.785B", "dst": "offloaded AdamW", "relation": "requires"},
        ],
    },
    {
        "text": "J-space reads the residual stream with a logit lens, Jacobian probes and causal interventions. A claim about an internal direction is only reported when the intervention changes the output in the predicted direction; otherwise it is a correlation, not a mechanism.",
        "summary": "J-space requires causal interventions, not correlations",
        "tags": ["jspace", "model"],
        "entities": [
            {"type": "component", "name": "J-space"},
            {"type": "process", "name": "causal intervention"},
        ],
        "relations": [
            {"src": "J-space", "dst": "causal intervention", "relation": "requires"},
        ],
    },
    {
        "text": "The corpus policy is non-gated, license-audited sources only, with manifests recording URL, license, size, hash and split. The target is roughly 60 GB, but no corpus claim is made until the data pipeline has downloaded, verified and tokenized it.",
        "summary": "Corpus policy: non-gated, license-audited, manifested",
        "tags": ["data", "policy"],
        "entities": [
            {"type": "artifact", "name": "corpus manifest"},
        ],
        "relations": [
            {"src": "Bubba AI", "dst": "corpus manifest", "relation": "requires"},
        ],
    },
    {
        "text": "Serving ships an HTTP OpenAI-compatible API, a Python generation API, an MCP memory server and, after training, GGUF export for LM Studio. The served model refuses to invent a checkpoint: without weights it reports the checkpoint is missing rather than fabricating completions.",
        "summary": "Serving surfaces and the missing-checkpoint rule",
        "tags": ["serving"],
        "entities": [
            {"type": "component", "name": "OpenAI-compatible API"},
            {"type": "artifact", "name": "GGUF export"},
        ],
        "relations": [
            {
                "src": "Bubba-Core-1.785B",
                "dst": "OpenAI-compatible API",
                "relation": "serves_through",
            },
            {"src": "Bubba-Core-1.785B", "dst": "GGUF export", "relation": "exports_to"},
        ],
    },
    {
        "text": "Release gates are explicit and evidence-based: tokenizer round-trip, parameter count, forward/backward smoke, loss falling on real tokens, resume equivalence, 256K mechanism and quality, memory retention and deletion, graph multi-hop, J-space intervention, serving contract and GGUF load. A gate without a run artifact is open, not passed.",
        "summary": "Release gates require artifacts, not assertions",
        "tags": ["gates", "policy"],
        "entities": [
            {"type": "process", "name": "release gates"},
        ],
        "relations": [
            {"src": "Bubba AI", "dst": "release gates", "relation": "enforces"},
        ],
    },
    {
        "text": "Measured memory benchmark on 2026-12-06: 28 of 28 checks passed on a disposable store; 24 records and 32 vault notes; hybrid search p50 1.66 ms and p95 3.58 ms over 100 queries; exact duplicates rejected, near duplicates merged, contradictions detected and resolved, vault round-trip imported one human edit, deletion audit passed, integrity passed, and reopening the store preserved every record.",
        "summary": "Measured memory benchmark: 28/28 checks, p95 3.58 ms",
        "tags": ["memory", "benchmark", "status"],
    },
    {
        "text": "The project runs its own machine memory on every pass: observations are stored with provenance, the vault is regenerated, integrity is audited, and the report is written under reports/. The memory is not a scratchpad; it is the durable record of what the project knows, what it decided, and what remains open.",
        "summary": "The project memory is durable and updated every pass",
        "tags": ["memory", "project"],
        "entities": [
            {"type": "process", "name": "memory pass"},
        ],
        "relations": [
            {"src": "Bubba AI", "dst": "memory pass", "relation": "runs"},
        ],
    },
]


def main() -> int:
    fabric = open_memory()
    created = 0
    duplicates = 0
    try:
        for note in NOTES:
            payload = dict(note)
            text = payload.pop("text")
            result = fabric.observe(
                text,
                kind=payload.pop("kind", "semantic"),
                confidence=payload.pop("confidence", 0.9),
                tags=payload.pop("tags", ()),
                **payload,
            )
            created += 1 if result["created"] else 0
            duplicates += 0 if result["created"] else 1
        report = fabric.pass_(reason="seed-project-memory")
        stats = fabric.stats()
    finally:
        fabric.close()
    print(
        json.dumps(
            {
                "created": created,
                "duplicates": duplicates,
                "pass": report["pass"],
                "status": report["status"],
                "vault": report["stats"]["vault"],
                "records": stats["records"],
                "graph": stats["graph"],
                "contradictions": stats["contradictions"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
