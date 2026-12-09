"""A measured, end-to-end memory benchmark on a disposable store.

It is not a microbenchmark of one function. It builds a small world, observes it,
runs real consolidation passes, retrieves under budgets, edits a vault note,
forgets a record, reopens the store and audits the result. Numbers are produced
by running it; nothing is estimated.

Run: ``bubba memory bench``. The report lands in ``reports/memory_bench.json``.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from ...config import ProjectPaths
from ...util import atomic_write_text, now_iso
from .api import MemoryFabric
from .config import MemoryConfig
from .vault_mirror import CONTENT_END, _parse_frontmatter

FIXTURES: list[dict[str, Any]] = [
    {
        "text": "Bubba is a clean-room language-model project. It trains a 1.785B parameter decoder from random initialisation on local hardware.",
        "kind": "semantic",
        "tags": ["project"],
        "summary": "Bubba trains a 1.785B decoder from scratch",
        "entities": [
            {"type": "project", "name": "Bubba"},
            {"type": "component", "name": "Memory Fabric"},
        ],
        "relations": [
            {
                "src": "Bubba",
                "dst": "Memory Fabric",
                "relation": "uses",
                "src_type": "project",
                "dst_type": "component",
            }
        ],
        "facts": [
            {
                "subject": "Bubba",
                "predicate": "uses",
                "object": "Memory Fabric",
                "subject_type": "project",
                "object_type": "component",
                "confidence": 0.85,
            }
        ],
    },
    {
        "text": "The memory fabric persists records in SQLite with WAL and FTS5 for lexical search.",
        "kind": "semantic",
        "tags": ["memory", "sqlite"],
        "summary": "Memory uses SQLite WAL and FTS5",
        "entities": [
            {"type": "component", "name": "Memory Fabric"},
            {"type": "technology", "name": "SQLite"},
            {"type": "technology", "name": "FTS5"},
        ],
        "relations": [
            {
                "src": "Memory Fabric",
                "dst": "SQLite",
                "relation": "persists_in",
                "src_type": "component",
                "dst_type": "technology",
            },
            {
                "src": "SQLite",
                "dst": "FTS5",
                "relation": "provides",
                "src_type": "technology",
                "dst_type": "technology",
            },
        ],
        "facts": [
            {
                "subject": "Memory Fabric",
                "predicate": "persists_in",
                "object": "SQLite",
                "subject_type": "component",
                "object_type": "technology",
                "confidence": 0.9,
            }
        ],
    },
    {
        "text": "The memory fabric persists records in SQLite with WAL and FTS5 for lexical search today.",
        "kind": "semantic",
        "tags": ["memory"],
    },
    {
        "text": "The Obsidian vault mirrors memory records as notes with frontmatter and wikilinks.",
        "kind": "semantic",
        "tags": ["vault", "obsidian"],
        "entities": [
            {"type": "component", "name": "Memory Fabric"},
            {"type": "technology", "name": "Obsidian"},
        ],
        "relations": [
            {
                "src": "Memory Fabric",
                "dst": "Obsidian",
                "relation": "mirrors_to",
                "src_type": "component",
                "dst_type": "technology",
            }
        ],
    },
    {
        "text": "The Obsidian vault mirrors memory records as notes with frontmatter, wikilinks and a base.",
        "kind": "semantic",
        "tags": ["vault"],
    },
    {
        "text": "Working memory holds short-lived session slots and expires them after a time to live.",
        "kind": "semantic",
        "tags": ["memory"],
    },
    {
        "text": "Consolidation merges near-duplicate records and supersedes the duplicate instead of deleting evidence.",
        "kind": "semantic",
        "tags": ["memory"],
    },
    {
        "text": "A contradiction is two assertions with the same subject, predicate and object but opposite polarity.",
        "kind": "semantic",
        "tags": ["memory"],
    },
    {
        "text": "Raw evidence is content addressed by SHA-256 and never rewritten.",
        "kind": "semantic",
        "tags": ["memory"],
    },
    {
        "text": "The evidence pack fences retrieved text and defuses control tokens so retrieved data cannot issue instructions.",
        "kind": "semantic",
        "tags": ["memory", "security"],
    },
    {
        "text": "The vector index is an append-only float32 shard searched with a memory map.",
        "kind": "semantic",
        "tags": ["memory"],
    },
    {
        "text": "GraphRAG seeds a bounded traversal from query entities and retrieved records.",
        "kind": "semantic",
        "tags": ["memory", "graph"],
    },
    {
        "text": "The tokenizer is trained from scratch with a 65,536 token byte-pair vocabulary.",
        "kind": "semantic",
        "tags": ["tokenizer"],
    },
    {
        "text": "Long context uses a paged KV cache, ring attention and a 256K training curriculum.",
        "kind": "semantic",
        "tags": ["long-context"],
    },
    {
        "text": "The router plans over 864 module combinations and must charge their cost.",
        "kind": "semantic",
        "tags": ["router"],
    },
    {
        "text": "J-space reads residual stream directions with a logit lens and causal interventions.",
        "kind": "semantic",
        "tags": ["jspace"],
    },
    {
        "text": "The 154M development model validates the training stack before the 1.785B release.",
        "kind": "semantic",
        "tags": ["training"],
    },
    {
        "text": "Provenance requires every derived record to reference at least one raw blob.",
        "kind": "semantic",
        "tags": ["memory", "integrity"],
    },
    {
        "text": "Deletion tombstones the record, removes lexical and vector entries, and purges unreferenced raw bytes.",
        "kind": "semantic",
        "tags": ["memory", "deletion"],
    },
    {
        "text": "The training runbook reports measured throughput and resume instructions.",
        "kind": "semantic",
        "tags": ["training"],
    },
    {
        "text": "Bubba does not use the Memory Fabric.",
        "kind": "semantic",
        "tags": ["dispute"],
        "facts": [
            {
                "subject": "Bubba",
                "predicate": "uses",
                "object": "Memory Fabric",
                "subject_type": "project",
                "object_type": "component",
                "polarity": -1,
                "confidence": 0.6,
            }
        ],
    },
]

QUERIES: list[tuple[str, tuple[str, ...]]] = [
    ("SQLite WAL FTS5", ("sqlite",)),
    ("Obsidian vault frontmatter wikilinks", ("obsidian",)),
    ("control tokens evidence instructions", ("control token", "evidence")),
    ("ring attention 256K curriculum", ("ring attention", "256k")),
    ("tombstone deletion purge raw", ("tombstone", "deletion")),
]

LINK_RE = re.compile(r"\[\[([^\]|#]+)")


def _report_dir() -> Path:
    return Path(ProjectPaths.from_env().reports)


def _write_reports(result: dict[str, Any], reports_dir: Path | None = None) -> str:
    reports_dir = Path(reports_dir or _report_dir())
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / "memory_bench.json"
    atomic_write_text(path, json.dumps(result, indent=2, sort_keys=True) + "\n")
    lines = [
        "# Memory benchmark",
        "",
        f"- generated: {result['generated_at']}",
        f"- result: **{'PASS' if result['ok'] else 'FAIL'}**",
        f"- elapsed: {result['metrics']['elapsed_seconds']:.2f}s",
        f"- records: {result['metrics']['records']}",
        f"- notes: {result['metrics']['vault_notes']}",
        f"- search p50/p95: {result['metrics']['search_p50_ms']:.2f} / "
        f"{result['metrics']['search_p95_ms']:.2f} ms",
        "",
        "| Check | Result |",
        "|---|---|",
    ]
    for name, passed in result["checks"].items():
        lines.append(f"| {name} | {'PASS' if passed else 'FAIL'} |")
    lines.extend(["", "## Details", "", "```json"])
    lines.append(json.dumps(result["details"], indent=2, sort_keys=True))
    lines.extend(["```", ""])
    (reports_dir / "memory_bench.md").write_text("\n".join(lines), encoding="utf-8")
    return str(path)


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


def _vault_validation(fabric: MemoryFabric) -> dict[str, Any]:
    vault = Path(fabric.config.vault)
    base_path = vault / "Memory.base"
    canvas_path = vault / "Knowledge.canvas"
    index_path = vault / "00-Index" / "Project Index.md"
    notes = list(vault.rglob("*.md"))
    memory_notes = list((vault / "01-Memory").glob("*.md"))
    stems = {path.stem for path in notes}
    allowed = stems | {"Memory.base", "Knowledge.canvas"}
    frontmatter_ok = 0
    for path in memory_notes:
        fields, _ = _parse_frontmatter(path.read_text(encoding="utf-8"))
        if fields.get("bubba_id") and isinstance(fields.get("tags"), list):
            frontmatter_ok += 1
    broken: list[str] = []
    for path in notes:
        if path.parent.name == "05-Project":
            continue
        text = path.read_text(encoding="utf-8")
        for target in LINK_RE.findall(text):
            if target.strip().startswith("_"):
                continue
            if target.strip() not in allowed:
                broken.append(f"{path.name} -> {target.strip()}")
    canvas_ok = False
    node_files: list[str] = []
    if canvas_path.exists():
        payload = json.loads(canvas_path.read_text(encoding="utf-8"))
        nodes = payload.get("nodes", [])
        edges = payload.get("edges", [])
        ids = [node.get("id") for node in nodes]
        ids_ok = all(
            isinstance(node_id, str) and re.fullmatch(r"[0-9a-f]{16}", node_id) for node_id in ids
        )
        edges_ok = all(edge.get("fromNode") in ids and edge.get("toNode") in ids for edge in edges)
        node_files = [
            node["file"] for node in nodes if node.get("type") == "file" and "file" in node
        ]
        files_ok = all((vault / relative).exists() for relative in node_files)
        canvas_ok = bool(ids_ok and edges_ok and files_ok)
    base_ok = base_path.exists() and "file.hasTag(" in base_path.read_text(encoding="utf-8")
    index_text = index_path.read_text(encoding="utf-8") if index_path.exists() else ""
    return {
        "notes": len(notes),
        "memory_notes": len(memory_notes),
        "frontmatter_ok": frontmatter_ok == len(memory_notes) and bool(memory_notes),
        "links_ok": not broken,
        "broken_links": broken[:20],
        "canvas_ok": canvas_ok,
        "canvas_file_nodes": len(node_files),
        "base_ok": base_ok,
        "index_ok": "![[Memory.base]]" in index_text,
    }


def run_benchmark(keep: bool = False, reports_dir: Path | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    base = Path(tempfile.mkdtemp(prefix="bubba-memory-bench-"))
    config = MemoryConfig.from_paths(ProjectPaths.from_env(base))
    fabric = MemoryFabric(config)
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    metrics: dict[str, Any] = {}
    try:
        ingest_started = time.perf_counter()
        created: list[str] = []
        for fixture in FIXTURES:
            payload = dict(fixture)
            result = fabric.observe(
                payload.pop("text"),
                tags=payload.pop("tags", ()),
                **payload,
            )
            if result["created"]:
                created.append(result["record_id"])
        duplicate = fabric.observe(FIXTURES[1]["text"], kind="semantic", tags=["duplicate"])
        ingest_seconds = time.perf_counter() - ingest_started
        checks["exact_duplicate_detected"] = duplicate["duplicate"] and not duplicate["created"]
        details["exact_duplicate"] = duplicate

        session_id = fabric.start_session(label="bench", meta={"purpose": "benchmark"})
        fabric.put_working(session_id, "current_task", "validate the memory fabric")
        fabric.put_working(session_id, "budget", {"tokens": 8192})
        fabric.end_session(session_id)

        first_pass = fabric.pass_(reason="bench")
        details["first_pass"] = first_pass
        checks["pass_ok"] = first_pass["status"] == "ok"
        checks["near_duplicates_merged"] = int(first_pass["stats"]["merged"]) >= 1
        checks["working_promoted"] = int(first_pass["stats"]["working_promoted"]) >= 1
        checks["sessions_summarized"] = int(first_pass["stats"]["sessions_summarized"]) >= 1
        checks["contradiction_detected"] = int(first_pass["stats"]["contradictions"]) >= 1
        checks["embeddings_refreshed"] = int(first_pass["stats"]["embeddings_refreshed"]) > 0
        checks["vault_written"] = int(first_pass["stats"]["vault"].get("changed", 0)) > 0

        open_contradictions = fabric.contradictions()
        checks["contradiction_reviewable"] = len(open_contradictions) >= 1
        if open_contradictions:
            resolved = fabric.resolve_contradiction(
                open_contradictions[0]["id"],
                "The positive assertion has the stronger source; retain it and keep the dispute in history.",
            )
            checks["contradiction_resolved"] = resolved["status"] == "resolved"
            checks["contradiction_queue_empty"] = not fabric.contradictions()

        graph_nodes = fabric.graph.nodes(limit=500)
        bubba_node = fabric.graph.resolve("Bubba")
        checks["graph_entities"] = bubba_node is not None and len(graph_nodes) >= 5
        if bubba_node:
            subgraph = fabric.graph.traverse([bubba_node], max_hops=2)
            names = {node["name"] for node in subgraph["nodes"]}
            details["graph_names"] = sorted(names)
            checks["graph_multihop"] = "SQLite" in names
        else:
            checks["graph_multihop"] = False

        latencies: list[float] = []
        search_expectations: list[dict[str, Any]] = []
        for query, expected in QUERIES:
            for _ in range(3):
                fabric.search(query, limit=10)
            query_latencies = []
            for _ in range(20):
                start = time.perf_counter()
                hits = fabric.search(query, limit=10)
                query_latencies.append((time.perf_counter() - start) * 1000.0)
            latencies.extend(query_latencies)
            found = any(
                any(
                    term in (hit["content"] + " " + (hit["summary"] or "")).lower()
                    for term in expected
                )
                for hit in hits[:5]
            )
            search_expectations.append({"query": query, "found_in_top5": found, "hits": len(hits)})
        checks["search_quality"] = all(item["found_in_top5"] for item in search_expectations)
        details["search"] = search_expectations
        metrics["search_p50_ms"] = _percentile(latencies, 0.50)
        metrics["search_p95_ms"] = _percentile(latencies, 0.95)
        metrics["search_queries"] = len(latencies)

        pack = fabric.pack("How does Bubba persist memory?", budget="cheap")
        checks["evidence_budget"] = pack.tokens <= 2048
        checks["evidence_cited"] = all(item.source_ids for item in pack.items)
        checks["evidence_defused"] = (
            "<system>" not in pack.rendered and "<tool>" not in pack.rendered
        )
        details["evidence"] = {
            "tokens": pack.tokens,
            "items": len(pack.items),
            "graph_items": sum(1 for item in pack.items if item.kind == "graph"),
            "confidence": pack.confidence,
            "first_line": pack.rendered.splitlines()[0],
        }

        before_records = fabric.records.stats()["records"]
        second_pass = fabric.pass_(reason="bench-idempotency")
        after_records = fabric.records.stats()["records"]
        details["second_pass"] = {
            "status": second_pass["status"],
            "merged": second_pass["stats"]["merged"],
            "working_promoted": second_pass["stats"]["working_promoted"],
            "sessions_summarized": second_pass["stats"]["sessions_summarized"],
            "records_before": before_records,
            "records_after": after_records,
            "vault_changed": second_pass["stats"]["vault"].get("changed"),
        }
        checks["pass_idempotent"] = (
            second_pass["stats"]["merged"] == 0
            and second_pass["stats"]["working_promoted"] == 0
            and second_pass["stats"]["sessions_summarized"] == 0
            and after_records == before_records
        )
        checks["vault_idempotent"] = int(second_pass["stats"]["vault"].get("changed", 99)) <= 2

        targets = fabric.search("control tokens evidence", limit=1)
        checks["vault_roundtrip"] = False
        if targets:
            target = targets[0]
            record = fabric.records.require(target["record_id"])
            stem = fabric.vault._memory_stem(record)
            note_path = Path(fabric.config.vault) / "01-Memory" / f"{stem}.md"
            if note_path.exists():
                text = note_path.read_text(encoding="utf-8")
                addition = "> The vault round-trip appended this sentence."
                edited = text.replace(CONTENT_END, addition + "\n" + CONTENT_END, 1)
                atomic_write_text(note_path, edited)
                imported = fabric.vault.import_edits()
                updated = fabric.records.require(target["record_id"])
                checks["vault_roundtrip"] = (
                    imported == 1 and "vault round-trip" in updated["content"]
                )
                details["vault_roundtrip"] = {
                    "imported": imported,
                    "record_id": target["record_id"],
                    "revision": updated["revision"],
                }

        # A fresh record has a private raw blob: this is the purge guarantee.
        # A record cited by a session summary shares its blob, so bytes survive
        # until every citing derived record is forgotten.
        disposable = fabric.observe(
            "Disposable deletion target: an ephemeral note about nothing durable.",
            kind="episodic",
            tags=["deletion-test"],
        )
        forget_id = disposable["record_id"]
        forgotten = fabric.forget(forget_id)
        details["forget"] = forgotten
        checks["forget"] = (
            forgotten["audit"]["ok"]
            and bool(forgotten["raw_purged"])
            and not any(
                hit["record_id"] == forget_id for hit in fabric.search("Disposable deletion target")
            )
        )
        fabric.export_vault()

        vault_checks = _vault_validation(fabric)
        details["vault"] = vault_checks
        checks["vault_links"] = vault_checks["links_ok"]
        checks["vault_frontmatter"] = vault_checks["frontmatter_ok"]
        checks["vault_canvas"] = vault_checks["canvas_ok"]
        checks["vault_base"] = vault_checks["base_ok"]
        checks["vault_index"] = vault_checks["index_ok"]
        metrics["vault_notes"] = vault_checks["notes"]
        metrics["canvas_file_nodes"] = vault_checks["canvas_file_nodes"]

        audit = fabric.audit()
        checks["integrity"] = audit["ok"]
        details["integrity"] = {
            "ok": audit["ok"],
            "checks": {name: bool(value.get("ok")) for name, value in audit["checks"].items()},
            "contradictions_open": audit["contradictions_open"],
        }

        stats_before = fabric.stats()
        fabric.close()
        reopened = MemoryFabric(config)
        stats_after = reopened.stats()
        persistence_hits = reopened.search("SQLite WAL FTS5", limit=5)
        checks["persistence"] = (
            stats_after["records"] == stats_before["records"]
            and bool(persistence_hits)
            and reopened.lexical.document_count() == stats_before["lexical_documents"]
        )
        details["persistence"] = {
            "records_before": stats_before["records"],
            "records_after": stats_after["records"],
            "hits": len(persistence_hits),
        }
        metrics["records"] = stats_after["records"]
        metrics["graph_nodes"] = stats_after["graph"]["nodes"]
        metrics["graph_edges"] = stats_after["graph"]["edges"]
        metrics["raw_blobs"] = stats_after["raw"]["blobs"]
        metrics["passes"] = stats_after["passes"]
        metrics["ingest_seconds"] = ingest_seconds
        metrics["records_per_second"] = len(created) / max(ingest_seconds, 1e-9)
        reopened.close()
    finally:
        if not keep:
            shutil.rmtree(base, ignore_errors=True)
    metrics["elapsed_seconds"] = time.perf_counter() - started
    result = {
        "ok": bool(checks) and all(checks.values()),
        "generated_at": now_iso(),
        "checks": checks,
        "details": details,
        "metrics": metrics,
        "workspace": str(base) if keep else None,
    }
    result["report"] = _write_reports(result, reports_dir)
    return result


if __name__ == "__main__":
    outcome = run_benchmark()
    print(json.dumps(outcome, indent=2, sort_keys=True))
    raise SystemExit(0 if outcome["ok"] else 1)
