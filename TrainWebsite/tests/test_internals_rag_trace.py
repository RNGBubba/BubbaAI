"""Tests for the Graph RAG trace recorder (internals Phase 2).

Every test builds its own store under ``tmp_path`` with the memory package and
passes it as ``source=``. Nothing here opens ``<repo-root>/store``, and
``config.DATA`` is pointed at the temporary folder so no trace record lands in
``TrainWebsite/data``.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TRAINWEBSITE = ROOT / "TrainWebsite"
for entry in (str(TRAINWEBSITE), str(ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from app import config  # noqa: E402
from trainer import rag_trace  # noqa: E402

from bubba.cognition.memory.api import MemoryFabric  # noqa: E402
from bubba.cognition.memory.config import MemoryConfig  # noqa: E402
from bubba.cognition.memory.graphrag import GraphRAG  # noqa: E402
from bubba.config import ProjectPaths  # noqa: E402

OBSERVATIONS = [
    (
        "The machine memory keeps every observation in the raw store as a content-addressed blob.",
        [{"name": "Memory Fabric", "type": "component"}],
        [],
    ),
    (
        "Memory Fabric persists in SQLite, and the memory graph is a retrieval aid over records.",
        [{"name": "SQLite", "type": "technology"}, {"name": "memory graph", "type": "component"}],
        [{"src": "Memory Fabric", "dst": "SQLite", "relation": "persists_in"}],
    ),
    (
        "The memory graph stores typed nodes with aliases and temporal edges.",
        [{"name": "memory graph", "type": "component"}, {"name": "typed nodes", "type": "concept"}],
        [{"src": "memory graph", "dst": "typed nodes", "relation": "contains"}],
    ),
    (
        "An evidence pack fuses lexical and vector hits, so memory retrieval "
        "never depends on one channel.",
        [{"name": "evidence pack", "type": "component"}],
        [{"src": "evidence pack", "dst": "Memory Fabric", "relation": "feeds"}],
    ),
]

QUERY = "memory"


def _paths(root: Path) -> ProjectPaths:
    store = root / "store"
    return ProjectPaths(
        root=root,
        store=store,
        raw=store / "raw",
        tokenized=root / "data" / "tokenized",
        data=root / "data",
        manifests=root / "data" / "manifests",
        checkpoints=root / "checkpoints",
        reports=root / "reports",
        docs=root / "docs",
        vault=root / "vault",
        inbox=root / "inbox",
        cache=root / ".cache",
    )


def _build_store(root: Path, observations=OBSERVATIONS) -> Path:
    paths = _paths(root)
    fabric = MemoryFabric(MemoryConfig.from_paths(paths))
    try:
        for text, entities, relations in observations:
            fabric.observe(text, entities=entities, relations=relations)
    finally:
        fabric.close()
    return paths.store


@pytest.fixture()
def store(tmp_path, monkeypatch):
    """A small closed store; ``config.DATA`` points at the temporary folder."""

    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    return _build_store(root)


@pytest.fixture()
def traces(tmp_path, monkeypatch):
    """A temporary trace folder, so the real ``data/`` stays untouched."""

    folder = tmp_path / "traces"
    monkeypatch.setattr(rag_trace, "traces_dir", lambda: folder)
    return folder


def _files(database: Path) -> dict[str, tuple[int, int] | None]:
    seen: dict[str, tuple[int, int] | None] = {}
    for name in ("memory.sqlite3", "memory.sqlite3-wal", "memory.sqlite3-shm"):
        path = database.parent / name
        try:
            stat = path.stat()
        except OSError:
            seen[name] = None
        else:
            seen[name] = (int(stat.st_size), int(stat.st_mtime_ns))
    return seen


def _read_only(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)


# ------------------------------------------------------------------- shape
def test_a_trace_reports_the_contract_fields(store, traces):
    payload = rag_trace.trace(QUERY, source=store)

    assert payload["persisted"] is False
    assert payload["store_written"] is False
    assert payload["trace_id"].startswith("rag-")
    assert payload["query"] == QUERY
    assert payload["budget"] == "standard"
    assert payload["prompt_block"].startswith("<evidence>")
    assert payload["prompt_block"].endswith("<end_evidence>")
    assert payload["store"]["bytes"] > 0
    assert payload["caps"] == {"hits": 25, "seeds": 12, "graph_items": 6, "graph_hops": 2}
    for key in ("search", "graph", "pack", "retrieve", "copy", "total"):
        assert payload["timings_ms"][key] >= 0
    assert payload["timings_ms"]["total"] >= payload["timings_ms"]["retrieve"]


def test_the_prompt_block_carries_the_rendered_pack(store, traces):
    payload = rag_trace.trace(QUERY, source=store)

    assert payload["rendered"] in payload["prompt_block"]
    assert payload["rendered"].startswith("<evidence_pack")
    assert f'query="{QUERY}"' in payload["prompt_block"]
    for item in payload["items"]:
        assert f'<evidence id="{item["record_id"]}"' in payload["prompt_block"]


# ------------------------------------------------------------------ safety
def test_the_source_store_is_untouched_by_a_trace(store, traces, tmp_path):
    before = _files(store)
    before_entries = {path.name for path in store.iterdir()}
    packs_before = _packs(store, tmp_path)

    rag_trace.trace(QUERY, source=store)

    assert _files(store) == before
    assert {path.name for path in store.iterdir()} == before_entries
    assert _packs(store, tmp_path) == packs_before == 0


def _packs(store: Path, tmp_path: Path) -> int:
    """Count packs from a throwaway copy: a read-only open still writes -shm."""

    copy = tmp_path / "count.sqlite3"
    copy.write_bytes((store / "memory.sqlite3").read_bytes())
    connection = _read_only(copy)
    try:
        return int(connection.execute("select count(*) from evidence_pack").fetchone()[0])
    finally:
        connection.close()


def test_the_copy_is_deleted_after_the_trace(store, traces):
    payload = rag_trace.trace(QUERY, source=store)

    assert payload["copy_kept"] is False
    assert not (traces / payload["trace_id"] / "store").exists()


def test_keep_copy_keeps_the_copy_and_says_so(store, traces):
    payload = rag_trace.trace(QUERY, source=store, keep_copy=True)
    copy = traces / payload["trace_id"] / "store"

    try:
        assert payload["copy_kept"] is True
        assert (copy / "memory.sqlite3").is_file()
        assert any("kept" in warning for warning in payload["warnings"])
    finally:
        rag_trace._remove_tree(copy)


def test_a_missing_store_is_a_file_not_found(tmp_path, traces):
    with pytest.raises(FileNotFoundError):
        rag_trace.trace(QUERY, source=tmp_path / "nope")


# ------------------------------------------------------------- equivalence
def test_the_trace_matches_the_real_retriever(store, traces):
    payload = rag_trace.trace(QUERY, source=store)
    fabric = MemoryFabric(MemoryConfig.from_paths(_paths(store.parent)))
    try:
        real = GraphRAG(fabric.retriever, fabric.graph, raw_store=fabric.raw).retrieve(
            QUERY, persist=False
        )
        expected = [
            (item.record_id, item.kind, tuple(item.channels), round(item.confidence, 4))
            for item in real.items
        ]
        assert [
            (item["record_id"], item["kind"], tuple(item["channels"]), item["confidence"])
            for item in payload["items"]
        ] == expected
        assert payload["pack"]["tokens"] == real.tokens
        assert payload["pack"]["items"] == len(real.items)
        assert payload["prompt_block"] == real.prompt_block()
    finally:
        fabric.close()


# ------------------------------------------------------------------- seeds
def test_seeds_are_ranked_and_only_the_first_are_used(store, traces):
    payload = rag_trace.trace(QUERY, source=store)
    seeds = payload["seeds"]

    assert seeds
    scores = [seed["score"] for seed in seeds]
    assert scores == sorted(scores, reverse=True)
    assert [seed["position"] for seed in seeds] == list(range(1, len(seeds) + 1))
    assert all(seed["channels"] for seed in seeds)
    used = [seed for seed in seeds if seed["used"]]
    assert 0 < len(used) <= payload["caps"]["seeds"]
    assert all(seed["excerpt"] for seed in seeds)


def test_limit_reaches_the_search(store, traces):
    payload = rag_trace.trace(QUERY, source=store, limit=1)

    assert payload["caps"]["hits"] == 1
    assert len(payload["seeds"]) <= 1
    assert payload["plan"]["record_limit"] == 1


# -------------------------------------------------------------------- walk
def test_the_walk_reports_counts_and_bounded_hops(store, traces):
    payload = rag_trace.trace(QUERY, source=store)
    walk = payload["walk"]

    assert isinstance(walk["seed_count"], int)
    assert isinstance(walk["nodes"], int)
    assert isinstance(walk["edges"], int)
    assert walk["seed_count"] > 0
    assert walk["nodes"] >= walk["seed_count"]
    assert walk["items_produced"] <= payload["caps"]["graph_items"]
    assert walk["graph_items"]
    for item in walk["graph_items"]:
        assert item["kind"] in {"edge", "node", "graph"}
        assert item["hop"] is None or 0 <= item["hop"] <= payload["caps"]["graph_hops"]
        assert item["quote"]
    assert [node["hop"] for node in payload["seed_nodes"]] == [0] * len(payload["seed_nodes"])
    assert all(node["how"] in {"record", "query"} for node in payload["seed_nodes"])


# ------------------------------------------------------------------- items
def test_pack_items_keep_their_channel_and_order(store, traces):
    payload = rag_trace.trace(QUERY, source=store)
    items = payload["items"]

    assert [item["index"] for item in items] == list(range(1, len(items) + 1))
    assert len(items) == payload["pack"]["items"]
    assert payload["pack"]["graph_items"] >= 1
    graph_items = [item for item in items if item["graph"]]
    assert graph_items
    assert all(item["kind"] == "graph" for item in graph_items)
    assert all(item["channels"] == ["graph"] for item in graph_items)
    assert all(item["source_ids"] for item in graph_items)
    assert any(item["channels"] != ["graph"] for item in items)
    assert payload["pack"]["confidence"] == pytest.approx(
        sum(item["confidence"] for item in items) / len(items), abs=0.02
    )


def test_every_graph_item_in_the_pack_is_tagged_with_a_hop(store, traces):
    payload = rag_trace.trace(QUERY, source=store)
    tagged = {row["item_id"]: row for row in payload["walk"]["graph_items"]}
    pack = [item for item in payload["items"] if item["graph"]]

    assert pack
    for item in pack:
        assert item["record_id"] in tagged
    unplaced = {row["item_id"] for row in payload["walk"]["items_unplaced"]}
    assert not unplaced & {item["record_id"] for item in pack}


# ------------------------------------------------------------------ budget
def test_deep_needs_a_reason_and_raises_the_budget(store, traces):
    with pytest.raises(ValueError):
        rag_trace.trace(QUERY, source=store, budget="deep")

    payload = rag_trace.trace(
        QUERY, source=store, budget="deep", reason="compare the deep pack for a long answer"
    )
    assert payload["pack"]["max_tokens"] > 8192
    assert payload["caps"]["hits"] == 120


def test_max_tokens_is_capped_by_the_budget(store, traces):
    payload = rag_trace.trace(QUERY, source=store, max_tokens=400)

    assert payload["pack"]["max_tokens"] <= 400
    assert payload["plan"]["max_tokens"] <= 400


# ------------------------------------------------------------------- input
def test_an_empty_or_long_query_is_refused(store, traces):
    for bad in ("", "   "):
        with pytest.raises(ValueError):
            rag_trace.trace(bad, source=store)
    with pytest.raises(ValueError):
        rag_trace.trace("x" * 3000, source=store)


# --------------------------------------------------------------- channels
def test_the_vector_channel_note_explains_a_stale_index(store, traces):
    connection = sqlite3.connect(str(store / "memory.sqlite3"))
    try:
        connection.execute("update vector_entry set model = 'hashing-1024'")
        connection.commit()
    finally:
        connection.close()

    payload = rag_trace.trace(QUERY, source=store)

    assert payload["channels"]["vector_rows"] == 0
    assert payload["channels"]["note"]
    assert "hashing-1024" in payload["channels"]["note"]
    assert payload["channels"]["other_models"] == [{"model": "hashing-1024", "rows": 4}]
    # The note has its own line on the page, so it must not be repeated as a
    # warning (a second copy of the same sentence was a reviewer finding).
    assert payload["channels"]["note"] not in payload["warnings"]
    assert all("vector" not in item["channels"] for item in payload["items"])


def test_a_live_vector_channel_has_no_note(store, traces):
    payload = rag_trace.trace(QUERY, source=store)

    assert payload["channels"]["vector_rows"] > 0
    assert payload["channels"]["note"] == ""
    assert payload["channels"]["embedder"] == payload["embedder"]["name"]


# ---------------------------------------------------------------- history
def test_a_trace_writes_a_record_and_last_trace_reads_it(store, traces):
    payload = rag_trace.trace(QUERY, source=store)

    saved = traces / f"{payload['trace_id']}.json"
    assert saved.is_file()
    stored = json.loads(saved.read_text(encoding="utf-8"))
    assert stored["trace_id"] == payload["trace_id"]
    assert rag_trace.last_trace()["trace_id"] == payload["trace_id"]


def test_last_trace_is_none_without_records(traces):
    assert rag_trace.last_trace() is None


def test_the_history_is_pruned_to_the_keep_limit(traces):
    for index in range(rag_trace.TRACE_KEEP + 3):
        rag_trace._write_trace({"trace_id": f"rag-20260101-000000-{index:03d}", "trace": index})

    kept = sorted(traces.glob("rag-*.json"))
    assert len(kept) == rag_trace.TRACE_KEEP
    # The newest records survive; the oldest three are gone.
    assert kept[-1].stem.endswith("-012")
    assert not (traces / "rag-20260101-000000-000.json").exists()


def test_availability_names_a_missing_store(tmp_path, monkeypatch, traces):
    monkeypatch.setattr(rag_trace, "source_store", lambda: tmp_path / "nowhere")

    payload = rag_trace.availability()

    assert payload["available"] is False
    assert "nowhere" in payload["reason"]


def test_availability_reports_a_real_store(store, monkeypatch, traces):
    monkeypatch.setattr(rag_trace, "source_store", lambda: store)

    payload = rag_trace.availability()

    assert payload["available"] is True
    assert payload["reason"] == ""
    assert payload["store"]["bytes"] > 0
    assert payload["traces"] == 0
