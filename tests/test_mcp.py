"""MCP server and workspace contract.

Covers XL-08 (read-only graph/workspace/J-space tools), XL-13 (a reader for the
plan, advisory slots), AI-23 and FS-15 (protocol version and module path),
AI-24 (argument validation) and ML-25 (confidence/tags and the deep reason).
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from bubba.cognition.memory import MemoryConfig, MemoryFabric, mcp_server
from bubba.cognition.workspace import ADVISORY_SLOTS, Workspace


@pytest.fixture()
def fabric(tmp_path: Path):
    root = tmp_path / "root"
    store = root / "store"
    root.mkdir()
    store.mkdir()
    config = MemoryConfig(
        root=root,
        store=store,
        vault=root / "vault",
        inbox=root / "inbox",
        reports=root / "reports",
        db_path=store / "memory.sqlite3",
        # The registry name, not the stale MemoryConfig default.
        embedder="hashing-1024-v3",
    )
    instance = MemoryFabric(config)
    mcp_server.reset_state()
    try:
        yield instance
    finally:
        instance.close()


def _call(fabric, name: str, arguments: dict | None = None, state: dict | None = None):
    return mcp_server.handle(
        fabric,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments or {}},
        },
        state,
    )


def _payload(response) -> dict:
    assert response["result"]["isError"] is False, response
    return json.loads(response["result"]["content"][0]["text"])


def _pack_count(fabric) -> int:
    return int(fabric.con.execute("SELECT count(*) FROM evidence_pack").fetchone()[0])


def test_ai23_protocol_version_and_module_path_are_current(fabric):
    response = mcp_server.handle(fabric, {"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert response["result"]["protocolVersion"] == mcp_server.PROTOCOL_VERSION
    assert mcp_server.PROTOCOL_VERSION.startswith("2025")
    importlib.import_module(mcp_server.MODULE_PATH)
    assert mcp_server.self_check() == [
        mcp_server.PROTOCOL_VERSION,
        "bubba.cognition.memory.mcp_server",
        "bubba-memory",
    ]


def test_ai24_arguments_are_validated_against_the_tool_schema(fabric):
    missing = _call(fabric, "memory_search", {})
    assert missing["error"]["code"] == -32602
    assert "query" in missing["error"]["message"]

    wrong_type = _call(fabric, "memory_search", {"query": 5})
    assert "must be string" in wrong_type["error"]["message"]

    wrong_kind = _call(fabric, "memory_search", {"query": "x", "kinds": "episodic"})
    assert "must be array" in wrong_kind["error"]["message"]

    ok = _call(fabric, "memory_search", {"query": "nothing here"})
    assert ok["result"]["isError"] is False


def test_ml25_observe_accepts_confidence_and_tags(fabric):
    response = _call(
        fabric,
        "memory_observe",
        {"text": "Alice ships the parser.", "tags": ["project"], "confidence": 0.9},
    )
    payload = _payload(response)
    record_id = payload.get("record_id") or payload.get("id")
    assert record_id, payload
    row = fabric.records.get(record_id)
    assert row is not None
    assert row["confidence"] == pytest.approx(0.9, abs=1e-6)
    assert "project" in list(row["tags"])


def test_ml25_deep_budget_needs_a_real_reason(fabric):
    short = _call(fabric, "memory_evidence", {"query": "anything", "budget": "deep", "reason": "x"})
    assert short["error"]["code"] == -32602
    assert "at least 12 characters" in short["error"]["message"]

    real = _call(
        fabric,
        "memory_evidence",
        {
            "query": "anything",
            "budget": "deep",
            "reason": "the user asked for a broad comparison",
        },
    )
    assert real["result"]["isError"] is False


def test_xl08_graph_workspace_and_jspace_tools_are_read_only(fabric):
    _call(fabric, "memory_observe", {"text": "Alice knows Bob. Bob builds retrieval."})
    packs_before = _pack_count(fabric)

    graph = _payload(_call(fabric, "memory_graph", {"query": "Alice Bob"}))
    assert graph["query"] == "Alice Bob"
    assert isinstance(graph["items"], list)
    assert graph["count"] >= 0
    counts = _payload(_call(fabric, "memory_graph", {}))
    assert "stats" in counts

    empty = _payload(_call(fabric, "memory_workspace", {}))
    assert empty["available"] is False

    _payload(_call(fabric, "memory_evidence", {"query": "Alice Bob"}))
    workspace = _payload(_call(fabric, "memory_workspace", {}))
    assert workspace["summary"]["task"] == "Alice Bob"
    assert "task: Alice Bob" in workspace["render"]

    jspace = _payload(_call(fabric, "memory_jspace", {}))
    assert jspace["available"] is False
    assert "--jspace" in jspace["reason"]

    # The three read tools must not write a pack row.
    assert _pack_count(fabric) == packs_before


def test_xl13_workspace_renders_and_marks_advisory_slots():
    workspace = Workspace(task="why", plan={"budget": "cheap"}, budget=1200)
    workspace.add(
        "evidence",
        {"record_id": "rec_1", "quote": "a cited line", "confidence": 0.9},
        source="memory",
        confidence=0.9,
    )
    workspace.add("active_concepts", "retrieval", source="router", confidence=0.7)

    text = workspace.render()
    assert "task: why" in text
    assert "plan: budget=cheap" in text
    assert "[rec_1] a cited line" in text
    assert "concepts: retrieval" in text

    assert workspace.summary()["advisory_slots"] == list(ADVISORY_SLOTS)
    # set_plan was dead: the router passes the plan to the constructor.
    assert not hasattr(workspace, "set_plan")


def test_xl13_workspace_round_trips_through_json():
    workspace = Workspace(task="round trip", plan={"retriever": "graphrag"}, budget=10)
    workspace.add("open_questions", "does it hold?", source="router")
    restored = Workspace.from_json(workspace.to_json())
    assert restored.plan == workspace.plan
    assert restored.render().startswith("task: round trip")
