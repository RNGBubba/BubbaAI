"""Tests for cancelling a trace and for the trace export name (phase 5).

Every test builds a small store under ``tmp_path`` and passes it as ``source=``;
nothing here opens ``<repo-root>/store``, and the trace folder is redirected to
``tmp_path`` so no record lands in ``TrainWebsite/data``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TRAINWEBSITE = ROOT / "TrainWebsite"
for entry in (str(TRAINWEBSITE), str(ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from app import history  # noqa: E402
from trainer import rag_trace  # noqa: E402

from bubba.cognition.memory.api import MemoryFabric  # noqa: E402
from bubba.cognition.memory.config import MemoryConfig  # noqa: E402
from bubba.config import ProjectPaths  # noqa: E402

OBSERVATIONS = [
    "The machine memory keeps every observation in the raw store.",
    "Memory Fabric persists in SQLite and the memory graph is an aid.",
    "The memory graph stores typed nodes with aliases and temporal edges.",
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


def _build_store(root: Path) -> Path:
    paths = _paths(root)
    fabric = MemoryFabric(MemoryConfig.from_paths(paths))
    try:
        for text in OBSERVATIONS:
            fabric.observe(text)
    finally:
        fabric.close()
    return paths.store


@pytest.fixture(autouse=True)
def clean_history():
    """The history list is process state: clear it around every test."""

    history.clear()
    yield
    history.clear()


@pytest.fixture()
def store(tmp_path) -> Path:
    root = tmp_path / "project"
    root.mkdir()
    return _build_store(root)


@pytest.fixture()
def traces(tmp_path, monkeypatch) -> Path:
    folder = tmp_path / "traces"
    monkeypatch.setattr(rag_trace, "traces_dir", lambda: folder)
    return folder


# ------------------------------------------------------------------- cancel
def test_a_cancel_with_no_trace_running_is_not_taken():
    assert rag_trace.request_cancel() is False


def test_a_cancel_during_a_trace_removes_the_sandbox_and_writes_nothing(store, traces, monkeypatch):
    real_copy = rag_trace._copy_store

    def copy_then_cancel(source, target):
        # The check after the copy is the first one a real cancel can reach.
        rag_trace.request_cancel()
        return real_copy(source, target)

    monkeypatch.setattr(rag_trace, "_copy_store", copy_then_cancel)

    with pytest.raises(rag_trace.TraceCancelled):
        rag_trace.trace(QUERY, source=store)

    assert list(traces.glob("rag-*.json")) == []
    assert list(traces.iterdir()) == []
    # The flags are cleared for the next trace.
    assert rag_trace.request_cancel() is False


def test_a_trace_after_a_cancelled_one_still_works(store, traces, monkeypatch):
    real_copy = rag_trace._copy_store
    calls = {"n": 0}

    def copy_once_then_cancel(source, target):
        calls["n"] += 1
        if calls["n"] == 1:
            rag_trace.request_cancel()
        return real_copy(source, target)

    monkeypatch.setattr(rag_trace, "_copy_store", copy_once_then_cancel)
    with pytest.raises(rag_trace.TraceCancelled):
        rag_trace.trace(QUERY, source=store)

    payload = rag_trace.trace(QUERY, source=store)
    assert payload["trace_id"].startswith("rag-")
    assert payload["persisted"] is False
    assert rag_trace.trace_path(payload["trace_id"]).is_file()


# ------------------------------------------------------------------- export
def test_the_export_name_carries_the_question_and_the_time():
    name = rag_trace.export_name(
        {"query": "Why did the answer use the graph?", "taken_at": "2026-12-09T06:01:05+00:00"}
    )
    assert name == "rag-trace-why-did-the-answer-use-the-graph-20261209-060105.json"


@pytest.mark.parametrize("query", ["???!!!", "记忆 图", "", "   "])
def test_a_question_with_no_letters_falls_back_to_question(query):
    name = rag_trace.export_name({"query": query, "taken_at": "2026-12-09T06:01:05Z"})
    assert name == "rag-trace-question-20261209-060105.json"


def test_the_export_name_has_no_separator_a_download_cannot_take():
    for query in ("a/b:c\\d e", "x" * 200, "memory evidence pack"):
        name = rag_trace.export_name({"query": query, "taken_at": "2026-12-09T06:01:05+00:00"})
        assert name.endswith(".json")
        for bad in (":", "/", "\\", " ", "\t"):
            assert bad not in name
        assert name.startswith("rag-trace-")


def test_a_missing_timestamp_still_gives_a_name():
    name = rag_trace.export_name({"query": "memory"})
    assert name.startswith("rag-trace-memory-")
    assert len(name) == len("rag-trace-memory-20261209-060105.json")


# --------------------------------------------------------------------- paths
def test_trace_path_accepts_the_id_a_trace_wrote(store, traces):
    payload = rag_trace.trace(QUERY, source=store)
    path = rag_trace.trace_path(payload["trace_id"])
    assert path.parent == traces.resolve()
    assert path.name == f"{payload['trace_id']}.json"


@pytest.mark.parametrize("bad", ["", "..", "a/b", "x" * 81, "a:b", "../escape"])
def test_trace_path_refuses_a_bad_id(bad):
    with pytest.raises(LookupError):
        rag_trace.trace_path(bad)


def test_load_trace_returns_the_record_and_none_for_an_unknown_id(store, traces):
    payload = rag_trace.trace(QUERY, source=store)
    loaded = rag_trace.load_trace(payload["trace_id"])
    assert loaded is not None
    assert loaded["trace_id"] == payload["trace_id"]
    assert rag_trace.load_trace("rag-19700101-000000-000-0000") is None


# ------------------------------------------------------------------- history
def test_a_finished_trace_is_remembered(store, traces):
    payload = rag_trace.trace(QUERY, source=store)
    entries = history.items()
    assert len(entries) == 1
    assert entries[0]["kind"] == "trace"
    assert entries[0]["id"] == payload["trace_id"]
    assert entries[0]["state"] == "completed"
    assert "items" in entries[0]["summary"]
    assert history.get("trace", payload["trace_id"])["payload"]["trace_id"] == payload["trace_id"]


def test_a_cancelled_trace_is_not_remembered(store, traces, monkeypatch):
    real_copy = rag_trace._copy_store

    def copy_then_cancel(source, target):
        rag_trace.request_cancel()
        return real_copy(source, target)

    monkeypatch.setattr(rag_trace, "_copy_store", copy_then_cancel)
    with pytest.raises(rag_trace.TraceCancelled):
        rag_trace.trace(QUERY, source=store)
    assert history.items() == []
