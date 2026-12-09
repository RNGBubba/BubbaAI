"""Cross-link, polarity, daemon-lock and J-space reachability tests.

Covers XL-04, XL-07, XL-10/AI-28, ML-09, ML-24, ML-29 and FS-14.
Every test uses a temporary store; the live store is never opened.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from bubba.cognition.memory.api import MemoryFabric, _polarity
from bubba.cognition.memory.config import MemoryConfig
from bubba.cognition.memory.daemon import (
    acquire_lock,
    release_lock,
    renew_lock,
    status,
)
from bubba.config import ProjectPaths

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def fabric(tmp_path: Path):
    config = MemoryConfig.from_paths(ProjectPaths.from_env(tmp_path))
    instance = MemoryFabric(config)
    try:
        yield instance
    finally:
        instance.close()


# -- XL-04: the serving layer can reach J-space capture -----------------------


def test_serving_exposes_jspace_capture() -> None:
    from bubba.cognition.runtime import CognitionRuntime

    main_source = (ROOT / "bubba" / "serving" / "__main__.py").read_text(encoding="utf-8")
    server_source = (ROOT / "bubba" / "serving" / "server.py").read_text(encoding="utf-8")

    assert "--jspace" in main_source
    assert "capture_jspace" in server_source
    assert callable(getattr(CognitionRuntime, "capture_jspace", None))


# -- XL-07: a plain observe reaches the graph by default ----------------------


def test_a_plain_observe_extracts_an_assertion_labelled_regex(fabric: MemoryFabric) -> None:
    result = fabric.observe("Alice is a careful builder.")

    assert result["assertions"], "a plain note must produce a reviewable assertion"
    row = fabric.con.execute(
        "SELECT meta FROM assertion WHERE id = ?", (result["assertions"][0],)
    ).fetchone()
    meta = json.loads(row["meta"] or "{}")
    assert meta.get("extractor") == "regex-is-v1"
    assert meta.get("extraction") == "regex"


def test_observe_can_still_skip_extraction(fabric: MemoryFabric) -> None:
    result = fabric.observe("Bob is a quiet person.", extract=False)
    assert result["assertions"] == []


def test_an_explicit_fact_is_not_labelled_regex(fabric: MemoryFabric) -> None:
    result = fabric.observe(
        "Carol writes parsers.",
        facts=[{"subject": "Carol", "predicate": "writes", "object": "parsers"}],
    )
    row = fabric.con.execute(
        "SELECT meta FROM assertion WHERE id = ?", (result["assertions"][0],)
    ).fetchone()
    meta = json.loads(row["meta"] or "{}")
    assert meta.get("extraction") == "explicit"
    assert "extractor" not in meta


# -- XL-10 / AI-28: one GraphRAG per fabric ----------------------------------


def test_graphrag_is_built_once_per_fabric(fabric: MemoryFabric) -> None:
    first = fabric.graphrag
    second = fabric.graphrag
    assert first is second
    assert first.retriever is fabric.retriever


# -- ML-09: a duplicate observation still ingests its claims ------------------


def test_duplicate_observe_still_adds_entities(fabric: MemoryFabric) -> None:
    first = fabric.observe("Alice is a builder.", entities=[{"name": "Alice"}])
    second = fabric.observe("Alice is a builder.", entities=[{"name": "Builder Guild"}])

    assert second["duplicate"] is True
    assert second["record_id"] == first["record_id"]
    assert second["nodes"], "the new entity must reach the graph"
    names = {row["name"] for row in fabric.con.execute("SELECT name FROM graph_node").fetchall()}
    assert any("builder guild" in name.lower() for name in names)


# -- ML-24: the dead max_chars field is gone ---------------------------------


def test_memory_config_has_no_dead_max_chars() -> None:
    assert "max_chars" not in MemoryConfig.__dataclass_fields__


# -- ML-29: an unset polarity is not a denial --------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1, 1),
        (0, 1),
        (-1, -1),
        (True, 1),
        (False, -1),
        ("", 1),
        ("0", 1),
        ("no", -1),
        ("denies", -1),
        ("false", -1),
        ("yes", 1),
        ("neutral", 1),
        (None, 1),
    ],
)
def test_polarity_only_reads_an_explicit_denial_as_negative(value, expected) -> None:
    assert _polarity(value) == expected


# -- FS-14: one daemon at a time --------------------------------------------


def test_daemon_lock_refuses_a_second_holder(tmp_path: Path) -> None:
    store = tmp_path / "store"
    store.mkdir()

    lock = acquire_lock(store)
    try:
        assert lock.exists()
        assert json.loads(lock.read_text(encoding="utf-8"))["pid"] == os.getpid()
        with pytest.raises(RuntimeError, match="another memory daemon"):
            acquire_lock(store)
    finally:
        release_lock(lock)

    assert not lock.exists()


def test_a_stale_daemon_lock_is_replaced(tmp_path: Path) -> None:
    store = tmp_path / "store"
    store.mkdir()
    lock = acquire_lock(store)
    old = time.time() - 10_000
    os.utime(lock, (old, old))

    again = acquire_lock(store, stale_after=60)
    try:
        assert again == lock
        assert "another memory daemon" not in again.read_text(encoding="utf-8")
    finally:
        release_lock(again)


def test_daemon_status_reports_the_lock_and_heartbeat(tmp_path: Path) -> None:
    store = tmp_path / "store"
    store.mkdir()
    (store / "daemon.json").write_text(json.dumps({"status": "ok", "pid": 1}), encoding="utf-8")
    lock = acquire_lock(store)
    try:
        renew_lock(lock)
        info = status(store)
        assert info["locked"] is True
        assert info["lock"]["pid"] == os.getpid()
        assert info["heartbeat"]["status"] == "ok"
    finally:
        release_lock(lock)


def test_a_real_second_process_cannot_take_the_lock(tmp_path: Path) -> None:
    store = tmp_path / "store"
    store.mkdir()
    holder = (
        "import sys, time\n"
        "from bubba.cognition.memory.daemon import acquire_lock\n"
        "acquire_lock(sys.argv[1])\n"
        "print('locked', flush=True)\n"
        "time.sleep(5)\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", holder, str(store)],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout is not None
        assert process.stdout.readline().strip() == "locked"
        with pytest.raises(RuntimeError, match="another memory daemon"):
            acquire_lock(store)
    finally:
        process.kill()
        process.wait(timeout=10)
