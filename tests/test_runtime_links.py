"""Cross-links: J-space reaches memory, one workspace vocabulary, honest reasons.

These cover XL-06, XL-09, XL-11, XL-12, XL-14, ML-22, JS-14 and JS-20.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import pytest
import torch

from bubba.cognition.cognitive_router import CognitiveRouter
from bubba.cognition.memory.api import MemoryFabric
from bubba.cognition.memory.config import MemoryConfig
from bubba.cognition.runtime import CognitionRuntime
from bubba.config import ProjectPaths


@pytest.fixture()
def fabric():
    root = Path(tempfile.mkdtemp(prefix="bubba-runtime-links-"))
    instance = MemoryFabric(MemoryConfig.from_paths(ProjectPaths.from_env(root)))
    try:
        yield instance
    finally:
        instance.close()
        shutil.rmtree(root, ignore_errors=True)


class _FakeCapture:
    input_sha256 = "b" * 64

    def to_dict(self, include_states: bool = False) -> dict:
        return {
            "layer_indices": [0, 1],
            "positions": [0, 1, 2],
            "input_sha256": self.input_sha256,
        }


class _FakeMonitor:
    def __init__(self) -> None:
        self.calls = 0

    def capture(self, input_ids, positions=None):
        self.calls += 1
        return _FakeCapture()


def _seed_graph(fabric: MemoryFabric) -> str:
    """One record plus one explicit edge: the memory→graph pipe is explicit (XL-07)."""

    record_id = fabric.observe(
        "Alice knows Bob. Alice is a person who works on retrieval.", kind="semantic"
    )["record_id"]
    alice = fabric.graph.upsert_node("person", "Alice", source_record=record_id, confidence=0.9)
    bob = fabric.graph.upsert_node("person", "Bob", source_record=record_id, confidence=0.9)
    fabric.graph.add_edge(alice, bob, "knows", source_record=record_id, confidence=0.9)
    return record_id


def test_xl06_capture_is_stored_as_a_memory_record(fabric: MemoryFabric, tmp_path: Path) -> None:
    runtime = CognitionRuntime(fabric=fabric, monitor=_FakeMonitor(), jspace_report_dir=tmp_path)
    before = fabric.con.execute("SELECT count(*) FROM memory_record").fetchone()[0]

    summary = runtime.capture_jspace("what is bubba", input_ids=torch.tensor([[1, 2, 3]]))

    assert summary is not None
    assert summary["record_id"]
    after = fabric.con.execute("SELECT count(*) FROM memory_record").fetchone()[0]
    assert after == before + 1
    row = fabric.con.execute(
        "SELECT tags, kind FROM memory_record WHERE id = ?", (summary["record_id"],)
    ).fetchone()
    assert row is not None
    assert row["kind"] == "episodic"
    tags = json.loads(row["tags"])
    assert "jspace" in tags
    assert summary["prompt_sha256"][:16] in tags


def test_xl06_capture_without_a_fabric_still_returns_a_summary(tmp_path: Path) -> None:
    runtime = CognitionRuntime(monitor=_FakeMonitor(), jspace_report_dir=tmp_path)
    summary = runtime.capture_jspace("no memory here", input_ids=torch.tensor([[1, 2]]))
    assert summary is not None
    assert "record_id" not in summary
    assert Path(summary["handle"]).is_file()


def test_xl09_and_xl11_workspace_slots_share_graph_ids(fabric: MemoryFabric) -> None:
    _seed_graph(fabric)
    runtime = CognitionRuntime(
        fabric=fabric, router=CognitiveRouter(capabilities={"memory", "graph"})
    )
    decision, workspace = runtime.plan("Alice Bob", task="research")
    assert decision.flags.use_graph

    _pack, reason = runtime.evidence_with_reason("Alice Bob", decision, workspace)

    assert reason == "ok"
    subgraph = workspace.values("subgraph")
    concepts = workspace.values("active_concepts")
    assert subgraph and concepts
    assert [entry["record_id"] for entry in subgraph] == [entry["concept_id"] for entry in concepts]
    # XL-11: the sources the pack already resolved travel with the item.
    assert all("source_ids" in entry for entry in subgraph)
    assert any(entry["source_ids"] for entry in subgraph)


def test_xl14_reasons_distinguish_the_three_cases(fabric: MemoryFabric) -> None:
    runtime_none = CognitionRuntime()
    decision, workspace = runtime_none.plan("hello", task="chat")
    assert runtime_none.evidence_with_reason("hello", decision, workspace) == (None, "no_fabric")

    quiet = CognitionRuntime(fabric=fabric, router=CognitiveRouter(capabilities=()))
    decision, workspace = quiet.plan("hello", task="chat")
    assert quiet.evidence_with_reason("hello", decision, workspace) == (None, "router_skipped")

    runtime = CognitionRuntime(
        fabric=fabric, router=CognitiveRouter(capabilities={"memory", "graph"})
    )
    decision, workspace = runtime.plan("zebra quokka", task="research")
    pack, reason = runtime.evidence_with_reason("zebra quokka", decision, workspace)
    assert pack is not None
    assert reason == "no_items"

    _seed_graph(fabric)
    decision, workspace = runtime.plan("Alice Bob", task="research")
    _pack, reason = runtime.evidence_with_reason("Alice Bob", decision, workspace)
    assert reason == "ok"


def test_ml22_coverage_ignores_the_rendered_header(fabric: MemoryFabric) -> None:
    runtime = CognitionRuntime(
        fabric=fabric, router=CognitiveRouter(capabilities={"memory", "graph"})
    )
    result = runtime.unbounded_context("zebra quokka")
    # The query text appears in the rendered header; it must not count as found.
    assert result["status"] == "insufficient"
    assert "zebra" in result["missing_terms"]


def test_js14_handle_is_a_saved_capture_file(tmp_path: Path) -> None:
    runtime = CognitionRuntime(monitor=_FakeMonitor(), jspace_report_dir=tmp_path)
    summary = runtime.capture_jspace("handle please", input_ids=torch.tensor([[1, 2]]))
    assert summary is not None
    handle = Path(summary["handle"])
    assert handle.is_file()
    payload = json.loads(handle.read_text(encoding="utf-8"))
    assert payload["input_sha256"] == _FakeCapture.input_sha256


def test_js20_a_wrong_monitor_is_refused() -> None:
    with pytest.raises(TypeError, match="ActivationMonitor"):
        CognitionRuntime(monitor=object())


def test_xl12_console_has_no_path_hack_and_the_probe_lives_in_scripts() -> None:
    root = Path(__file__).resolve().parents[1]
    for folder in ("app", "web"):
        for path in (root / "TrainWebsite" / folder).rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            assert "sys.path" not in text, f"{path} still bootstraps sys.path"

    probe = root / "scripts" / "probe_models.py"
    assert probe.is_file()
    text = probe.read_text(encoding="utf-8")
    assert "ensure_repo_on_path()" in text
    assert "sys.path.insert" not in text
    assert not (root / "TrainWebsite" / "exports" / "probe_models.py").exists()
