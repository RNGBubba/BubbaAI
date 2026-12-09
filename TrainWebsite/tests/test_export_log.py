"""TW-08, TW-10 and N-TW-01: one export at a time, honest log offsets, dataset lock fallback.

No trainer runs and no exporter is launched: ``subprocess.Popen`` is replaced by
a fake process, and every path is redirected into ``tmp_path``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

TRAINWEBSITE = Path(__file__).resolve().parent.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import config, jobs  # noqa: E402
from app.main import app as fastapi_app  # noqa: E402


class FakeProcess:
    def __init__(self) -> None:
        self.pid = os.getpid()
        self.done = False

    def poll(self) -> int | None:
        return 0 if self.done else None

    def wait(self, timeout: float | None = None) -> int:
        deadline = time.monotonic() + (timeout or 5)
        while not self.done and time.monotonic() < deadline:
            time.sleep(0.01)
        return 0


@pytest.fixture()
def runs(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    root.mkdir()
    exports = tmp_path / "exports"
    exports.mkdir()
    monkeypatch.setattr(config, "RUNS", root)
    monkeypatch.setattr(config, "OUT_EXPORTS", exports)
    jobs.exporter._processes.clear()
    yield root
    jobs.exporter._processes.clear()


def _make_run(runs: Path, run_id: str, dataset_id: str = "ds-1", state: str = "running") -> Path:
    folder = runs / run_id
    step = folder / "checkpoints" / "step_0000010"
    step.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(
        json.dumps({"name": run_id, "dataset_id": dataset_id}), encoding="utf-8"
    )
    (folder / "status.json").write_text(
        json.dumps({"state": state, "pid": os.getpid()}), encoding="utf-8"
    )
    (step / "state.json").write_text(json.dumps({"step": 10, "tokens_seen": 100}), encoding="utf-8")
    return folder


# -- TW-08: one export at a time, across every run -----------------------------


def test_a_second_export_for_another_run_is_refused(runs, monkeypatch):
    _make_run(runs, "run-a")
    _make_run(runs, "run-b")
    process = FakeProcess()
    monkeypatch.setattr(jobs.subprocess, "Popen", lambda *args, **kwargs: process)

    jobs.exporter.start("run-a", "merged", "bf16", None, False)
    with pytest.raises(HTTPException) as exc:
        jobs.exporter.start("run-b", "merged", "bf16", None, False)

    assert exc.value.status_code == 409
    assert "one export at a time" in str(exc.value.detail)
    process.done = True


def test_a_finished_export_does_not_block_the_next_one(runs, monkeypatch):
    _make_run(runs, "run-a")
    _make_run(runs, "run-b")
    processes: list[FakeProcess] = []

    def factory(*args, **kwargs):
        process = FakeProcess()
        processes.append(process)
        return process

    monkeypatch.setattr(jobs.subprocess, "Popen", factory)
    jobs.exporter.start("run-a", "merged", "bf16", None, False)
    processes[0].done = True
    deadline = time.monotonic() + 5
    while jobs.exporter._processes and time.monotonic() < deadline:
        time.sleep(0.01)

    jobs.exporter.start("run-b", "merged", "bf16", None, False)
    assert len(processes) == 2
    processes[1].done = True


# -- TW-10: offset=0 means byte 0, tail=true means the end ---------------------


def test_log_offset_zero_is_the_start_of_the_file(runs):
    folder = _make_run(runs, "run-log")
    marker = "START-MARKER\n"
    body = marker + ("x" * 200 + "\n") * 300
    (folder / "train.log").write_text(body, encoding="utf-8")

    client = TestClient(fastapi_app)
    page = client.get("/api/runs/run-log/log", params={"offset": 0}).json()
    assert page["text"].startswith("START-MARKER")
    # Windows writes CRLF, so compare with the file size, not the string length.
    assert page["offset"] == (folder / "train.log").stat().st_size

    tail = client.get("/api/runs/run-log/log", params={"tail": True}).json()
    assert "START-MARKER" not in tail["text"]
    assert tail["text"].rstrip().endswith("x")


def test_tail_text_keeps_both_modes(tmp_path):
    path = tmp_path / "train.log"
    path.write_text("START\n" + "y" * 40_000, encoding="utf-8")

    head, head_offset = config.tail_text(path, 0)
    assert head.startswith("START")
    assert head_offset == path.stat().st_size

    end, end_offset = config.tail_text(path, 0, tail=True)
    assert "START" not in end
    assert end_offset == path.stat().st_size


# -- N-TW-01: a run without a LOCK still holds its dataset ---------------------


def test_dataset_in_use_falls_back_to_the_run_records(runs):
    folder = _make_run(runs, "run-no-lock", dataset_id="ds-9")
    assert not (folder / "LOCK").exists()

    manager = jobs.TrainingManager()
    assert manager.dataset_in_use("ds-9") == "run-no-lock"
    assert manager.dataset_in_use("ds-10") is None

    (folder / "status.json").write_text(
        json.dumps({"state": "completed", "pid": os.getpid()}), encoding="utf-8"
    )
    assert manager.dataset_in_use("ds-9") is None


def test_dataset_in_use_reads_dataset_id_from_status(runs):
    folder = _make_run(runs, "run-status-only", dataset_id="")
    (folder / "config.json").write_text(json.dumps({"name": "x"}), encoding="utf-8")
    (folder / "status.json").write_text(
        json.dumps({"state": "running", "dataset_id": "ds-11"}), encoding="utf-8"
    )

    manager = jobs.TrainingManager()
    assert manager.dataset_in_use("ds-11") == "run-status-only"


# -- TW-11: the stream starts where the page already is ------------------------


def test_tw11_the_stream_starts_at_the_page_offsets(runs):
    """TW-11: a byte written before the stream opens must not be lost."""

    folder = _make_run(runs, "run-tw11")
    marker = "BEFORE-THE-STREAM-OPENS\n"
    (folder / "train.log").write_text(marker + "after\n", encoding="utf-8")

    from app import main as app_main

    metrics_offset, log_offset = app_main.event_offsets("run-tw11", 0, 0)
    assert (metrics_offset, log_offset) == (0, 0)

    text, _ = app_main.metrics.read_log("run-tw11", log_offset)
    assert marker.strip() in text

    # No parameters keeps the old behaviour: start at the current end.
    _, end = app_main.event_offsets("run-tw11", None, None)
    text_after, _ = app_main.metrics.read_log("run-tw11", end)
    assert marker.strip() not in text_after


def test_tw11_the_route_accepts_both_offsets():
    """TW-11: /events takes metrics_offset and log_offset, defaulting to None."""

    import inspect

    from app import main as app_main

    params = inspect.signature(app_main.run_events).parameters
    assert "metrics_offset" in params
    assert "log_offset" in params
    for name in ("metrics_offset", "log_offset"):
        default = params[name].default
        # FastAPI wraps the default in Query(...); the value is still None.
        assert getattr(default, "default", default) is None


def test_tw11_contract_and_page_use_the_offsets():
    """TW-11: CONTRACT.md documents them and app.js puts them in the URL."""

    contract = (TRAINWEBSITE / "CONTRACT.md").read_text(encoding="utf-8")
    assert "metrics_offset" in contract
    assert "log_offset" in contract

    page = (TRAINWEBSITE / "web" / "app.js").read_text(encoding="utf-8")
    assert "metrics_offset=" in page
    assert "log_offset=" in page
