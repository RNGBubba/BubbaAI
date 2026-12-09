"""TW-07, TW-09, TW-13: run lock, log rotation and the dataset lock.

No trainer is started: ``subprocess.Popen`` is replaced by a fake process that
stays alive until the test releases it.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi import HTTPException

TRAINWEBSITE = Path(__file__).resolve().parent.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import config, jobs  # noqa: E402


class FakeProcess:
    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.done = threading.Event()

    def poll(self) -> int | None:
        return 0 if self.done.is_set() else None

    def wait(self, timeout: float | None = None) -> int:
        self.done.wait(timeout)
        return 0


@pytest.fixture()
def runs(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    root.mkdir()
    monkeypatch.setattr(config, "RUNS", root)
    return root


@pytest.fixture()
def fake_popen(monkeypatch):
    created: list[FakeProcess] = []
    watchers_before = {thread.name for thread in threading.enumerate()}

    def factory(*args, **kwargs):
        process = FakeProcess(pid=os.getpid())
        created.append(process)
        return process

    monkeypatch.setattr(jobs.subprocess, "Popen", factory)
    yield created
    # Let every watchdog finish while config.RUNS still points at tmp_path.
    # Otherwise the thread writes a stray status.json into the real runs/.
    for process in created:
        process.done.set()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        alive = {
            thread.name
            for thread in threading.enumerate()
            if thread.name.startswith("watch-") and thread.name not in watchers_before
        }
        if not alive:
            break
        time.sleep(0.02)


def _run_config(dataset_id: str = "ds-1") -> dict:
    return {"dataset_id": dataset_id, "model": "non-moe", "name": "test run"}


def test_start_writes_status_lock_and_active_lock(runs, fake_popen):
    manager = jobs.TrainingManager()
    run_id = manager.start(_run_config())

    folder = runs / run_id
    status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    assert status["pid"] == os.getpid()
    assert status["state"] in {"starting", "running"}

    lock = json.loads((folder / "LOCK").read_text(encoding="utf-8"))
    assert lock["dataset_id"] == "ds-1"
    assert lock["pid"] == os.getpid()

    active = json.loads((runs / ".active.lock").read_text(encoding="utf-8"))
    assert active["run_id"] == run_id
    assert active["pid"] == os.getpid()

    fake_popen[0].done.set()


def test_second_start_is_refused_by_the_cross_process_lock(runs, fake_popen):
    manager = jobs.TrainingManager()
    manager.start(_run_config())
    with pytest.raises(HTTPException) as exc:
        manager.start(_run_config())
    assert exc.value.status_code == 409
    fake_popen[0].done.set()


def test_stale_active_lock_is_cleared(runs, fake_popen):
    (runs / ".active.lock").write_text(
        json.dumps({"run_id": "gone", "pid": 999_999}), encoding="utf-8"
    )
    manager = jobs.TrainingManager()
    run_id = manager.start(_run_config())
    active = json.loads((runs / ".active.lock").read_text(encoding="utf-8"))
    assert active["run_id"] == run_id
    fake_popen[0].done.set()


def test_stop_writes_the_stop_file_before_terminating(runs, fake_popen, monkeypatch):
    manager = jobs.TrainingManager()
    run_id = manager.start(_run_config())
    killed: list[int] = []
    monkeypatch.setattr(config, "pid_alive", lambda pid: False)
    monkeypatch.setattr(config, "kill_tree", lambda pid: killed.append(pid))

    manager.stop(run_id)

    assert (runs / run_id / "STOP").is_file()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        state = json.loads((runs / run_id / "status.json").read_text(encoding="utf-8"))["state"]
        if state == "stopped":
            break
        time.sleep(0.02)
    assert state == "stopped"
    assert killed == []
    fake_popen[0].done.set()


def test_dataset_in_use_reads_the_run_lock(runs):
    run_id = "20260101-000000-abcd"
    folder = runs / run_id
    folder.mkdir()
    (folder / "config.json").write_text(
        json.dumps({"name": "held", "dataset_id": "ds-1"}), encoding="utf-8"
    )
    (folder / "status.json").write_text(
        json.dumps({"state": "running", "pid": os.getpid()}), encoding="utf-8"
    )
    (folder / "LOCK").write_text(json.dumps({"dataset_id": "ds-1"}), encoding="utf-8")

    manager = jobs.TrainingManager()
    assert manager.dataset_in_use("ds-1") == run_id
    assert manager.dataset_in_use("ds-2") is None

    (folder / "status.json").write_text(
        json.dumps({"state": "completed", "pid": os.getpid()}), encoding="utf-8"
    )
    assert manager.dataset_in_use("ds-1") is None


def test_rotate_log_keeps_one_previous_file(tmp_path):
    path = tmp_path / "doctor.log"
    path.write_bytes(b"x" * 64)
    jobs._rotate_log(path, max_bytes=16)
    assert path.exists() is False
    assert (tmp_path / "doctor.log.1").read_bytes() == b"x" * 64


def test_rotate_log_leaves_a_small_file_alone(tmp_path):
    path = tmp_path / "export.log"
    path.write_bytes(b"x" * 8)
    jobs._rotate_log(path, max_bytes=16)
    assert path.read_bytes() == b"x" * 8
    assert not (tmp_path / "export.log.1").exists()


def test_trainer_log_uses_a_rotating_handler(tmp_path):
    pytest.importorskip("torch")
    import logging.handlers

    sys.path.insert(0, str(TRAINWEBSITE / "trainer"))
    import train  # noqa: E402

    train.setup_logging(tmp_path)
    rotating = [
        handler
        for handler in train.LOG.handlers
        if isinstance(handler, logging.handlers.RotatingFileHandler)
    ]
    assert rotating, "train.log must be written through a RotatingFileHandler"
    assert rotating[0].maxBytes == 10 * 1024 * 1024
    assert rotating[0].backupCount == 3
    train.LOG.handlers.clear()
