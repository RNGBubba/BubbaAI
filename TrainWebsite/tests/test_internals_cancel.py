"""Stopping a capture and naming its export (Internals phase 5).

No capture is ever run: ``subprocess.Popen`` is replaced by a fake process and
``config.kill_tree`` by a recorder, so no model loads and no process is killed.
Every path lives under ``tmp_path``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi import HTTPException

TRAINWEBSITE = Path(__file__).resolve().parent.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import config, history, jobs  # noqa: E402

SECRET = "the founder's private phrase"


class FakeProcess:
    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.done = threading.Event()

    def poll(self) -> int | None:
        return 0 if self.done.is_set() else None

    def wait(self, timeout: float | None = None) -> int:
        self.done.wait(timeout)
        return 0


@pytest.fixture(autouse=True)
def clean_history():
    history.clear()
    yield
    history.clear()


@pytest.fixture()
def data(tmp_path, monkeypatch):
    root = tmp_path / "TrainWebsite"
    trainer = root / "trainer"
    trainer.mkdir(parents=True)
    (trainer / "internals.py").write_text("# capture\n", encoding="utf-8")
    data_dir = root / "data"
    data_dir.mkdir()
    monkeypatch.setattr(config, "ROOT", root)
    monkeypatch.setattr(config, "TRAINER", trainer)
    monkeypatch.setattr(config, "DATA", data_dir)
    monkeypatch.setattr(jobs.trainer, "active", lambda: None)
    return data_dir


@pytest.fixture()
def fake_popen(monkeypatch):
    created: list[FakeProcess] = []
    watchers_before = {thread.name for thread in threading.enumerate()}

    def factory(argv, **kwargs):
        process = FakeProcess(pid=os.getpid())
        created.append(process)
        return process

    monkeypatch.setattr(jobs.subprocess, "Popen", factory)
    yield created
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


@pytest.fixture()
def kill_recorder(monkeypatch):
    killed: list[int] = []

    def fake_kill(pid: int) -> None:
        # The real one waits for the process tree to exit; the fake process has
        # nothing to exit, so only the pid is recorded.
        killed.append(int(pid))

    monkeypatch.setattr(config, "kill_tree", fake_kill)
    return killed


def _request(**extra) -> dict:
    request = {"model": "bubba-154m-hf", "prompt": SECRET, "layers": [0, 1], "top_k": 3}
    request.update(extra)
    return request


def _write_job(root: Path, job_id: str, **fields) -> Path:
    folder = root / job_id
    folder.mkdir(parents=True, exist_ok=True)
    payload = {
        "job_id": job_id,
        "state": "completed",
        "pid": None,
        "model": "bubba-154m-hf",
        "started_at": "2026-12-09T06:10:11+00:00",
        "finished_at": None,
    }
    payload.update(fields)
    (folder / "job.json").write_text(json.dumps(payload), encoding="utf-8")
    return folder


# ---------------------------------------------------------------------- stop
def test_stop_kills_the_process_and_removes_the_folder(data, kill_recorder):
    folder = _write_job(
        data / "internals" / "jobs", "int-20261209-061011-abcd", state="running", pid=4321
    )
    manager = jobs.InternalsManager()

    record = manager.stop("int-20261209-061011-abcd")

    assert record == {
        "job_id": "int-20261209-061011-abcd",
        "state": "stopped",
        "removed": True,
        "was_running": True,
    }
    assert kill_recorder == [4321]
    assert not folder.exists()


def test_the_stop_event_is_written_before_the_folder_goes(data, kill_recorder, monkeypatch):
    folder = _write_job(
        data / "internals" / "jobs", "int-20261209-061012-abcd", state="running", pid=99
    )
    (folder / "events.jsonl").write_text('{"event": "meta", "seq": 1}\n', encoding="utf-8")
    seen: dict[str, str] = {}
    real_rmtree = shutil.rmtree

    def recorder(path, *args, **kwargs):
        target = Path(path)
        try:
            seen["events"] = (target / "events.jsonl").read_text(encoding="utf-8")
        except OSError:
            seen["events"] = ""
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(jobs.shutil, "rmtree", recorder)
    manager = jobs.InternalsManager()

    manager.stop("int-20261209-061012-abcd")

    lines = [json.loads(line) for line in seen["events"].splitlines() if line.strip()]
    assert lines[-1]["event"] == "error"
    assert "stopped" in lines[-1]["message"]
    assert lines[-1]["seq"] == 2


def test_stop_leaves_a_finished_capture_alone(data, kill_recorder):
    folder = _write_job(data / "internals" / "jobs", "int-20261209-061013-abcd", state="completed")
    manager = jobs.InternalsManager()

    record = manager.stop("int-20261209-061013-abcd")

    assert record["removed"] is False
    assert record["was_running"] is False
    assert record["state"] == "completed"
    assert folder.is_dir()
    assert kill_recorder == []


def test_stop_on_an_unknown_id_is_404(data):
    manager = jobs.InternalsManager()
    with pytest.raises(HTTPException) as caught:
        manager.stop("int-missing")
    assert caught.value.status_code == 404


def test_stop_rejects_a_path_traversal(data):
    manager = jobs.InternalsManager()
    with pytest.raises(HTTPException) as caught:
        manager.stop("../x")
    assert caught.value.status_code == 400


def test_a_running_capture_with_no_pid_is_still_stopped_and_removed(data):
    folder = _write_job(
        data / "internals" / "jobs", "int-20261209-061014-abcd", state="starting", pid=None
    )
    manager = jobs.InternalsManager()

    record = manager.stop("int-20261209-061014-abcd")

    assert record["removed"] is True
    assert not folder.exists()


def test_a_bad_pid_does_not_stop_the_stop(data):
    folder = _write_job(
        data / "internals" / "jobs", "int-20261209-061015-abcd", state="running", pid="not-a-pid"
    )
    manager = jobs.InternalsManager()

    record = manager.stop("int-20261209-061015-abcd")

    assert record["state"] == "stopped"
    assert not folder.exists()


def test_after_a_stop_the_next_capture_is_allowed(data, fake_popen, kill_recorder):
    manager = jobs.InternalsManager()
    first = manager.start(_request())
    assert manager.running() is True
    # The fake process is alive until the test says otherwise.
    assert fake_popen[0].poll() is None

    manager.stop(first)

    assert manager.running() is False
    second = manager.start(_request())
    assert second != first
    assert manager.job_dir(second).is_dir()


def test_the_active_flag_survives_a_stop_of_another_job(data, fake_popen, kill_recorder):
    manager = jobs.InternalsManager()
    active = manager.start(_request())
    other = _write_job(
        data / "internals" / "jobs", "int-20261209-061016-abcd", state="running", pid=7
    )

    manager.stop(other.name)

    assert manager.active() == active
    assert manager.job_dir(active).is_dir()


# -------------------------------------------------------------------- export
def test_export_path_names_the_file_after_the_model_and_the_time(data):
    folder = _write_job(data / "internals" / "jobs", "int-20261209-061017-abcd")
    (folder / "result.json").write_text("{}", encoding="utf-8")
    manager = jobs.InternalsManager()

    path, name = manager.export_path("int-20261209-061017-abcd")

    assert path == folder / "result.json"
    assert re.fullmatch(r"jspace-capture-[A-Za-z0-9._-]+-\d{8}-\d{6}\.json", name)
    assert "bubba-154m-hf" in name
    assert name.endswith("-20261209-061011.json")
    assert not any(char in name for char in " :\\/")


def test_export_path_cleans_a_model_name_with_spaces(data):
    folder = _write_job(
        data / "internals" / "jobs",
        "int-20261209-061018-abcd",
        model="my model / v2",
    )
    (folder / "result.json").write_text("{}", encoding="utf-8")
    manager = jobs.InternalsManager()

    _path, name = manager.export_path("int-20261209-061018-abcd")

    assert "my-model-v2" in name
    assert not any(char in name for char in " :\\/")


def test_export_without_a_result_is_404(data):
    _write_job(data / "internals" / "jobs", "int-20261209-061019-abcd")
    manager = jobs.InternalsManager()
    with pytest.raises(HTTPException) as caught:
        manager.export_path("int-20261209-061019-abcd")
    assert caught.value.status_code == 404


def test_export_without_a_model_or_started_at_still_names_a_file(data):
    folder = _write_job(
        data / "internals" / "jobs",
        "int-20261209-061020-abcd",
        model=None,
        started_at=None,
    )
    (folder / "result.json").write_text("{}", encoding="utf-8")
    manager = jobs.InternalsManager()

    _path, name = manager.export_path("int-20261209-061020-abcd")

    assert name.startswith("jspace-capture-model-")
    assert re.fullmatch(r"jspace-capture-[A-Za-z0-9._-]+-\d{8}-\d{6}\.json", name)


# ------------------------------------------------------------------- history
def test_start_and_finish_update_the_history(data, fake_popen, monkeypatch):
    remembered: list[dict] = []
    updated: list[dict] = []

    def remember(kind, ident, label, **fields):
        remembered.append({"kind": kind, "id": ident, "label": label, **fields})
        return {}

    def update(kind, ident, **fields):
        updated.append({"kind": kind, "id": ident, **fields})
        return {}

    monkeypatch.setattr(jobs.history, "remember", remember)
    monkeypatch.setattr(jobs.history, "update", update)
    manager = jobs.InternalsManager()

    job_id = manager.start(_request())

    assert remembered and remembered[0]["kind"] == "capture"
    assert remembered[0]["id"] == job_id
    assert remembered[0]["label"] == "bubba-154m-hf"
    assert remembered[0]["state"] == "running"
    # The summary must never carry the prompt itself.
    assert SECRET[:20] not in remembered[0]["summary"]

    fake_popen[0].done.set()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not updated:
        time.sleep(0.02)

    assert updated, "the finishing capture did not update the history"
    assert updated[0]["state"] == "completed"


def test_a_history_failure_does_not_break_a_capture(data, fake_popen, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("the list is broken")

    monkeypatch.setattr(jobs.history, "remember", boom)
    manager = jobs.InternalsManager()

    job_id = manager.start(_request())

    assert manager.job_dir(job_id).is_dir()
    assert manager.running() is True


def test_a_stop_updates_the_history_state(data, kill_recorder, monkeypatch):
    _write_job(data / "internals" / "jobs", "int-20261209-061021-abcd", state="running", pid=11)
    updated: list[dict] = []
    monkeypatch.setattr(
        jobs.history, "update", lambda kind, ident, **fields: updated.append(fields) or {}
    )
    manager = jobs.InternalsManager()

    manager.stop("int-20261209-061021-abcd")

    assert updated and updated[0]["state"] == "stopped"
