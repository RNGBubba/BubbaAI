"""The J-Space capture manager (Internals phases 3 and 4).

No capture is ever run: ``subprocess.Popen`` is replaced by a fake process, so
no model loads and the GPU is untouched. Every path lives under ``tmp_path``.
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


@pytest.fixture()
def data(tmp_path, monkeypatch):
    """A throwaway data/trainer/root layout with the capture script present."""

    root = tmp_path / "TrainWebsite"
    trainer = root / "trainer"
    trainer.mkdir(parents=True)
    (trainer / "internals.py").write_text("# capture\n", encoding="utf-8")
    data_dir = root / "data"
    data_dir.mkdir()
    monkeypatch.setattr(config, "ROOT", root)
    monkeypatch.setattr(config, "TRAINER", trainer)
    monkeypatch.setattr(config, "DATA", data_dir)
    # No training run is active unless a test says so.
    monkeypatch.setattr(jobs.trainer, "active", lambda: None)
    return data_dir


@pytest.fixture()
def fake_popen(monkeypatch):
    created: list[FakeProcess] = []
    calls: list[dict] = []
    watchers_before = {thread.name for thread in threading.enumerate()}

    def factory(argv, **kwargs):
        process = FakeProcess(pid=os.getpid())
        created.append(process)
        calls.append({"argv": list(argv), "kwargs": kwargs})
        return process

    monkeypatch.setattr(jobs.subprocess, "Popen", factory)
    yield {"created": created, "calls": calls}
    # Let every watchdog finish while the tmp paths are still patched.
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
        "model": "m",
        "started_at": config.now_iso(),
        "finished_at": config.now_iso(),
    }
    payload.update(fields)
    (folder / "job.json").write_text(json.dumps(payload), encoding="utf-8")
    return folder


# ------------------------------------------------------------------- starting
def test_start_writes_the_request_and_launches_the_script(data, fake_popen):
    manager = jobs.InternalsManager()
    job_id = manager.start(_request(steer={"layer": 1, "scale": 2.0}))

    folder = manager.job_dir(job_id)
    assert job_id.startswith("int-")
    request = json.loads((folder / "request.json").read_text(encoding="utf-8"))
    assert request["job_id"] == job_id
    assert request["prompt"] == SECRET
    assert request["steer"] == {"layer": 1, "scale": 2.0}

    job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    assert job["state"] == "running"
    assert job["pid"] == os.getpid()
    assert job["model"] == "bubba-154m-hf"
    assert job["prompt_chars"] == len(SECRET)

    call = fake_popen["calls"][0]
    assert call["argv"][1] == "-u"
    assert call["argv"][2].endswith("internals.py")
    assert call["argv"][3:] == ["--job-dir", str(folder)]
    assert call["kwargs"]["cwd"] == str(data.parent)
    assert call["kwargs"]["env"]["TRAINWEBSITE_JSPACE"] == "1"
    assert call["kwargs"]["env"]["PYTHONUNBUFFERED"] == "1"
    assert call["kwargs"]["stdin"] is jobs.subprocess.DEVNULL


def test_the_prompt_is_not_written_to_the_job_record(data, fake_popen):
    manager = jobs.InternalsManager()
    manager.start(_request())

    folder = next(manager.root.iterdir())
    assert SECRET not in (folder / "job.json").read_text(encoding="utf-8")
    assert SECRET not in json.dumps(manager.jobs())


def test_a_second_capture_is_refused(data, fake_popen):
    manager = jobs.InternalsManager()
    manager.start(_request())
    with pytest.raises(HTTPException) as caught:
        manager.start(_request())
    assert caught.value.status_code == 409
    assert "already running" in str(caught.value.detail)


def test_a_capture_is_refused_while_a_run_is_active(data, fake_popen, monkeypatch):
    monkeypatch.setattr(jobs.trainer, "active", lambda: "20261209-000000-abcd")
    manager = jobs.InternalsManager()
    with pytest.raises(HTTPException) as caught:
        manager.start(_request())
    assert caught.value.status_code == 409
    assert "is using the GPU" in str(caught.value.detail)
    assert not manager.root.exists()


def test_a_missing_script_is_500(data, fake_popen, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "TRAINER", tmp_path / "nowhere")
    manager = jobs.InternalsManager()
    with pytest.raises(HTTPException) as caught:
        manager.start(_request())
    assert caught.value.status_code == 500


def test_an_empty_prompt_is_refused(data, fake_popen):
    manager = jobs.InternalsManager()
    with pytest.raises(HTTPException) as caught:
        manager.start({"model": "m", "prompt": "   "})
    assert caught.value.status_code == 400


def test_a_launch_failure_is_recorded_and_500(data, monkeypatch):
    def broken(*args, **kwargs):
        raise OSError("no interpreter")

    monkeypatch.setattr(jobs.subprocess, "Popen", broken)
    manager = jobs.InternalsManager()
    with pytest.raises(HTTPException) as caught:
        manager.start(_request())
    assert caught.value.status_code == 500
    job = next(manager.root.iterdir())
    payload = json.loads((job / "job.json").read_text(encoding="utf-8"))
    assert payload["state"] == "failed"
    assert "no interpreter" in payload["error"]


# --------------------------------------------------------------------- reading
def test_a_bad_job_id_is_400(data):
    manager = jobs.InternalsManager()
    for bad in ("../x", "", "a" * 90, ".."):
        with pytest.raises(HTTPException) as caught:
            manager.job(bad)
        assert caught.value.status_code == 400


def test_an_unknown_job_is_404(data):
    manager = jobs.InternalsManager()
    with pytest.raises(HTTPException) as caught:
        manager.job("int-20260101-000000-abcd")
    assert caught.value.status_code == 404


def test_a_finished_job_reports_its_result(data, fake_popen):
    manager = jobs.InternalsManager()
    job_id = manager.start(_request())
    folder = manager.job_dir(job_id)
    (folder / "events.jsonl").write_text(
        json.dumps({"event": "meta", "precision": "bf16"})
        + "\n"
        + json.dumps({"event": "done"})
        + "\n",
        encoding="utf-8",
    )
    (folder / "result.json").write_text(json.dumps({"jacobian": {}}), encoding="utf-8")
    fake_popen["created"][0].done.set()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if manager.job(job_id)["state"] == "completed":
            break
        time.sleep(0.02)

    payload = manager.job(job_id)
    assert payload["state"] == "completed"
    assert payload["events"] == 2
    assert payload["precision"] == "bf16"
    assert payload["result"] == {"jacobian": {}}
    assert payload["request"]["prompt"] == SECRET
    assert payload["events_path"].endswith("events.jsonl")
    assert payload["finished_at"]
    assert payload["elapsed_s"] is not None


# -------------------------------------------------------------------- history
def test_jobs_are_newest_first_and_capped(data):
    manager = jobs.InternalsManager()
    for index in range(25):
        _write_job(manager.root, f"int-20260101-0000{index:02d}-abcd")
    items = manager.jobs()
    assert len(items) == 20
    assert items[0]["id"] == "int-20260101-000024-abcd"
    assert [item["id"] for item in items] == sorted((item["id"] for item in items), reverse=True)


def test_pruning_keeps_the_running_job_and_the_newest_20(data):
    manager = jobs.InternalsManager()
    for index in range(24):
        _write_job(manager.root, f"int-20260101-0000{index:02d}-abcd")
    running = _write_job(manager.root, "int-20260101-000099-run1", state="running", pid=os.getpid())
    manager._prune()
    remaining = {path.name for path in manager.root.iterdir()}
    assert running.name in remaining
    assert len(remaining) <= 20


def test_cleanup_marks_a_dead_capture_failed(data):
    manager = jobs.InternalsManager()
    dead = _write_job(manager.root, "int-20260101-000000-dead", state="running", pid=999_999)
    alive = _write_job(manager.root, "int-20260101-000001-live", state="running", pid=os.getpid())
    manager.cleanup_stale()

    dead_payload = json.loads((dead / "job.json").read_text(encoding="utf-8"))
    assert dead_payload["state"] == "failed"
    assert "restart" in dead_payload["message"]
    alive_payload = json.loads((alive / "job.json").read_text(encoding="utf-8"))
    assert alive_payload["state"] == "running"


def test_availability_reports_a_missing_script(data, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "TRAINER", tmp_path / "nowhere")
    manager = jobs.InternalsManager()
    payload = manager.availability()
    assert payload["available"] is False
    assert "missing" in payload["reason"]
    assert payload["running_capture"] is False


def test_availability_says_why_a_capture_must_wait(data, monkeypatch):
    manager = jobs.InternalsManager()
    assert manager.availability()["reason"] == "ready"
    monkeypatch.setattr(jobs.trainer, "active", lambda: "run-123")
    payload = manager.availability()
    assert payload["available"] is True
    assert "run-123" in payload["reason"]
