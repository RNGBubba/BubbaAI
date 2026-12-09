"""Process-control tests for the training console (audit T-07).

No GPU, no real trainer: ``subprocess.Popen`` is replaced with a fake process
and ``config.pid_alive`` is controlled by the test. The point is the contract
the server depends on:

* start writes ``config.json`` and ``status.json`` before it returns;
* stop writes the ``STOP`` file before it terminates anything;
* a second start while a run is active raises 409;
* ``cleanup_stale`` marks a run whose pid is gone as failed.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from app import config, jobs
from fastapi import HTTPException


class FakeProcess:
    """Minimal stand-in for ``subprocess.Popen``."""

    def __init__(self, argv, **kwargs) -> None:
        self.argv = argv
        self.kwargs = kwargs
        self.pid = 4242
        self._done = threading.Event()
        self.returncode: int | None = None

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self._done.wait(timeout)
        return self.returncode if self.returncode is not None else 0

    def finish(self, code: int = 0) -> None:
        self.returncode = code
        self._done.set()


@pytest.fixture()
def console(tmp_path, monkeypatch):
    """Point the console at a temporary runs directory."""

    runs = tmp_path / "runs"
    runs.mkdir()
    monkeypatch.setattr(config, "RUNS", runs)
    monkeypatch.setattr(config, "pid_alive", lambda pid: False)
    # Never let a test reach the real taskkill path.
    monkeypatch.setattr(config, "kill_tree", lambda pid: None)
    monkeypatch.setattr(jobs.subprocess, "Popen", FakeProcess)
    jobs.trainer._active = None
    jobs.trainer._process = None
    yield runs
    # Stop the fake process and join its watchdog before the monkeypatch is
    # undone, so the thread cannot write into the real runs directory.
    process = jobs.trainer._process
    if process is not None:
        process.finish(0)
    for thread in threading.enumerate():
        if thread.name.startswith("watch-"):
            thread.join(timeout=5)
    jobs.trainer._active = None
    jobs.trainer._process = None


def _run_config() -> dict:
    return {
        "name": "test run",
        "model": "non-moe",
        "dataset_id": "roneneldan__TinyStories/default/train",
        "max_steps": 1,
    }


def test_start_writes_config_and_status(console: Path) -> None:
    run_id = jobs.trainer.start(_run_config())

    folder = console / run_id
    assert (folder / "config.json").is_file()
    status = config.read_json(folder / "status.json", {})
    assert status["state"] in {"starting", "running"}
    assert status["pid"] == 4242
    assert (folder / "config.json").is_file()
    assert config.read_json(folder / "config.json", {})["run_id"] == run_id


def test_stop_writes_stop_file_before_terminating(console: Path) -> None:
    run_id = jobs.trainer.start(_run_config())

    jobs.trainer.stop(run_id)

    folder = console / run_id
    assert (folder / "STOP").is_file(), "stop must set the STOP file first"
    status = config.read_json(folder / "status.json", {})
    assert status["state"] in {"stopping", "stopped"}


def test_second_start_while_active_is_refused(console: Path, monkeypatch) -> None:
    jobs.trainer.start(_run_config())
    # The guard reads the pid of the active run; make that pid look alive.
    monkeypatch.setattr(config, "pid_alive", lambda pid: int(pid or 0) == 4242)

    with pytest.raises(HTTPException) as excinfo:
        jobs.trainer.start(_run_config())

    assert excinfo.value.status_code == 409


def test_cleanup_stale_marks_dead_pid_failed(console: Path) -> None:
    run_id = "20260101-000000-dead"
    folder = console / run_id
    folder.mkdir(parents=True)
    config.write_json(folder / "config.json", {"run_id": run_id, "name": "stale"})
    config.write_json(
        folder / "status.json",
        {"state": "running", "pid": 999999, "message": "left over"},
    )

    jobs.trainer.cleanup_stale()

    status = config.read_json(folder / "status.json", {})
    assert status["state"] == "failed"
    assert "no longer running" in str(status.get("message", ""))


def test_stop_on_finished_run_is_a_no_op(console: Path) -> None:
    run_id = "20260101-000001-done"
    folder = console / run_id
    folder.mkdir(parents=True)
    config.write_json(folder / "config.json", {"run_id": run_id})
    config.write_json(folder / "status.json", {"state": "completed", "pid": 1})

    jobs.trainer.stop(run_id)

    assert not (folder / "STOP").exists()
    assert config.read_json(folder / "status.json", {})["state"] == "completed"


def test_start_and_stop_leave_no_stray_folders(console: Path) -> None:
    """The watchdog must not write into the real runs directory (T-21)."""

    real = Path(__file__).resolve().parents[1] / "TrainWebsite" / "runs"
    before = {path.name for path in real.iterdir()} if real.is_dir() else set()

    run_id = jobs.trainer.start(_run_config())
    jobs.trainer.stop(run_id)
    for thread in threading.enumerate():
        if thread.name.startswith("watch-"):
            thread.join(timeout=5)

    after = {path.name for path in real.iterdir()} if real.is_dir() else set()
    assert after == before
