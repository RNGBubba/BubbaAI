"""TW-06 / T-16: the server and the trainer both write status.json.

Two real processes update the same file. Without the lock the read-modify-write
loses fields; with it, every key survives and the lock is exclusive across
processes (not only across threads).
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINWEBSITE = HERE.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app.lockfile import file_lock, lock_path  # noqa: E402

WRITER = HERE / "_status_writer.py"
HOLDER = HERE / "_lock_holder.py"


def _spawn(script: Path, *args: str) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, str(script), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def test_two_processes_keep_every_field(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "status.json").write_text("{}\n", encoding="utf-8")

    processes = [_spawn(WRITER, str(folder), key, "40") for key in ("alpha", "beta")]
    for process in processes:
        _, err = process.communicate(timeout=120)
        assert process.returncode == 0, err

    payload = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    assert payload["alpha"] == 39
    assert payload["beta"] == 39


def test_lock_is_exclusive_across_processes(tmp_path: Path) -> None:
    target = tmp_path / "status.json.lock"
    holder = _spawn(HOLDER, str(target), "0.6")
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "locked"
        started = time.monotonic()
        with file_lock(target, timeout=10):
            waited = time.monotonic() - started
        assert waited >= 0.3, f"the lock was not exclusive (waited {waited:.2f}s)"
    finally:
        holder.communicate(timeout=30)


def test_lock_file_is_a_sidecar(tmp_path: Path) -> None:
    assert lock_path(tmp_path / "status.json").name == "status.json.lock"
