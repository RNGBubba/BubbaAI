"""The lock file must target the interpreter the project declares (N-R-02)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "requirements.lock"


def _run(lock: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_lock.py"), "--lock", str(lock)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=120,
    )


def test_the_committed_lock_targets_the_declared_interpreter() -> None:
    """The lock names 3.12 and .python-version says 3.12, so the check passes."""

    result = _run(LOCK)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "3.12" in result.stdout


def test_a_lock_from_another_interpreter_fails(tmp_path: Path) -> None:
    """A 3.15 lock next to a 3.12 .python-version is the defect this guards."""

    body = LOCK.read_text(encoding="utf-8")
    lines = [line for line in body.splitlines() if not line.startswith("# interpreter:")]
    broken = tmp_path / "requirements.lock"
    broken.write_text("\n".join(["# interpreter: 3.15.2"] + lines) + "\n", encoding="utf-8")

    result = _run(broken)

    assert result.returncode != 0, result.stdout
    assert "3.15" in (result.stdout + result.stderr)
    assert "3.12" in (result.stdout + result.stderr)


def test_a_local_version_pin_needs_an_extra_index(tmp_path: Path) -> None:
    """`torch==2.15.0+cu132` is not on PyPI, so the lock must name the index."""

    body = LOCK.read_text(encoding="utf-8")
    lines = [line for line in body.splitlines() if not line.startswith("# extra-index:")]
    broken = tmp_path / "requirements.lock"
    broken.write_text("\n".join(lines) + "\n", encoding="utf-8")

    result = _run(broken)

    assert result.returncode != 0, result.stdout
    assert "extra-index" in (result.stdout + result.stderr)
    # The committed lock still passes.
    shutil.copyfile(LOCK, tmp_path / "ok.lock")
    assert _run(tmp_path / "ok.lock").returncode == 0
