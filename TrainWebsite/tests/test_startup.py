"""The app must start as a real server process, not only under TestClient.

``TestClient`` imports the ASGI app in this process; it does not prove that
``uvicorn app.main:app`` starts, binds a port and answers. This test starts the
real process on a free port, waits for ``/api/health``, checks the read routes
and stops it. It never uses port 8765, which the owner may be running.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

TRAINWEBSITE = Path(__file__).resolve().parent.parent


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _status(port: int, path: str) -> int:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as response:
        return int(response.status)


def _stop(process: subprocess.Popen[str]) -> None:
    process.terminate()
    try:
        process.wait(timeout=10)
        return
    except subprocess.TimeoutExpired:
        pass
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            capture_output=True,
            check=False,
        )
    else:
        process.kill()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


@pytest.mark.slow
def test_app_starts_and_serves_the_api() -> None:
    port = _free_port()
    assert port != 8765

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=str(TRAINWEBSITE),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.monotonic() + 30
        ready = False
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            if process.poll() is not None:
                break
            try:
                if _status(port, "/api/health") == 200:
                    ready = True
                    break
            except (urllib.error.URLError, OSError) as exc:
                last_error = exc
            time.sleep(0.25)

        if process.poll() is not None:
            output = process.stdout.read() if process.stdout else ""
            pytest.fail(f"the server exited before it was ready:\n{output}")
        assert ready, f"the server did not become ready: {last_error}"

        for path in ("/api/health", "/api/models", "/api/runs", "/api/datasets/jobs"):
            assert _status(port, path) == 200, path
    finally:
        _stop(process)
