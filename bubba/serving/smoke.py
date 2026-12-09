"""Execute one real HTTP completion against an export and save evidence.

This starts the same server used by the CLI on an ephemeral loopback port,
loads the checkpoint with plain Transformers, sends one short request, and
writes a report. It never calls an optimizer or writes a checkpoint file.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from ..util import sha256_file
from .backend import TransformersBackend
from .prompts import get_prompt
from .server import ServingConfig, create_server


def _post(url: str, payload: dict) -> tuple[int, dict]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return int(response.status), json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return int(exc.code), json.loads(exc.read().decode("utf-8"))


def run_smoke(model_path: str | Path, report_path: str | Path) -> dict:
    path = Path(model_path).resolve()
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    weights = path / "model.safetensors"
    before = {
        "weights_sha256": sha256_file(weights) if weights.exists() else None,
        "config_sha256": sha256_file(path / "config.json"),
    }
    report: dict = {
        "claim": "inference-only serving layer accepted a real HTTP completion",
        "command": (
            'python -c "from bubba.serving.smoke import run_smoke; '
            f'run_smoke({str(path)!r}, {str(report_path)!r})"'
        ),
        "model": str(path),
        "model_id": path.name,
        "weights_sha256": before["weights_sha256"],
        "config_sha256": before["config_sha256"],
        "training": False,
        "weights_written": False,
        "optimizer": False,
        "saved": False,
        "device": "cuda",
        "samples": 1,
        "control": "single deterministic completion; no serving control",
        "result": "started",
        "limitations": [
            "One deterministic completion on one prompt; this is a serving smoke, not a benchmark.",
            "No full 262,144-token prompt is run on the 12 GB RTX 3060.",
            "The report hashes the weights before and after serving to prove no write.",
        ],
        "status": "started",
    }
    started = time.perf_counter()
    try:
        backend = TransformersBackend(path, max_model_len=262144)
        config = ServingConfig(
            model_id=path.name,
            model_path=str(path),
            max_model_len=262144,
            default_max_len=32768,
            default_max_tokens=256,
            host="127.0.0.1",
            port=0,
        )
        server = create_server(config, backend, address=("127.0.0.1", 0))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = int(server.server_address[1])
        base = f"http://127.0.0.1:{port}"
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=30) as response:
                report["health"] = json.loads(response.read().decode("utf-8"))
            prompt = get_prompt("smoke_completion")
            status, body = _post(
                f"{base}/v1/completions",
                {"model": path.name, "prompt": prompt, "max_tokens": 1, "temperature": 0},
            )
            report["request"] = {"prompt": prompt, "max_tokens": 1, "temperature": 0}
            report["http_status"] = status
            report["response"] = body
            report["result"] = "http_200" if status == 200 else "failed"
            report["status"] = "ok" if status == 200 else "failed"
            if status != 200:
                report["error"] = body
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=10)
        after = {
            "weights_sha256": sha256_file(weights) if weights.exists() else None,
            "config_sha256": sha256_file(path / "config.json"),
        }
        report["weights_unchanged"] = before == after
        if before != after:
            report["status"] = "failed"
            report["error"] = "export files changed during serving smoke"
    except Exception as exc:  # noqa: BLE001
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        import traceback

        report["traceback"] = traceback.format_exc()[-4000:]
    report["wall_seconds"] = round(time.perf_counter() - started, 3)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return report
