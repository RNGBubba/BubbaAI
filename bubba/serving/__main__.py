"""CLI: ``python -m bubba.serving --model <export>``."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from ..log import configure, get_logger, new_request_id
from .backend import TransformersBackend
from .server import (
    ALLOW_REMOTE_ENV,
    RemoteBindRefused,
    ServingConfig,
    allow_remote_bind,
    assert_loopback,
    create_server,
    serve_forever,
)

LOG = get_logger("serving.cli")


def _open_fabric(store_dir: Path):
    """Open the memory fabric for a store directory (``.../store``)."""

    from ..cognition.memory import MemoryConfig, MemoryFabric

    store = store_dir.resolve()
    root = store.parent
    config = MemoryConfig(
        root=root,
        store=store,
        vault=root / "vault",
        inbox=root / "inbox",
        reports=root / "reports",
        db_path=store / "memory.sqlite3",
    )
    return MemoryFabric(config)


def _untrained_reason(path: Path) -> str | None:
    """Return a human-readable reason when an export is known not to be trained."""
    try:
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        config = {}
    if config.get("bubba_fine_tuned"):
        return None
    if config.get("bubba_untrained"):
        return "random initialization at seed 0"
    try:
        readme = " ".join(
            (path / "README.md").read_text(encoding="utf-8", errors="replace").split()
        ).lower()
    except OSError:
        readme = ""
    if "must not be presented as a trained model" in readme or "not a trained checkpoint" in readme:
        return "an early development checkpoint that is not trained for language quality"
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inference-only HTTP server for a Bubba export")
    parser.add_argument(
        "--model",
        default=str(Path("exports") / "bubba-1_785b-256k-non-moe"),
        help="exported checkpoint directory",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-model-len", type=int, default=262144)
    parser.add_argument("--default-max-len", type=int, default=32768)
    parser.add_argument("--default-max-tokens", type=int, default=256)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=1,
        help="generations allowed at once; further requests queue (default 1)",
    )
    parser.add_argument(
        "--jspace",
        action="store_true",
        help="capture a J-space readout for each chat request (needs --memory-store)",
    )
    parser.add_argument(
        "--memory-store",
        default=None,
        help=(
            "store directory holding memory.sqlite3; enables use_memory/remember "
            "on /v1/chat/completions"
        ),
    )
    args = parser.parse_args(argv)
    configure(
        level=os.environ.get("BUBBA_LOG_LEVEL", "INFO"),
        path=os.environ.get("BUBBA_LOG_FILE") or None,
    )
    if args.max_concurrency < 1:
        parser.error("--max-concurrency must be at least 1")
    # AI-12 / FS-12: fail before the model loads, so a typo costs nothing.
    try:
        assert_loopback(args.host)
    except RemoteBindRefused as exc:
        parser.error(str(exc))
    # N-AI-03: --jspace without a store captures nothing; refuse instead of
    # accepting the flag and staying silent.
    if args.jspace and not args.memory_store:
        parser.error("--jspace needs --memory-store: a capture is stored as a memory record")
    if allow_remote_bind() and args.host.strip().lower() not in {
        "127.0.0.1",
        "localhost",
        "::1",
        "[::1]",
    }:
        LOG.warning(
            "binding %s with %s=1: this server has NO authentication; anyone who can "
            "reach the port can use the model and read the memory store",
            args.host,
            ALLOW_REMOTE_ENV,
        )
    path = Path(args.model).resolve()
    if not path.exists():
        parser.error(f"model directory does not exist: {path}")
    untrained_reason = _untrained_reason(path)
    if untrained_reason:
        LOG.warning(
            "this export is not a trained language model (%s); serving the base alone "
            "produces token salad, serve a merged adapter export instead",
            untrained_reason,
        )
    backend = TransformersBackend(
        path,
        device=args.device,
        dtype=args.dtype,
        max_model_len=args.max_model_len,
    )
    # Budgets and evidence packing must count real tokens, not characters.
    from ..util import set_token_counter

    set_token_counter(backend.count_tokens)
    if args.max_model_len > backend.max_model_len:
        LOG.warning(
            "--max-model-len %d exceeds the checkpoint limit %d; the server will advertise %d",
            args.max_model_len,
            backend.max_model_len,
            backend.max_model_len,
        )
    runtime = None
    if args.memory_store:
        store_dir = Path(args.memory_store).resolve()
        if not (store_dir / "memory.sqlite3").is_file():
            parser.error(f"no memory.sqlite3 in {store_dir}")
        from ..cognition.runtime import CognitionRuntime

        runtime = CognitionRuntime(fabric=_open_fabric(store_dir))
    config = ServingConfig(
        model_id=path.name,
        model_path=str(path),
        max_model_len=backend.max_model_len,
        default_max_len=min(args.default_max_len, backend.max_model_len),
        default_max_tokens=args.default_max_tokens,
        host=args.host,
        port=args.port,
        max_concurrency=args.max_concurrency,
        jspace=bool(args.jspace),
    )
    print(
        json.dumps(
            {
                "model": config.model_id,
                "model_path": config.model_path,
                "max_model_len": config.max_model_len,
                "default_max_len": config.default_max_len,
                "host": config.host,
                "port": config.port,
                "training": False,
                "weights_written": False,
                "untrained": bool(untrained_reason),
                "untrained_reason": untrained_reason,
                "weights_sha256": backend.weights_sha256,
                "memory_store": str(Path(args.memory_store).resolve())
                if args.memory_store
                else None,
                "max_concurrency": config.max_concurrency,
                "jspace": config.jspace,
                "chat": True,
                "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "request_id": new_request_id(),
            },
            indent=2,
        ),
        flush=True,
    )
    server = create_server(config, backend, runtime=runtime)
    try:
        serve_forever(server)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
