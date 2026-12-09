"""A small stdlib HTTP server around an inference backend.

Endpoints:
  GET  /health
  GET  /v1/models
  POST /v1/completions
  POST /v1/chat/completions

The request is rejected with a structured 413 when it exceeds the configured
model window. No path silently truncates a prompt, trains, updates weights or
writes to the checkpoint directory.

Chat is rendered by exactly one renderer, ``bubba.tokenizer.build_chat_text``.
Memory is opt-in: with ``--memory-store`` the server builds a ``MemoryFabric``
and a ``CognitionRuntime`` once, and a chat request with ``use_memory: true``
inserts the rendered evidence pack into the prompt. ``remember: true`` writes
the turn back to memory after generation. Without the flag the server behaves
exactly as a plain completion server.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from ..log import get_logger, new_request_id, set_request_id
from ..tokenizer import ChatTemplateError, build_chat_text, chat_stop_strings
from .backend import ServingBackend

LOG = get_logger("serving")

# The inference server has no authentication (AI-12 / FS-12, accepted by the
# owner for local single-user use). Binding anywhere but loopback would expose
# generation, the memory store and the evidence packs to the network, so a
# non-loopback bind is refused unless the owner opts in explicitly.
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})
ALLOW_REMOTE_ENV = "BUBBA_SERVING_ALLOW_REMOTE"


class RemoteBindRefused(ValueError):
    """A non-loopback bind was requested without the explicit unsafe opt-in."""


def allow_remote_bind() -> bool:
    return os.environ.get(ALLOW_REMOTE_ENV) == "1"


def assert_loopback(host: str) -> None:
    """Refuse a non-loopback bind unless ``BUBBA_SERVING_ALLOW_REMOTE=1``."""

    value = str(host).strip().lower()
    if value in LOOPBACK_HOSTS or allow_remote_bind():
        return
    raise RemoteBindRefused(
        f"refusing to bind {host!r}: the inference server has no authentication and "
        "runs on loopback only. Set "
        f"{ALLOW_REMOTE_ENV}=1 only if you accept that anyone who can reach the "
        "port can use the model and read the memory store."
    )


class QueueTimeout(RuntimeError):
    """No generation slot became free within the configured wait."""


@dataclass(frozen=True)
class ServingConfig:
    model_id: str
    model_path: str
    max_model_len: int = 262144
    default_max_len: int = 32768
    default_max_tokens: int = 256
    host: str = "127.0.0.1"
    port: int = 8000
    max_concurrency: int = 1
    queue_timeout_s: float = 30.0
    jspace: bool = False

    def __post_init__(self) -> None:
        if self.max_model_len < 1:
            raise ValueError("max_model_len must be positive")
        if self.max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")
        if self.queue_timeout_s <= 0:
            raise ValueError("queue_timeout_s must be positive")
        if not 0 < self.default_max_len <= self.max_model_len:
            raise ValueError("default_max_len must be within max_model_len")
        if self.default_max_tokens < 1:
            raise ValueError("default_max_tokens must be positive")


def _json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


class _Handler(BaseHTTPRequestHandler):
    server_version = "BubbaServing/1.0"
    protocol_version = "HTTP/1.1"

    @property
    def app(self) -> BubbaHTTPServer:
        return self.server  # type: ignore[return-value]

    def _start_request(self) -> None:
        """Adopt or generate a request id and start the duration clock."""

        self.request_id = set_request_id(self.headers.get("X-Request-Id") or new_request_id())
        self._started = time.perf_counter()
        self._status = 200

    def _send(self, status: int, payload: Any) -> None:
        body = _json_bytes(payload)
        self._status = status
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.send_header("X-Request-Id", self.request_id)
        self.end_headers()
        self.wfile.write(body)
        LOG.info(
            "request method=%s path=%s status=%d duration_ms=%.1f",
            self.command,
            urlparse(self.path).path,
            status,
            (time.perf_counter() - self._started) * 1000.0,
        )

    def _error(
        self,
        status: int,
        error_type: str,
        message: str,
        *,
        code: str | None = None,
        **extra: Any,
    ) -> None:
        error = {"message": message, "type": error_type}
        if code is not None:
            error["code"] = code
        error.update(extra)
        self._send(status, {"error": error})

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        LOG.debug("%s", format % args)

    # -- request helpers ----------------------------------------------------

    def _read_json(self) -> dict[str, Any] | None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0:
            self._error(400, "invalid_request_error", "request body is required")
            return None
        if length > 8 * 1024 * 1024:
            self._error(
                413, "invalid_request_error", "request body is too large", code="body_too_large"
            )
            return None
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._error(400, "invalid_request_error", f"invalid JSON: {exc}")
            return None
        if not isinstance(payload, dict):
            self._error(400, "invalid_request_error", "request body must be a JSON object")
            return None
        return payload

    def _check_model(self, payload: dict[str, Any]) -> bool:
        model = payload.get("model")
        if model is not None and model != self.app.config.model_id:
            self._error(404, "not_found_error", f"model {model!r} is not served")
            return False
        return True

    def _read_sampling(self, payload: dict[str, Any]) -> tuple[int, float, float] | None:
        config = self.app.config
        try:
            max_tokens = int(payload.get("max_tokens", config.default_max_tokens))
        except (TypeError, ValueError):
            self._error(
                400, "invalid_request_error", "max_tokens must be an integer", param="max_tokens"
            )
            return None
        if max_tokens < 1:
            self._error(
                400, "invalid_request_error", "max_tokens must be at least 1", param="max_tokens"
            )
            return None
        if max_tokens > config.default_max_len:
            self._error(
                413,
                "invalid_request_error",
                f"max_tokens exceeds the default window {config.default_max_len}",
                code="max_tokens_exceeded",
                param="max_tokens",
                limit=config.default_max_len,
            )
            return None
        try:
            temperature = float(payload.get("temperature", 0.0))
            top_p = float(payload.get("top_p", 1.0))
        except (TypeError, ValueError):
            self._error(400, "invalid_request_error", "temperature/top_p must be numeric")
            return None
        if temperature < 0 or not 0 < top_p <= 1:
            self._error(400, "invalid_request_error", "temperature must be >= 0 and top_p in (0,1]")
            return None
        return max_tokens, temperature, top_p

    def _check_window(self, prompt_tokens: int, max_tokens: int) -> bool:
        config = self.app.config
        if prompt_tokens > config.max_model_len:
            self._error(
                413,
                "context_length_exceeded",
                f"prompt has {prompt_tokens} tokens; the exact limit is {config.max_model_len}",
                code="context_length_exceeded",
                limit=config.max_model_len,
                prompt_tokens=prompt_tokens,
            )
            return False
        if prompt_tokens + max_tokens > config.max_model_len:
            self._error(
                413,
                "context_length_exceeded",
                (
                    f"prompt ({prompt_tokens}) plus max_tokens ({max_tokens}) exceeds "
                    f"the exact limit of {config.max_model_len}"
                ),
                code="context_length_exceeded",
                limit=config.max_model_len,
                prompt_tokens=prompt_tokens,
                requested_max_tokens=max_tokens,
            )
            return False
        return True

    def _count(self, text: str) -> int | None:
        try:
            return int(self.app.backend.count_tokens(text))
        except Exception as exc:  # noqa: BLE001
            LOG.exception("token counting failed")
            self._error(500, "backend_error", f"token counting failed: {exc}")
            return None

    # -- routes -------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        self._start_request()
        path = urlparse(self.path).path
        config = self.app.config
        if path == "/health":
            self._send(
                200,
                {
                    "status": "ok",
                    "model": config.model_id,
                    "max_model_len": config.max_model_len,
                    "default_max_len": config.default_max_len,
                    "chat": True,
                    "memory": self.app.runtime is not None,
                    "jspace": config.jspace,
                    "max_concurrency": config.max_concurrency,
                    "training": False,
                    "weights_written": False,
                },
            )
            return
        if path == "/v1/models":
            self._send(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": config.model_id,
                            "object": "model",
                            "owned_by": "bubba",
                            "max_model_len": config.max_model_len,
                            "context_length": config.max_model_len,
                        }
                    ],
                },
            )
            return
        self._error(404, "not_found_error", f"unknown route {path}", code="route_not_found")

    def do_POST(self) -> None:  # noqa: N802
        self._start_request()
        path = urlparse(self.path).path
        if path == "/v1/completions":
            self._completion()
            return
        if path == "/v1/chat/completions":
            self._chat()
            return
        self._error(404, "not_found_error", f"unknown route {path}", code="route_not_found")

    def _completion(self) -> None:
        payload = self._read_json()
        if payload is None:
            return
        prompt = payload.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            self._error(
                400, "invalid_request_error", "prompt must be a non-empty string", param="prompt"
            )
            return
        if not self._check_model(payload):
            return
        sampling = self._read_sampling(payload)
        if sampling is None:
            return
        max_tokens, temperature, top_p = sampling
        prompt_tokens = self._count(prompt)
        if prompt_tokens is None:
            return
        if not self._check_window(prompt_tokens, max_tokens):
            return
        started = time.perf_counter()
        try:
            result, queued_ms = self.app.generate(
                prompt, max_tokens=max_tokens, temperature=temperature, top_p=top_p
            )
        except QueueTimeout as exc:
            self._error(503, "overloaded_error", str(exc), code="queue_timeout")
            return
        except ValueError as exc:
            self._error(400, "invalid_request_error", str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            LOG.exception("generation failed")
            self._error(500, "backend_error", f"{type(exc).__name__}: {exc}")
            return
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self._send(
            200,
            {
                "id": f"cmpl_{int(time.time() * 1000)}",
                "object": "text_completion",
                "created": int(time.time()),
                "model": self.app.config.model_id,
                "choices": [
                    {
                        "text": result.text,
                        "index": 0,
                        "finish_reason": result.finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    "total_tokens": result.prompt_tokens + result.completion_tokens,
                },
                "timings": {
                    "prefill_ms": result.prefill_ms,
                    "decode_ms": result.decode_ms,
                    "total_ms": round(elapsed_ms, 3),
                    "peak_memory_bytes": result.peak_memory_bytes,
                },
                "serving": {
                    "max_model_len": self.app.config.max_model_len,
                    "use_cache": False,
                    "training": False,
                    "weights_written": False,
                    "request_id": self.request_id,
                    "max_concurrency": self.app.config.max_concurrency,
                    "queued_ms": round(queued_ms, 3),
                },
            },
        )

    def _chat(self) -> None:
        payload = self._read_json()
        if payload is None:
            return
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            self._error(
                400, "invalid_request_error", "messages must be a non-empty list", param="messages"
            )
            return
        for message in messages:
            if not isinstance(message, dict) or not isinstance(message.get("content"), str):
                self._error(
                    400,
                    "invalid_request_error",
                    "every message needs a string 'content'",
                    param="messages",
                )
                return
        if not self._check_model(payload):
            return
        sampling = self._read_sampling(payload)
        if sampling is None:
            return
        max_tokens, temperature, top_p = sampling
        use_memory = bool(payload.get("use_memory", False))
        remember = bool(payload.get("remember", False))
        session_id = payload.get("session_id")
        if session_id is not None and not isinstance(session_id, str):
            self._error(
                400, "invalid_request_error", "session_id must be a string", param="session_id"
            )
            return
        query = ""
        for message in reversed(messages):
            if message.get("role") == "user":
                query = str(message["content"])
                break
        if not query:
            self._error(400, "invalid_request_error", "messages need a user turn", param="messages")
            return

        evidence: str | None = None
        memory_meta: dict[str, Any] | None = None
        if use_memory:
            if self.app.runtime is None:
                self._error(
                    400,
                    "invalid_request_error",
                    "memory is not configured; start the server with --memory-store",
                    code="memory_unavailable",
                    param="use_memory",
                )
                return
            try:
                pack = self.app.runtime.evidence_pack(query, session_id=session_id)
            except Exception as exc:  # noqa: BLE001
                self._error(500, "memory_error", f"{type(exc).__name__}: {exc}")
                return
            if pack is not None:
                evidence = pack.prompt_block()
                # XL-05: the workspace is the second half of the context. Its
                # render is appended only when it cannot break the evidence
                # fence (its quotes come from the pack, which is already defused).
                workspace = getattr(self.app.runtime, "last_workspace", None)
                if workspace is not None:
                    try:
                        rendered_workspace = workspace.render()
                    except Exception:  # noqa: BLE001 - the pack alone is enough
                        LOG.exception("workspace render failed")
                        rendered_workspace = ""
                    if rendered_workspace and "<end_evidence>" not in rendered_workspace:
                        evidence = f"{evidence}\n\n{rendered_workspace}"
                memory_meta = {
                    "used": True,
                    "pack_id": pack.id,
                    "items": len(pack.items),
                    "tokens": pack.tokens,
                    "budget": pack.budget,
                }
            else:
                memory_meta = {"used": False, "pack_id": None, "items": 0, "tokens": 0}

        try:
            rendered = build_chat_text(messages, add_generation_prompt=True, evidence=evidence)
        except ChatTemplateError as exc:
            self._error(400, "invalid_request_error", str(exc), param="messages")
            return
        prompt_tokens = self._count(rendered)
        if prompt_tokens is None:
            return
        if not self._check_window(prompt_tokens, max_tokens):
            return
        started = time.perf_counter()
        try:
            result, queued_ms = self.app.generate(
                rendered,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=chat_stop_strings(),
            )
        except QueueTimeout as exc:
            self._error(503, "overloaded_error", str(exc), code="queue_timeout")
            return
        except ValueError as exc:
            self._error(400, "invalid_request_error", str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            LOG.exception("generation failed")
            self._error(500, "backend_error", f"{type(exc).__name__}: {exc}")
            return
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        if remember:
            if self.app.runtime is None or getattr(self.app.runtime, "fabric", None) is None:
                if memory_meta is None:
                    memory_meta = {"used": False, "pack_id": None, "items": 0, "tokens": 0}
                memory_meta["remembered"] = False
                memory_meta["remember_error"] = "memory is not configured"
            else:
                try:
                    outcome = self.app.runtime.remember_turn(
                        f"User: {query}\nAssistant: {result.text}",
                        session_id=session_id,
                    )
                    if memory_meta is None:
                        memory_meta = {"used": False, "pack_id": None, "items": 0, "tokens": 0}
                    memory_meta["remembered"] = True
                    memory_meta["record_id"] = (outcome or {}).get("record_id")
                except Exception as exc:  # noqa: BLE001
                    if memory_meta is None:
                        memory_meta = {"used": False, "pack_id": None, "items": 0, "tokens": 0}
                    memory_meta["remembered"] = False
                    memory_meta["remember_error"] = f"{type(exc).__name__}: {exc}"

        response: dict[str, Any] = {
            "id": f"chatcmpl_{int(time.time() * 1000)}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.app.config.model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result.text},
                    "finish_reason": result.finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.prompt_tokens + result.completion_tokens,
            },
            "timings": {
                "prefill_ms": result.prefill_ms,
                "decode_ms": result.decode_ms,
                "total_ms": round(elapsed_ms, 3),
                "peak_memory_bytes": result.peak_memory_bytes,
            },
            "serving": {
                "max_model_len": self.app.config.max_model_len,
                "use_cache": False,
                "training": False,
                "weights_written": False,
                "memory": self.app.runtime is not None,
                "request_id": self.request_id,
                "max_concurrency": self.app.config.max_concurrency,
                "queued_ms": round(queued_ms, 3),
            },
        }
        if memory_meta is not None:
            response["memory"] = memory_meta
        if self.app.config.jspace and self.app.runtime is not None:
            capture = getattr(self.app.runtime, "capture_jspace", None)
            if capture is not None:
                try:
                    response["jspace"] = capture(
                        rendered,
                        model=getattr(self.app.backend, "model", None),
                        tokenizer=getattr(self.app.backend, "tokenizer", None),
                    )
                except Exception as exc:  # noqa: BLE001
                    LOG.exception("jspace capture failed")
                    response["jspace"] = {"error": f"{type(exc).__name__}: {exc}"}
        self._send(200, response)

    def do_HEAD(self) -> None:  # noqa: N802
        self._start_request()
        self._send(
            405, {"error": {"message": "HEAD is not supported", "type": "method_not_allowed"}}
        )


class BubbaHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        config: ServingConfig,
        backend: ServingBackend,
        runtime: Any | None = None,
    ) -> None:
        self.config = config
        self.backend = backend
        self.runtime = runtime
        # One model, one set of weights: concurrent requests queue on these
        # slots instead of entering the model at the same time. The default of
        # one slot is honest for a single-GPU checkpoint with no KV cache.
        self._slots = threading.BoundedSemaphore(config.max_concurrency)
        super().__init__(address, _Handler)

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | None = None,
    ) -> tuple[Any, float]:
        """Run one generation inside a slot; return the result and the queue wait."""

        waited = time.perf_counter()
        if not self._slots.acquire(timeout=self.config.queue_timeout_s):
            raise QueueTimeout(f"no generation slot free within {self.config.queue_timeout_s:.0f}s")
        try:
            queued_ms = (time.perf_counter() - waited) * 1000.0
            result = self.backend.generate(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop,
            )
        finally:
            self._slots.release()
        return result, queued_ms


def create_server(
    config: ServingConfig,
    backend: ServingBackend,
    *,
    address: tuple[str, int] | None = None,
    runtime: Any | None = None,
) -> BubbaHTTPServer:
    if config.max_model_len != getattr(backend, "max_model_len", config.max_model_len):
        raise ValueError(
            f"backend max_model_len {backend.max_model_len} != config {config.max_model_len}"
        )
    assert_loopback(config.host)
    if address is not None:
        assert_loopback(address[0])
    return BubbaHTTPServer(address or (config.host, config.port), config, backend, runtime)


def serve_forever(server: BubbaHTTPServer) -> None:
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
