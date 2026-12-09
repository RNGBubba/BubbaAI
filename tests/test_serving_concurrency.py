"""AI-09: two real threads, two real sockets, one model.

The server is a real ``ThreadingHTTPServer`` on a real port. Each test starts
two OS threads that each open their own connection, so the check exercises the
same path a client uses. The fake backend records how many generations were
inside it at the same time; that number is the assertion.
"""

from __future__ import annotations

import http.client
import json
import threading
import time

from bubba.serving.backend import GenerationResult
from bubba.serving.server import ServingConfig, create_server


class SlowBackend:
    model_id = "slow-bubba"
    max_model_len = 262144

    def __init__(self, expect_parallel: int = 1, delay: float = 0.05) -> None:
        self.expect_parallel = expect_parallel
        self.delay = delay
        self._lock = threading.Lock()
        self.active = 0
        self.peak = 0
        self.calls = 0

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | None = None,
    ):
        with self._lock:
            self.active += 1
            self.calls += 1
            self.peak = max(self.peak, self.active)
        try:
            # Wait for a peer only when the test expects one; a serialised
            # server simply times out here and the peak stays at 1.
            deadline = time.time() + 2.0
            while self.active < self.expect_parallel and time.time() < deadline:
                time.sleep(0.005)
            time.sleep(self.delay)
        finally:
            with self._lock:
                self.active -= 1
        return GenerationResult(
            text=" ok",
            prompt_tokens=self.count_tokens(prompt),
            completion_tokens=1,
            prefill_ms=0.5,
            decode_ms=0.5,
            finish_reason="stop",
        )


def _start(max_concurrency: int, backend: SlowBackend):
    config = ServingConfig(
        model_id=backend.model_id,
        model_path="/tmp/fake",
        max_model_len=backend.max_model_len,
        default_max_len=32768,
        default_max_tokens=16,
        host="127.0.0.1",
        port=0,
        max_concurrency=max_concurrency,
    )
    server = create_server(config, backend, address=("127.0.0.1", 0))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _stop(server, thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def _header(headers: dict[str, str], name: str) -> str | None:
    for key, value in headers.items():
        if key.lower() == name.lower():
            return value
    return None


def _post(server, payload: dict, results: list, index: int, request_id: str | None = None) -> None:
    headers = {"Content-Type": "application/json"}
    if request_id:
        headers["X-Request-Id"] = request_id
    connection = http.client.HTTPConnection("127.0.0.1", int(server.server_address[1]), timeout=15)
    try:
        connection.request("POST", "/v1/completions", body=json.dumps(payload), headers=headers)
        response = connection.getresponse()
        body = json.loads(response.read().decode("utf-8"))
        results[index] = (response.status, dict(response.getheaders()), body)
    finally:
        connection.close()


def test_a_queued_request_times_out_with_503():
    backend = SlowBackend(expect_parallel=1, delay=0.5)
    config = ServingConfig(
        model_id=backend.model_id,
        model_path="/tmp/fake",
        max_model_len=backend.max_model_len,
        default_max_len=32768,
        default_max_tokens=16,
        host="127.0.0.1",
        port=0,
        max_concurrency=1,
        queue_timeout_s=0.1,
    )
    server = create_server(config, backend, address=("127.0.0.1", 0))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    results: list = [None, None]
    try:
        first = threading.Thread(
            target=_post, args=(server, {"prompt": "one", "max_tokens": 4}, results, 0)
        )
        first.start()
        time.sleep(0.2)
        second = threading.Thread(
            target=_post, args=(server, {"prompt": "two", "max_tokens": 4}, results, 1)
        )
        second.start()
        first.join(timeout=15)
        second.join(timeout=15)
    finally:
        _stop(server, thread)

    assert results[0][0] == 200, results[0]
    assert results[1][0] == 503, results[1]
    assert results[1][2]["error"]["code"] == "queue_timeout"


def _run_two(server) -> list:
    results: list = [None, None]
    threads = [
        threading.Thread(
            target=_post,
            args=(server, {"prompt": "hello world", "max_tokens": 4}, results, index),
        )
        for index in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)
    return results


def test_two_threads_queue_on_one_slot():
    backend = SlowBackend(expect_parallel=1)
    server, thread = _start(1, backend)
    try:
        results = _run_two(server)
    finally:
        _stop(server, thread)

    assert backend.calls == 2
    assert backend.peak == 1, f"two generations overlapped: peak={backend.peak}"
    for status, headers, body in results:
        assert status == 200
        assert body["serving"]["max_concurrency"] == 1
        assert body["serving"]["queued_ms"] >= 0
        assert _header(headers, "X-Request-Id") == body["serving"]["request_id"]
    assert results[0][1]["X-Request-Id"] != results[1][1]["X-Request-Id"]


def test_two_threads_run_together_with_two_slots():
    backend = SlowBackend(expect_parallel=2)
    server, thread = _start(2, backend)
    try:
        results = _run_two(server)
    finally:
        _stop(server, thread)

    assert backend.calls == 2
    assert backend.peak == 2, f"the second slot was not used: peak={backend.peak}"
    for status, _headers, body in results:
        assert status == 200
        assert body["serving"]["max_concurrency"] == 2


def test_request_id_is_echoed_and_health_reports_concurrency():
    backend = SlowBackend(expect_parallel=1)
    server, thread = _start(1, backend)
    try:
        results: list = [None]
        _post(
            server,
            {"prompt": "hello", "max_tokens": 2},
            results,
            0,
            request_id="client-supplied-1",
        )
        connection = http.client.HTTPConnection(
            "127.0.0.1", int(server.server_address[1]), timeout=10
        )
        try:
            connection.request("GET", "/health")
            health = json.loads(connection.getresponse().read().decode("utf-8"))
        finally:
            connection.close()
    finally:
        _stop(server, thread)

    status, headers, body = results[0]
    assert status == 200
    assert _header(headers, "X-Request-Id") == "client-supplied-1"
    assert body["serving"]["request_id"] == "client-supplied-1"
    assert health["max_concurrency"] == 1
