"""Phase 5 routes: cancel, history and JSON export.

The recorder and the capture manager are patched here: this file checks the
wiring (status codes, envelopes, file names) and the in-memory history, not the
capture or the trace itself, which their own test files cover.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

TRAINWEBSITE = Path(__file__).resolve().parents[1]
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import history, jobs  # noqa: E402
from app.main import app as fastapi_app  # noqa: E402

HEADERS = {"X-TrainWebsite": "1"}
TRACE = {"trace_id": "rag-20261209-120000-001-abcd", "query": "memory fabric", "persisted": False}


@pytest.fixture(autouse=True)
def _clean_history():
    history.clear()
    yield
    history.clear()


@pytest.fixture(name="client")
def client_fixture() -> TestClient:
    return TestClient(fastapi_app)


# -------------------------------------------------------------------- history
def test_history_starts_empty_and_says_it_is_lost_on_restart(client: TestClient) -> None:
    body = client.get("/api/internals/history").json()
    assert body["items"] == []
    assert body["limit"] == 20
    assert body["restart_loses_it"] is True
    assert "restart" in body["note"].lower()


def test_history_holds_the_newest_first_and_never_more_than_twenty(client: TestClient) -> None:
    for index in range(25):
        history.remember("capture", f"int-{index:02d}", f"model-{index}")
    body = client.get("/api/internals/history").json()
    assert len(body["items"]) == 20
    assert body["items"][0]["id"] == "int-24"
    assert body["items"][-1]["id"] == "int-05"


def test_history_replaces_a_repeat_instead_of_listing_it_twice(client: TestClient) -> None:
    history.remember("capture", "int-1", "bubba-154m-hf", state="running")
    history.update("capture", "int-1", state="completed")
    body = client.get("/api/internals/history").json()
    assert len(body["items"]) == 1
    assert body["items"][0]["state"] == "completed"


def test_history_never_returns_a_trace_payload(client: TestClient) -> None:
    history.remember("trace", TRACE["trace_id"], "memory fabric", payload=dict(TRACE))
    body = client.get("/api/internals/history").json()
    assert "payload" not in body["items"][0]
    assert body["items"][0]["kind"] == "trace"


# --------------------------------------------------------------- cancel: jobs
def test_cancel_requires_the_ui_header(client: TestClient) -> None:
    assert client.post("/api/internals/jspace/jobs/int-1/cancel").status_code == 403


def test_cancel_returns_what_the_manager_reports(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    def fake_stop(job_id: str) -> dict:
        seen.append(job_id)
        return {"job_id": job_id, "state": "stopped", "removed": True, "was_running": True}

    monkeypatch.setattr(jobs.internals, "stop", fake_stop)
    response = client.post("/api/internals/jspace/jobs/int-7/cancel", headers=HEADERS)
    assert response.status_code == 200
    assert response.json()["removed"] is True
    assert seen == ["int-7"]


def test_cancel_of_an_unknown_job_is_a_404(client: TestClient) -> None:
    response = client.post("/api/internals/jspace/jobs/nope/cancel", headers=HEADERS)
    assert response.status_code == 404


# --------------------------------------------------------------- export: jobs
def test_capture_export_serves_the_result_under_a_clear_name(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "result.json"
    path.write_text('{"ok": true}', encoding="utf-8")
    monkeypatch.setattr(
        jobs.internals,
        "export_path",
        lambda job_id: (path, "jspace-capture-bubba-154m-hf-20261209-120000.json"),
    )
    response = client.get("/api/internals/jspace/jobs/int-1/export")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert (
        'filename="jspace-capture-bubba-154m-hf-20261209-120000.json"'
        in response.headers["content-disposition"]
    )
    assert response.content == b'{"ok": true}'


def test_capture_export_of_a_missing_result_is_a_404(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import HTTPException

    def missing(job_id: str):
        raise HTTPException(status_code=404, detail="this capture has no result to export")

    monkeypatch.setattr(jobs.internals, "export_path", missing)
    response = client.get("/api/internals/jspace/jobs/int-1/export")
    assert response.status_code == 404


# -------------------------------------------------------------- cancel: trace
def test_trace_cancel_reports_whether_anything_was_running(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.main.rag_trace.request_cancel", lambda: True)
    assert client.post("/api/internals/rag/cancel", headers=HEADERS).json() == {"cancelled": True}
    monkeypatch.setattr("app.main.rag_trace.request_cancel", lambda: False)
    assert client.post("/api/internals/rag/cancel", headers=HEADERS).json() == {"cancelled": False}


def test_trace_cancel_requires_the_ui_header(client: TestClient) -> None:
    assert client.post("/api/internals/rag/cancel").status_code == 403


def test_a_cancelled_trace_is_a_409(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.main import rag_trace

    def cancelled(*args, **kwargs):
        raise rag_trace.TraceCancelled("the trace was cancelled")

    monkeypatch.setattr("app.main.rag_trace.trace", cancelled)
    response = client.post("/api/internals/rag/trace", json={"query": "memory"}, headers=HEADERS)
    assert response.status_code == 409
    assert "cancelled" in response.text.lower()


# --------------------------------------------------------------- read: traces
def test_one_trace_comes_from_the_memory_first(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    history.remember("trace", TRACE["trace_id"], "memory fabric", payload=dict(TRACE))
    monkeypatch.setattr(
        "app.main.rag_trace.load_trace",
        lambda trace_id: pytest.fail("the in-memory payload must win"),
    )
    response = client.get(f"/api/internals/rag/trace/{TRACE['trace_id']}")
    assert response.status_code == 200
    assert response.json()["trace"]["trace_id"] == TRACE["trace_id"]


def test_one_trace_falls_back_to_disk(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.main.rag_trace.load_trace", lambda trace_id: dict(TRACE))
    response = client.get("/api/internals/rag/trace/rag-from-disk")
    assert response.status_code == 200
    assert response.json()["trace"]["query"] == "memory fabric"


def test_one_trace_that_is_gone_is_a_404(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.main.rag_trace.load_trace", lambda trace_id: None)
    assert client.get("/api/internals/rag/trace/rag-gone").status_code == 404


def test_an_unknown_trace_id_is_a_404(client: TestClient) -> None:
    assert client.get("/api/internals/rag/trace/..%2F..%2Fetc").status_code == 404


def test_trace_export_uses_the_question_in_the_name(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "rag.json"
    path.write_text('{"query": "memory fabric"}', encoding="utf-8")
    monkeypatch.setattr("app.main.rag_trace.trace_path", lambda trace_id: path)
    monkeypatch.setattr("app.main.rag_trace.load_trace", lambda trace_id: dict(TRACE))
    monkeypatch.setattr(
        "app.main.rag_trace.export_name",
        lambda payload: "rag-trace-memory-fabric-20261209-120000.json",
    )
    response = client.get(f"/api/internals/rag/trace/{TRACE['trace_id']}/export")
    assert response.status_code == 200
    assert "rag-trace-memory-fabric-20261209-120000.json" in response.headers["content-disposition"]


def test_trace_export_of_a_bad_id_is_a_404(client: TestClient) -> None:
    assert client.get("/api/internals/rag/trace/bad_id/export").status_code == 404
