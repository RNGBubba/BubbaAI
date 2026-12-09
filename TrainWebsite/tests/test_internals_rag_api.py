"""Routes for the Graph RAG trace (phase 2 of TrainWebsiteExpansion.md).

The recorder is replaced by a stub: these tests check the route, the schema and
the error mapping, not the retrieval. Nothing here copies the store.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

TRAINWEBSITE = Path(__file__).resolve().parent.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app.main import app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

HEADERS = {"X-TrainWebsite": "1"}
SMALL = {
    "trace_id": "rag-20261209-000000-000",
    "query": "memory",
    "persisted": False,
    "store_written": False,
    "items": [],
}


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


def test_trace_returns_the_payload(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []

    def fake(query: str, **kwargs):
        calls.append({"query": query, **kwargs})
        return dict(SMALL)

    monkeypatch.setattr("app.main.rag_trace.trace", fake)
    response = client.post("/api/internals/rag/trace", json={"query": "memory"}, headers=HEADERS)
    assert response.status_code == 200
    assert response.json() == SMALL
    assert calls == [
        {"query": "memory", "budget": "standard", "max_tokens": None, "reason": None, "limit": None}
    ]


def test_every_option_is_forwarded(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []

    def fake(query: str, **kwargs):
        calls.append({"query": query, **kwargs})
        return dict(SMALL)

    monkeypatch.setattr("app.main.rag_trace.trace", fake)
    response = client.post(
        "/api/internals/rag/trace",
        json={
            "query": "what is the memory",
            "budget": "deep",
            "max_tokens": 4096,
            "reason": "deep pack for the long answer",
            "limit": 40,
        },
        headers=HEADERS,
    )
    assert response.status_code == 200
    assert calls[0] == {
        "query": "what is the memory",
        "budget": "deep",
        "max_tokens": 4096,
        "reason": "deep pack for the long answer",
        "limit": 40,
    }


def test_mutation_header_is_required(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.main.rag_trace.trace", lambda *a, **k: dict(SMALL))
    response = client.post("/api/internals/rag/trace", json={"query": "memory"})
    assert response.status_code == 403


def test_empty_query_is_rejected_by_the_schema(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    called: list[str] = []

    def fake(query: str, **kwargs):
        called.append(query)
        return dict(SMALL)

    monkeypatch.setattr("app.main.rag_trace.trace", fake)
    response = client.post("/api/internals/rag/trace", json={"query": ""}, headers=HEADERS)
    assert response.status_code == 422
    assert called == []


def test_unknown_budget_is_rejected_by_the_schema(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.main.rag_trace.trace", lambda *a, **k: dict(SMALL))
    response = client.post(
        "/api/internals/rag/trace", json={"query": "memory", "budget": "huge"}, headers=HEADERS
    )
    assert response.status_code == 422


def test_caps_are_enforced_by_the_schema(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.main.rag_trace.trace", lambda *a, **k: dict(SMALL))
    for body in (
        {"query": "m", "max_tokens": 1},
        {"query": "m", "max_tokens": 300000},
        {"query": "m", "limit": 0},
        {"query": "m", "limit": 121},
        {"query": "x" * 2001},
    ):
        response = client.post("/api/internals/rag/trace", json=body, headers=HEADERS)
        assert response.status_code == 422, body


def test_value_error_becomes_400(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake(*args, **kwargs):
        raise ValueError("the deep budget requires an explicit reason")

    monkeypatch.setattr("app.main.rag_trace.trace", fake)
    response = client.post(
        "/api/internals/rag/trace", json={"query": "memory", "budget": "deep"}, headers=HEADERS
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "the deep budget requires an explicit reason"


def test_missing_store_becomes_404(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake(*args, **kwargs):
        raise FileNotFoundError("memory store not found at store/memory.sqlite3")

    monkeypatch.setattr("app.main.rag_trace.trace", fake)
    response = client.post("/api/internals/rag/trace", json={"query": "memory"}, headers=HEADERS)
    assert response.status_code == 404
    assert "memory store not found" in response.json()["detail"]


def test_os_error_becomes_503(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake(*args, **kwargs):
        raise OSError("disk gone")

    monkeypatch.setattr("app.main.rag_trace.trace", fake)
    response = client.post("/api/internals/rag/trace", json={"query": "memory"}, headers=HEADERS)
    assert response.status_code == 503
    assert "memory snapshot unavailable" in response.json()["detail"]


def test_latest_returns_none_without_a_record(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.main.rag_trace.last_trace", lambda: None)
    response = client.get("/api/internals/rag/latest")
    assert response.status_code == 200
    assert response.json() == {"trace": None}


def test_latest_returns_the_record(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.main.rag_trace.last_trace", lambda: dict(SMALL))
    response = client.get("/api/internals/rag/latest")
    assert response.status_code == 200
    assert response.json()["trace"]["trace_id"] == SMALL["trace_id"]


def test_status_reports_the_rag_view(client: TestClient) -> None:
    response = client.get("/api/internals/status")
    assert response.status_code == 200
    view = response.json()["views"]["rag"]
    assert view["available"] is True
    assert view["reason"] == ""
