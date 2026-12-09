"""Routes for the J-Space capture (phases 3 and 4 of TrainWebsiteExpansion.md).

The manager is replaced by a stub: these tests check the routes, the caps and
the event stream, not the subprocess. Nothing here loads a model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TRAINWEBSITE = Path(__file__).resolve().parent.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import jobs  # noqa: E402
from app.main import app  # noqa: E402
from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

HEADERS = {"X-TrainWebsite": "1"}
CONTRACT = TRAINWEBSITE / "CONTRACT.md"


class StubManager:
    """The surface `app/jobs.py` provides, without a process."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.started: list[dict] = []
        self.fail: Exception | None = None
        self.running_value = False
        self.job_state = "running"
        self.known: dict[str, bool] = {"j1": True}
        self.available = {
            "available": True,
            "reason": "",
            "active_job": None,
            "running_capture": False,
        }

    def cleanup_stale(self) -> None:
        return None

    def active(self) -> str | None:
        return None

    def running(self) -> bool:
        return self.running_value

    def availability(self) -> dict:
        return dict(self.available)

    def start(self, request: dict) -> str:
        if self.fail is not None:
            raise self.fail
        self.started.append(request)
        return "int-test"

    def jobs(self) -> list[dict]:
        return [{"id": "int-test", "state": "running", "model": "tiny"}]

    def job(self, job_id: str) -> dict:
        if job_id not in self.known:
            raise HTTPException(status_code=404, detail="capture not found")
        return {"id": job_id, "state": self.job_state, "events": 3}

    def job_dir(self, job_id: str) -> Path:
        return self.root / job_id

    def events_path(self, job_id: str) -> Path:
        if job_id not in self.known:
            raise HTTPException(status_code=404, detail="capture not found")
        return self.root / job_id / "events.jsonl"


@pytest.fixture()
def manager(tmp_path, monkeypatch):
    stub = StubManager(tmp_path)
    monkeypatch.setattr(jobs, "internals", stub, raising=False)
    return stub


@pytest.fixture()
def client():
    return TestClient(app)


def _write_events(manager: StubManager, job_id: str = "j1") -> int:
    folder = manager.root / job_id
    folder.mkdir(parents=True, exist_ok=True)
    lines = [
        {"event": "meta", "tokens": 3, "layers": [0, 1]},
        {"event": "layer", "layer": 0, "top1": [7]},
        {"event": "done", "elapsed_s": 1.25},
    ]
    text = "\n".join(json.dumps(line) for line in lines) + "\n"
    (folder / "events.jsonl").write_text(text, encoding="utf-8")
    return len(text.splitlines()[0].encode("utf-8")) + 1


# ------------------------------------------------------------------- capture
def test_a_valid_capture_starts_a_job(manager, client):
    body = {
        "model": "bubba-154m-hf",
        "prompt": "the quick brown fox",
        "layers": [0, 3, 6],
        "positions": [-1],
        "top_k": 4,
        "steer": {"layer": 3, "scale": 2.0},
    }
    response = client.post("/api/internals/jspace/capture", json=body, headers=HEADERS)
    assert response.status_code == 202, response.text
    assert response.json() == {"job_id": "int-test"}
    assert manager.started
    sent = manager.started[0]
    assert sent["model"] == "bubba-154m-hf"
    assert sent["top_k"] == 4
    assert sent["steer"] == {"layer": 3, "scale": 2.0}


def test_the_ui_header_is_required(manager, client):
    response = client.post("/api/internals/jspace/capture", json={"model": "m", "prompt": "p"})
    assert response.status_code == 403
    assert manager.started == []


def test_a_running_run_is_a_409(manager, client):
    manager.fail = HTTPException(status_code=409, detail="run r1 is using the GPU")
    response = client.post(
        "/api/internals/jspace/capture",
        json={"model": "m", "prompt": "p"},
        headers=HEADERS,
    )
    assert response.status_code == 409
    assert "r1" in response.json()["error"]["message"]


@pytest.mark.parametrize(
    "body",
    [
        {"model": "m", "prompt": "p", "top_k": 0},
        {"model": "m", "prompt": "p", "top_k": 21},
        {"model": "m", "prompt": ""},
        {"model": "", "prompt": "p"},
        {"model": "m", "prompt": "p", "positions": list(range(33))},
        {"model": "m", "prompt": "p", "layers": list(range(13))},
        {"model": "m", "prompt": "p", "layers": [-1]},
        {"model": "m", "prompt": "p", "layers": [2, 2]},
        {"model": "m", "prompt": "p", "steer": "left"},
    ],
)
def test_bad_bodies_are_rejected_before_a_job_starts(manager, client, body):
    response = client.post("/api/internals/jspace/capture", json=body, headers=HEADERS)
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "validation_error"
    assert manager.started == []


# ---------------------------------------------------------------------- jobs
def test_the_job_list(manager, client):
    response = client.get("/api/internals/jspace/jobs")
    assert response.status_code == 200
    assert response.json()["items"][0]["id"] == "int-test"


def test_job_detail_and_404(manager, client):
    assert client.get("/api/internals/jspace/jobs/j1").json()["state"] == "running"
    missing = client.get("/api/internals/jspace/jobs/nope")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "http_404"


# -------------------------------------------------------------------- stream
def test_the_stream_replays_every_event_then_ends(manager, client):
    _write_events(manager)
    with client.stream("GET", "/api/internals/jspace/jobs/j1/events") as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        body = "".join(response.iter_text())
    assert "retry: 3000" in body
    assert "event: meta" in body
    assert "event: layer" in body
    assert "event: done" in body
    assert body.count("event: ") == 3
    # The payload travels with the event, so the page needs no second request.
    assert '"tokens": 3' in body


def test_the_stream_can_start_at_an_offset(manager, client):
    offset = _write_events(manager)
    with client.stream("GET", f"/api/internals/jspace/jobs/j1/events?offset={offset}") as response:
        body = "".join(response.iter_text())
    assert "event: meta" not in body
    assert "event: done" in body


def test_an_unknown_job_has_no_stream(manager, client):
    response = client.get("/api/internals/jspace/jobs/nope/events")
    assert response.status_code == 404


def test_a_killed_capture_ends_the_stream_with_an_error(manager, client):
    # No events at all and the manager says the job is over: the page must not
    # wait forever.
    (manager.root / "j1").mkdir(parents=True, exist_ok=True)
    (manager.root / "j1" / "events.jsonl").write_text("", encoding="utf-8")
    manager.running_value = False
    manager.job_state = "failed"
    with client.stream("GET", "/api/internals/jspace/jobs/j1/events") as response:
        body = "".join(response.iter_text())
    assert "event: error" in body
    assert "state=failed" in body


# -------------------------------------------------------------------- status
def test_status_reports_what_jspace_can_do(manager, client, monkeypatch):
    monkeypatch.setattr(
        "app.internals.status",
        lambda: {
            "store": {"present": True},
            "snapshot": {},
            "graph": {},
            "views": {"rag": {"available": False, "reason": "later"}},
            "error": None,
        },
    )
    manager.available = {
        "available": False,
        "reason": "run r1 is using the GPU",
        "active_job": None,
        "running_capture": False,
    }
    monkeypatch.setattr(jobs.trainer, "active", lambda: "r1")
    body = client.get("/api/internals/status").json()
    assert body["views"]["jspace"]["available"] is False
    assert "r1" in body["views"]["jspace"]["reason"]
    assert body["trainer"]["active"] == "r1"


# ------------------------------------------------------------------ contract
def test_the_new_routes_are_documented():
    contract = CONTRACT.read_text(encoding="utf-8")
    missing = [
        path
        for path in (
            "/api/internals/jspace/capture",
            "/api/internals/jspace/jobs",
            "/api/internals/jspace/jobs/{job_id}",
            "/api/internals/jspace/jobs/{job_id}/events",
        )
        if path not in contract
    ]
    assert not missing, f"routes missing from CONTRACT.md: {missing}"
