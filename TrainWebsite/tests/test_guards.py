"""TW-15: the app's guards and process managers have tests.

``TestClient`` is used without its context manager, so the app lifespan (which
touches the real runs/ and data/ folders) does not run here.
"""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

TRAINWEBSITE = Path(__file__).resolve().parent.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import jobs  # noqa: E402
from app.main import app  # noqa: E402

client = TestClient(app)
HEADER = {"X-TrainWebsite": "1"}


def test_mutation_without_the_ui_header_is_refused():
    assert client.post("/api/doctor").status_code == 403
    assert client.delete("/api/datasets/ds-1").status_code == 403
    assert client.post("/api/datasets/download-all", json={"mode": "slice"}).status_code == 403


def test_cross_origin_mutation_is_refused():
    response = client.post(
        "/api/doctor",
        headers={**HEADER, "Origin": "https://attacker.example"},
    )
    assert response.status_code == 403


def test_run_id_traversal_is_refused():
    response = client.get("/api/runs/..%2F..%2Fetc")
    assert response.status_code in {400, 404}


def test_export_path_traversal_is_refused():
    response = client.get("/api/exports/run-1/..%2F..%2F..%2Fwindows%2Fwin.ini")
    assert response.status_code == 404


def test_dataset_delete_is_refused_while_a_run_holds_it(monkeypatch):
    monkeypatch.setattr(jobs.trainer, "dataset_in_use", lambda dataset_id: "run-1")
    response = client.delete("/api/datasets/ds-1", headers=HEADER)
    assert response.status_code == 409
    assert "run-1" in response.json()["detail"]


def test_dataset_delete_is_allowed_when_no_run_holds_it(monkeypatch):
    monkeypatch.setattr(jobs.trainer, "dataset_in_use", lambda dataset_id: None)
    monkeypatch.setattr("app.datasets.delete", lambda dataset_id: None)
    response = client.delete("/api/datasets/ds-1", headers=HEADER)
    assert response.status_code == 200


def test_unknown_model_is_404():
    response = client.post(
        "/api/runs",
        headers=HEADER,
        json={"model": "no-such-model", "dataset_id": "ds-1"},
    )
    assert response.status_code == 404


def test_unknown_run_is_404():
    assert client.get("/api/runs/20260101-000000-ffff").status_code == 404
