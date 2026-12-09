"""Phase-4 fixes for the training console (TW-12..TW-38, T-10, T-11, T-26).

Every test uses ``tmp_path``. Nothing here opens ``store/`` or the real
``runs/``, ``data/`` or ``exports/`` folders.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TRAINWEBSITE = Path(__file__).resolve().parent.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import config, datasets, metrics  # noqa: E402
from app.main import app  # noqa: E402
from app.schemas import DatasetDownload, RunConfig  # noqa: E402
from common.splits import eval_rows_for, split_bounds  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

WEB = TRAINWEBSITE / "web"


# --------------------------------------------------------------- error envelope
def test_error_envelope_matches_the_serving_shape():
    client = TestClient(app)
    response = client.get("/api/runs/does-not-exist")
    assert response.status_code == 404
    body = response.json()
    assert body["error"]["message"]
    assert body["error"]["type"] == "invalid_request_error"
    assert body["error"]["code"] == "http_404"
    # The dashboard still reads ``detail``.
    assert body["detail"] == body["error"]["message"]


def test_validation_error_uses_the_same_envelope():
    client = TestClient(app)
    response = client.post("/api/runs", json={"model": ""})
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "validation_error"
    assert body["detail"] == "request body is invalid"


# ------------------------------------------------------------- serve command
def test_serve_command_route(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(config, "OUT_EXPORTS", tmp_path / "exports")
    run = tmp_path / "runs" / "r1"
    run.mkdir(parents=True)
    (run / "config.json").write_text("{}", encoding="utf-8")
    merged = tmp_path / "exports" / "r1" / "merged"
    merged.mkdir(parents=True)
    (merged / "config.json").write_text("{}", encoding="utf-8")
    (merged / "manifest.json").write_text("{}", encoding="utf-8")

    client = TestClient(app)
    response = client.get("/api/exports/r1/serve-command")
    assert response.status_code == 200, response.text
    body = response.json()
    assert "bubba.serving" in body["command"]
    assert "--model" in body["command"]
    assert body["verified"] is True
    assert client.get("/api/exports/missing/serve-command").status_code == 404


def test_serve_command_helper_quotes_the_path(tmp_path):
    command = config.serve_command(tmp_path / "a b" / "merged", port=8123)
    assert "--port 8123" in command
    assert '"' in command


# ------------------------------------------------------------------ stale jobs
def test_stale_job_records_are_hidden_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_JOBS", tmp_path)
    old = {
        "id": "dl-old",
        "state": "failed",
        "created_at": "2020-01-01T00:00:00+00:00",
        "message": "boom",
    }
    fresh = {
        "id": "dl-new",
        "state": "completed",
        "created_at": config.now_iso(),
        "message": "ok",
    }
    (tmp_path / "dl-old.json").write_text(json.dumps(old), encoding="utf-8")
    (tmp_path / "dl-new.json").write_text(json.dumps(fresh), encoding="utf-8")

    visible = datasets.list_jobs()
    assert [item["id"] for item in visible] == ["dl-new"]
    everything = datasets.list_jobs(include_stale=True)
    assert {item["id"] for item in everything} == {"dl-old", "dl-new"}
    assert next(i for i in everything if i["id"] == "dl-old")["stale"] is True


# ------------------------------------------------------------------ info cache
def test_dataset_info_is_cached(monkeypatch):
    calls = {"n": 0}

    def fake(repo: str) -> dict:
        calls["n"] += 1
        return {"id": repo, "configs": []}

    monkeypatch.setattr(datasets, "_info_uncached", fake)
    datasets._INFO_CACHE.clear()
    assert datasets.info("a/b")["id"] == "a/b"
    assert datasets.info("a/b")["id"] == "a/b"
    assert calls["n"] == 1
    datasets._INFO_CACHE.clear()


# --------------------------------------------------------------- queue bound
def test_download_queue_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_JOBS", tmp_path)
    monkeypatch.setattr(datasets, "ensure_worker", lambda: None)
    while not datasets._QUEUE.full():
        datasets._QUEUE.put_nowait("filler")
    try:
        with pytest.raises(Exception) as caught:
            datasets.start_download(DatasetDownload(repo="a/b", split="train"))
        assert getattr(caught.value, "status_code", None) == 429
    finally:
        while not datasets._QUEUE.empty():
            datasets._QUEUE.get_nowait()
            datasets._QUEUE.task_done()


# ------------------------------------------------------------------ eval split
def test_eval_split_is_one_rule():
    assert split_bounds(1000) == (20, 980)
    assert split_bounds(100) == (20, 80)
    assert split_bounds(0) == (0, 0)
    # A recorded validation split wins.
    assert split_bounds(1000, 100) == (100, 900)
    assert eval_rows_for(1000, 5000) == 999


def test_trainer_and_dashboard_share_the_split_rule():
    pytest.importorskip("torch")
    from trainer import data as trainer_data

    assert trainer_data.split_bounds is split_bounds


# --------------------------------------------------------------------- metrics
def _make_run(tmp_path, monkeypatch, lines: list[str]) -> Path:
    monkeypatch.setattr(config, "RUNS", tmp_path / "runs")
    run = tmp_path / "runs" / "r1"
    run.mkdir(parents=True)
    (run / "config.json").write_text("{}", encoding="utf-8")
    (run / "metrics.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return run


def test_metrics_offset_pages_from_the_start(tmp_path, monkeypatch):
    lines = [json.dumps({"type": "step", "step": i, "loss": 1.0}) for i in range(1, 6)]
    _make_run(tmp_path, monkeypatch, lines)
    head = metrics.read_metrics("r1", tail=False, limit=2)
    assert [item["step"] for item in head] == [1, 2]
    tail = metrics.read_metrics("r1", tail=True, limit=2)
    assert [item["step"] for item in tail] == [4, 5]


def test_metrics_reader_skips_malformed_records(tmp_path, monkeypatch):
    lines = [
        json.dumps({"type": "step", "step": 1}),
        json.dumps({"type": "mystery", "step": 2}),
        json.dumps({"type": "step", "step": "two"}),
        "not json at all",
        json.dumps({"type": "eval", "step": 3, "eval_loss": 2.0}),
    ]
    _make_run(tmp_path, monkeypatch, lines)
    items = metrics.read_metrics("r1", tail=False)
    assert [item["type"] for item in items] == ["step", "eval"]


def test_metric_writer_rejects_a_bad_record(tmp_path):
    pytest.importorskip("torch")
    from trainer.train import append_metric

    with pytest.raises(ValueError):
        append_metric(tmp_path, {"type": "mystery", "step": 1})
    with pytest.raises(ValueError):
        append_metric(tmp_path, {"type": "step"})
    append_metric(tmp_path, {"type": "step", "step": 1, "loss": 1.0})
    assert (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").strip()


# ------------------------------------------------------------------ disk guard
def test_check_free_space_refuses_a_full_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "free_bytes", lambda _path: 1024)
    with pytest.raises(RuntimeError):
        config.check_free_space(tmp_path, 10 * 1024**3, what="a test write")
    config.check_free_space(tmp_path, 0)


# ------------------------------------------------------------------ defaults
def test_seq_len_default_is_one_constant():
    assert RunConfig(model="m", dataset_id="d").seq_len == config.DEFAULT_SEQ_LEN
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert '<option value="4096" selected>' in html
    assert "data-warning=" in html


def test_resume_from_round_trips():
    body = RunConfig(model="m", dataset_id="d", resume_from="step_0000025")
    assert body.model_dump()["resume_from"] == "step_0000025"
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert 'id="resume_from"' in html


def test_ui_shows_the_effective_quant(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUT_EXPORTS", tmp_path / "exports")
    monkeypatch.setattr(config, "RUNS", tmp_path / "runs")
    run = tmp_path / "runs" / "r1"
    run.mkdir(parents=True)
    (run / "config.json").write_text("{}", encoding="utf-8")
    gguf = tmp_path / "exports" / "r1" / "gguf"
    gguf.mkdir(parents=True)
    (gguf / "manifest.json").write_text(
        json.dumps({"quant": "BF16", "requested_quant": "Q4_K_M"}), encoding="utf-8"
    )
    state = metrics.export_state("r1")
    assert state["effective_quant"] == "BF16"
    assert state["requested_quant"] == "Q4_K_M"
    assert state["quant_fallback"] is True


def test_export_geometry_comes_from_bubba_config():
    pytest.importorskip("torch")
    from trainer.export import _core_geometry

    from bubba.config import CORE_1_785B, CORE_154M

    assert _core_geometry({"num_hidden_layers": 36}) is CORE_1_785B
    assert _core_geometry({"num_hidden_layers": 12}) is CORE_154M


# ------------------------------------------------------------------ logging
def test_trainer_log_line_has_level_and_run_id(tmp_path):
    pytest.importorskip("torch")
    import logging

    from trainer.train import setup_logging

    run_dir = tmp_path / "20261209-000000-abcd"
    run_dir.mkdir()
    setup_logging(run_dir)
    logging.getLogger("trainer").info("hello")
    text = (run_dir / "train.log").read_text(encoding="utf-8")
    assert "INFO" in text
    assert run_dir.name in text


# ------------------------------------------------------------------- contract
def _normalise(path: str) -> str:
    out: list[str] = []
    depth = 0
    for char in path:
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        elif depth == 0:
            out.append(char)
    return "".join(out)


def test_every_api_route_is_documented():
    contract = _normalise((TRAINWEBSITE / "CONTRACT.md").read_text(encoding="utf-8"))
    missing = [
        route.path
        for route in app.routes
        if getattr(route, "path", "").startswith("/api") and _normalise(route.path) not in contract
    ]
    assert not missing, f"routes missing from CONTRACT.md: {missing}"


def test_css_keeps_the_1280_by_800_contract():
    css = (WEB / "styles.css").read_text(encoding="utf-8")
    assert "@media (max-width: 1280px)" in css
    assert "@media (max-width: 900px)" in css
    assert ".app { grid-template-columns: minmax(0, 1fr); }" in css
    assert "prefers-reduced-motion" in css
