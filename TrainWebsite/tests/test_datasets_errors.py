"""T-12 and TW-17: retries, logged failures and no raw Hub text in the browser."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException

TRAINWEBSITE = Path(__file__).resolve().parent.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import datasets, metrics  # noqa: E402


def test_search_error_hides_the_hub_message(monkeypatch, caplog):
    class Boom:
        def list_datasets(self, **kwargs):
            raise RuntimeError("hf_secret_token_abc")

    monkeypatch.setattr(datasets, "_api", lambda: Boom())
    with caplog.at_level(logging.ERROR):
        with pytest.raises(HTTPException) as exc:
            datasets.search("c4")
    assert exc.value.status_code == 502
    assert "hf_secret_token_abc" not in str(exc.value.detail)
    assert "ref" in str(exc.value.detail)
    # The real message is in the log, not in the response.
    assert "hf_secret_token_abc" in caplog.text


def test_server_info_retries_once(monkeypatch):
    calls: list[str] = []

    def fake(url: str):
        calls.append(url)
        return None if len(calls) == 1 else {"dataset_info": {}}

    monkeypatch.setattr(datasets, "_fetch_server_info", fake)
    monkeypatch.setattr(datasets.time, "sleep", lambda seconds: None)
    assert datasets._server_info("org/name") == {"dataset_info": {}}
    assert len(calls) == 2


def test_server_info_gives_up_after_the_retry(monkeypatch, caplog):
    calls: list[str] = []

    def fake(url: str):
        calls.append(url)
        return None

    monkeypatch.setattr(datasets, "_fetch_server_info", fake)
    monkeypatch.setattr(datasets.time, "sleep", lambda seconds: None)
    with caplog.at_level(logging.WARNING):
        assert datasets._server_info("org/name") is None
    assert len(calls) == 2
    assert "org/name" in caplog.text


def test_gpu_failure_is_logged(monkeypatch, caplog):
    monkeypatch.setattr(metrics, "_GPU_CACHE", (0.0, None))

    def boom(*args, **kwargs):
        raise OSError("nvidia-smi missing")

    monkeypatch.setattr(metrics.subprocess, "run", boom)
    with caplog.at_level(logging.WARNING):
        assert metrics.gpu_stats() is None
    assert "nvidia-smi" in caplog.text
