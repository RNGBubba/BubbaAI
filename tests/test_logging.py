"""The shared logging setup: idempotent, rotating, and request-correlated."""

from __future__ import annotations

import logging
import logging.handlers

import pytest

from bubba.log import (
    BACKUP_COUNT,
    MAX_BYTES,
    configure,
    get_logger,
    handlers,
    set_request_id,
)


@pytest.fixture(autouse=True)
def _restore_handlers():
    logger = logging.getLogger("bubba")
    before = list(logger.handlers)
    yield
    for handler in list(logger.handlers):
        if handler not in before:
            logger.removeHandler(handler)
            handler.close()


def test_configure_is_idempotent(tmp_path):
    path = tmp_path / "bubba.log"
    configure("INFO", path)
    first = len(handlers())
    configure("INFO", path)
    assert len(handlers()) == first
    assert first == 2  # one stream handler, one file handler


def test_file_handler_rotates(tmp_path):
    configure("INFO", tmp_path / "bubba.log")
    file_handlers = [handler for handler in handlers() if isinstance(handler, logging.FileHandler)]
    assert len(file_handlers) == 1
    assert isinstance(file_handlers[0], logging.handlers.RotatingFileHandler)
    assert file_handlers[0].maxBytes == MAX_BYTES
    assert file_handlers[0].backupCount == BACKUP_COUNT


def test_request_id_appears_in_the_line(tmp_path):
    path = tmp_path / "bubba.log"
    configure("INFO", path)
    set_request_id("abc123")
    get_logger("test").info("hello")
    for handler in handlers():
        handler.flush()
    text = path.read_text(encoding="utf-8")
    assert "request_id=abc123" in text
    assert "msg=hello" in text
    assert "logger=bubba.test" in text


def test_get_logger_prefixes_once():
    assert get_logger("serving").name == "bubba.serving"
    assert get_logger("bubba.serving").name == "bubba.serving"


def test_set_request_id_generates_unique_ids():
    first = set_request_id()
    second = set_request_id()
    assert first != second
    assert len(first) == 16
    assert set_request_id("given-id") == "given-id"
