"""Shared pytest setup.

Two jobs:

1. Put the repository root and ``TrainWebsite/`` on ``sys.path`` so the app
   tests can ``import app.jobs`` without a package install.
2. Provide the tiny model fixture that several test modules used to copy.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TRAINWEBSITE = ROOT / "TrainWebsite"

# The repository root keeps priority; TrainWebsite/ is appended so a future
# top-level module inside it cannot shadow a real package of the project.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TRAINWEBSITE) not in sys.path:
    sys.path.append(str(TRAINWEBSITE))


@pytest.fixture(autouse=True, scope="session")
def _live_store_guard():
    """Fail loudly if any test opens the owner's live memory store read-write."""

    from bubba.cognition.memory import guard

    previous = os.environ.get(guard.GUARD_ENV)
    os.environ[guard.GUARD_ENV] = "1"
    guard.install()
    try:
        yield
    finally:
        guard.uninstall()
        if previous is None:
            os.environ.pop(guard.GUARD_ENV, None)
        else:
            os.environ[guard.GUARD_ENV] = previous


@pytest.fixture()
def repo_root() -> Path:
    return ROOT


@pytest.fixture()
def tiny_config():
    """A 4-layer, 64-wide model config: fast enough for CPU tests."""

    from bubba.config import ModelConfig

    return ModelConfig(
        name="tiny",
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=256,
        max_position_embeddings=512,
    )
