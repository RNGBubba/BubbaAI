"""Fixes made from the closing re-audit (XL-05, N-AI-03, N-T-01)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from bubba.cognition.runtime import CognitionRuntime

ROOT = Path(__file__).resolve().parents[1]


def test_xl05_evidence_pack_keeps_the_workspace() -> None:
    """XL-05: the workspace reaches the prompt, so the pack must keep it."""

    runtime = CognitionRuntime(fabric=None)
    assert runtime.last_workspace is None

    pack = runtime.evidence_pack("explain the retrieval budget", force=True)

    assert pack is None  # no fabric, so no pack; the workspace still exists
    workspace = runtime.last_workspace
    assert workspace is not None
    rendered = workspace.render()
    assert rendered.startswith("task: ")
    assert "budget: " in rendered


def test_n_ai03_jspace_without_a_store_is_refused() -> None:
    """N-AI-03: --jspace captured nothing without a store; now it is an error."""

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "bubba.serving",
            "--model",
            "no-such-export",
            "--jspace",
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=120,
    )

    assert result.returncode == 2, result.stdout + result.stderr
    assert "--jspace needs --memory-store" in (result.stdout + result.stderr)


def test_n_ai02_applied_means_the_plan_reached_a_model() -> None:
    """N-AI-02: `applied` must be True only after a plan is handed to a target."""

    from bubba.cognition.cognitive_router import CognitiveRouter

    router = CognitiveRouter()
    decision = router.route("hello")

    assert decision.applied is False
    assert "apply" in decision.advisory_reason.lower()

    class Model:
        def __init__(self) -> None:
            self.plan: dict | None = None

        def apply_plan(self, plan: dict) -> None:
            self.plan = dict(plan)

    model = Model()
    applied = decision.apply_to(model)

    assert applied.applied is True
    assert "Model" in applied.advisory_reason
    assert model.plan == decision.plan
    assert decision.applied is False, "apply_to must not mutate the routed decision"

    class NoHook:
        pass

    with pytest.raises(TypeError):
        decision.apply_to(NoHook())


@pytest.mark.parametrize(
    "module", ["tests/test_config_single_source.py", "tests/test_entry_points.py"]
)
def test_n_t01_tomllib_import_is_guarded(module: str) -> None:
    """N-T-01: `tomllib` is 3.11+, so the import must have a 3.10 fallback."""

    text = (ROOT / module).read_text(encoding="utf-8")

    assert "import tomllib" in text
    assert "ModuleNotFoundError" in text, f"{module} imports tomllib without a 3.10 guard"
