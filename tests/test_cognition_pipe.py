"""Tests for the cognition pipe: task classification, budgets, plan honesty,
the chat turn end, the router trace and the J-space capture entry point."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bubba.budgets import (
    BUDGET_TOKENS,
    COMPLETION_RESERVE_TOKENS,
    MAX_CONTEXT_TOKENS,
)
from bubba.cognition.cognitive_router import CognitiveRouter, classify_task
from bubba.cognition.runtime import CognitionRuntime
from bubba.tokenizer import (
    CHAT_STOP_STRINGS,
    CHAT_TEMPLATE_JINJA,
    TURN_END_TOKEN,
    ChatTemplateError,
    build_chat_text,
    chat_stop_strings,
)
from bubba.util import read_jsonl, set_token_counter, token_estimate


@pytest.mark.parametrize(
    "query,expected",
    [
        ("read the whole document and summarise it", "long_context"),
        ("calculate the derivative of x squared", "math"),
        ("why does this python function raise a traceback", "coding"),
        ("give me a roadmap with milestones", "planning"),
        ("compare both of these records", "multi_hop"),
        ("find the source records for this claim", "research"),
        ("review and assess the export", "analysis"),
        ("prove that the loop terminates", "reasoning"),
        ("hello there", "chat"),
    ],
)
def test_classify_task_rule_table(query: str, expected: str) -> None:
    assert classify_task(query) == expected


def test_classify_task_rejects_an_empty_query() -> None:
    with pytest.raises(ValueError):
        classify_task("   ")


def test_router_classifies_when_the_caller_omits_the_task() -> None:
    decision = CognitiveRouter().route("find the source records for this claim")
    assert "task=research" in decision.reason
    assert decision.budget == "standard"
    assert decision.flags.use_memory is True


def test_deep_budget_leaves_room_for_the_answer() -> None:
    assert BUDGET_TOKENS["deep"] == MAX_CONTEXT_TOKENS - COMPLETION_RESERVE_TOKENS
    assert BUDGET_TOKENS["deep"] < MAX_CONTEXT_TOKENS
    for tokens in BUDGET_TOKENS.values():
        assert tokens <= MAX_CONTEXT_TOKENS - COMPLETION_RESERVE_TOKENS


def test_token_estimate_uses_the_installed_counter() -> None:
    set_token_counter(None)
    try:
        assert token_estimate("abcdefgh") == 2
        set_token_counter(lambda text: len(text.split()))
        assert token_estimate("one two three") == 3
    finally:
        set_token_counter(None)
    with pytest.raises(TypeError):
        set_token_counter(7)  # type: ignore[arg-type]


def test_plan_is_not_applied_until_a_target_takes_it() -> None:
    # N-AI-02: routing chooses a plan; only `apply_to` makes it applied.
    router = CognitiveRouter()
    plain = router.route("hello")
    assert plain.applied is False
    assert plain.advisory_fields == ()
    assert "apply_to" in plain.advisory_reason

    graph = router.route(
        "deep review",
        prompt_tokens=262144,
        task="analysis",
        deep_reason="the user asked for the whole document",
        has_moe=True,
    )
    assert graph.plan["moe"] is True
    assert graph.applied is False
    assert "moe" in graph.advisory_reason
    assert graph.to_dict()["applied"] is False
    assert graph.to_dict()["advisory_reason"] == graph.advisory_reason


def test_chat_stop_strings_end_the_assistant_turn() -> None:
    assert TURN_END_TOKEN == "<eos>"
    stops = chat_stop_strings()
    assert stops == list(CHAT_STOP_STRINGS)
    assert "<eos>" in stops
    assert "<user>" in stops
    text = build_chat_text([{"role": "user", "content": "hi"}])
    assert text.endswith("<assistant>")


def test_unknown_role_is_rejected_and_the_template_marks_it() -> None:
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "wizard", "content": "x"},
    ]
    with pytest.raises(ChatTemplateError):
        build_chat_text(messages)

    jinja2 = pytest.importorskip("jinja2")
    rendered = jinja2.Template(CHAT_TEMPLATE_JINJA).render(
        messages=messages, add_generation_prompt=False
    )
    assert "<unk-role:wizard>" in rendered


def test_router_trace_is_persisted(tmp_path: Path) -> None:
    path = tmp_path / "router" / "decisions.jsonl"
    router = CognitiveRouter(trace_path=path)
    router.route("hello")
    router.route("find the source records")
    lines = read_jsonl(path)
    assert len(lines) == 2
    assert lines[0]["budget"] == "cheap"
    assert lines[1]["budget"] == "standard"
    assert "applied" in lines[0]


def test_capture_jspace_without_a_model_returns_none() -> None:
    assert CognitionRuntime().capture_jspace("hello") is None


def test_capture_jspace_writes_a_report(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from bubba.config import ModelConfig
    from bubba.modeling import BubbaForCausalLM
    from bubba.modeling.architecture import ArchitectureSpec

    tiny = ModelConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=512,
        max_position_embeddings=256,
    )
    torch.manual_seed(0)
    spec = ArchitectureSpec(
        name="jspace-pipe", version="test", modules=(), policy={}, parameter_budget={}
    )
    model = BubbaForCausalLM(tiny, architecture=spec, with_sidecars=False)
    model.eval()

    runtime = CognitionRuntime(model=model, jspace_report_dir=tmp_path)
    summary = runtime.capture_jspace(
        "hello", input_ids=torch.tensor([[1, 2, 3, 4]]), positions=[-1]
    )
    assert summary is not None
    assert summary["layers"]
    path = Path(summary["path"])
    assert path.exists()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["input_sha256"] == summary["input_sha256"]
    assert payload["prompt_sha256"] == summary["prompt_sha256"]
    assert "states" not in payload

    result = runtime.run("hello", input_ids=torch.tensor([[1, 2, 3]]), jspace=True)
    assert result["decision"]["flags"]["use_jspace"] is True
    assert result["workspace"].values("jspace_handles")
