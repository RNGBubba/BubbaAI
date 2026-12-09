from __future__ import annotations

import json

import pytest
import torch

from bubba.cognition.cognitive_router import CognitiveRouter
from bubba.cognition.workspace import Workspace
from bubba.config import ModelConfig
from bubba.modeling import BubbaForCausalLM
from bubba.modeling.architecture import ArchitectureSpec

TINY = ModelConfig(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    vocab_size=512,
    max_position_embeddings=256,
)


@pytest.fixture(scope="module")
def tiny_model():
    torch.manual_seed(0)
    spec = ArchitectureSpec(
        name="jspace-test",
        version="test",
        modules=(),
        policy={},
        parameter_budget={},
    )
    model = BubbaForCausalLM(TINY, architecture=spec, with_sidecars=False)
    model.eval()
    return model


def test_workspace_requires_sources_and_round_trips() -> None:
    # The plan and budget go to the constructor; set_plan was dead (XL-13).
    workspace = Workspace(
        task="answer a cited question",
        session_id="ses_test",
        plan={"budget": "standard"},
        budget=8192,
    )
    workspace.add("evidence", {"record": "rec_1"}, source="memory", confidence=0.8)
    workspace.add("open_questions", "Which source is newest?", source="router")
    workspace.add_trace("retrieve", source="memory", items=1)
    payload = workspace.to_dict()
    assert json.loads(json.dumps(payload))["task"] == "answer a cited question"
    assert workspace.summary()["slot_counts"]["evidence"] == 1
    restored = Workspace.from_json(workspace.to_json())
    assert restored.to_dict() == payload
    with pytest.raises(ValueError):
        workspace.add("not_a_slot", 1, source="test")
    with pytest.raises(ValueError):
        workspace.add("evidence", 1, source="")
    with pytest.raises(ValueError):
        workspace.add("evidence", 1, source="test", confidence=2.0)


def test_cognitive_router_budgets_and_flags() -> None:
    router = CognitiveRouter()
    cheap = router.route("hello")
    assert cheap.budget == "cheap"
    assert cheap.budget_tokens == 2048
    assert cheap.flags.use_memory is False
    assert cheap.plan["loop_depth"] == 1

    standard = router.route("find the relevant records", prompt_tokens=4096, task="research")
    assert standard.budget == "standard"
    assert standard.budget_tokens == 8192
    assert standard.flags.use_memory is True
    assert standard.flags.use_graph is True
    assert standard.plan["attention_mode"] == "causal"

    deep = router.route(
        "read the entire dossier",
        prompt_tokens=262144,
        task="long_context",
        deep_reason="the user asked for the whole document",
        jspace=True,
        cross_session=True,
    )
    assert deep.budget == "deep"
    assert deep.budget_tokens == 262144 - 8192
    assert deep.budget_tokens < 262144
    assert deep.flags.use_jspace is True
    assert deep.plan["budget"] == "deep"
    with pytest.raises(ValueError):
        router.route("too long", prompt_tokens=40000)
    with pytest.raises(ValueError):
        router.route("blank reason", deep_reason="  ")

    workspace = router.workspace("the whole document", deep)
    assert workspace.budget == deep.budget_tokens
    assert workspace.trace[0]["event"] == "route"
    assert router.trace[-1]["budget"] == "deep"

    limited = CognitiveRouter(capabilities=("memory",)).route(
        "research without graph",
        prompt_tokens=4096,
        task="research",
        sparse=True,
        supports_sparse=False,
    )
    assert limited.flags.use_memory is True
    assert limited.flags.use_graph is False
    assert limited.plan["attention_mode"] == "causal"

    capable = CognitiveRouter(capabilities=("memory", "graph", "jspace")).route(
        "deep review",
        prompt_tokens=262144,
        task="analysis",
        deep_reason="full document",
        jspace=True,
    )
    assert capable.flags.use_graph is True
    assert capable.flags.use_jspace is True


def test_runtime_connects_memory_to_a_prompt_and_writes_back(tmp_path) -> None:
    """The product pipe: memory -> router -> evidence pack -> prompt, and back."""

    from bubba.cognition.memory import open_memory
    from bubba.cognition.runtime import CognitionRuntime

    fabric = open_memory(tmp_path)
    try:
        fabric.observe(
            "Bubba-Core-1.785B has 1,785,312,768 parameters.",
            kind="semantic",
            tags=["test"],
            confidence=0.9,
        )
        runtime = CognitionRuntime(fabric=fabric)
        pack = runtime.evidence_pack("how many parameters does the core have")
        assert pack is not None
        text = pack.prompt_block()
        assert "<evidence" in text
        assert "1,785,312,768" in text

        outcome = runtime.remember_turn("User: hi\nAssistant: hello")
        assert outcome is not None
        assert outcome["created"] is True
        record = fabric.records.get(outcome["record_id"])
        assert record is not None
        assert "Assistant: hello" in record["content"]
    finally:
        fabric.close()


def test_runtime_without_a_fabric_is_still_usable() -> None:
    from bubba.cognition.runtime import CognitionRuntime

    runtime = CognitionRuntime()
    assert runtime.evidence_pack("anything") is None
    assert runtime.remember_turn("User: hi") is None


def test_jspace_capture_lens_jacobian_and_restore(tiny_model) -> None:
    from bubba.cognition.jspace.hooks import ActivationMonitor
    from bubba.cognition.jspace.interventions import (
        intervene,
        random_direction_control,
    )
    from bubba.cognition.jspace.jacobian import jacobian_row
    from bubba.cognition.jspace.lens import logit_lens

    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    monitor = ActivationMonitor(tiny_model, max_layers=2)
    capture = monitor.capture(ids, layers=[0, 1], positions=[0, -1])
    assert set(capture.states) == {0, 1}
    assert capture.states[0].shape == (1, 2, TINY.hidden_size)
    assert len(capture.input_sha256) == 64

    report = logit_lens(tiny_model, capture, top_k=3)
    assert set(report.layers) == {0, 1}
    assert len(report.final_top1) == 2
    assert all(len(layer.top1) == 2 for layer in report.layers.values())
    assert all(all(value >= 0 for value in layer.kl_to_final) for layer in report.layers.values())
    assert 0.0 <= report.stability() <= 1.0

    row = jacobian_row(tiny_model, ids, layer=0, target_token=7, position=-1)
    assert row.gradient.shape == (TINY.hidden_size,)
    assert float(row.gradient.norm()) > 0
    assert row.to_dict()["method"] == "autograd-exact-row"

    before = {name: value.detach().clone() for name, value in tiny_model.state_dict().items()}
    direction = torch.randn(TINY.hidden_size)
    result = intervene(
        tiny_model,
        ids,
        layer=0,
        direction=direction,
        scale=0.5,
        positions=-1,
        target_token=7,
    )
    assert result.restored is True
    # The result keeps a logit summary, not three full tensors (JS-04).
    assert result.summary["baseline_top1"] == result.summary["restored_top1"]
    assert result.summary["positions"] == [ids.shape[1] - 1]
    per_position = torch.randn(1, ids.shape[1], TINY.hidden_size)
    shaped = intervene(
        tiny_model,
        ids,
        layer=0,
        direction=per_position,
        positions=[1, 2],
        target_token=7,
    )
    assert shaped.restored is True
    control = random_direction_control(
        tiny_model,
        ids,
        layer=0,
        reference_direction=direction,
        positions=-1,
        target_token=7,
    )
    assert control.control is True
    assert control.restored is True
    after = tiny_model.state_dict()
    assert all(torch.equal(before[name], after[name]) for name in before)
