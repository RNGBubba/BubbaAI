"""J-space evidence tests: bounded lens, averaged Jacobian row, one resolver.

These cover the audit findings JS-02, JS-03, JS-06, JS-13, JS-15 and JS-19.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from bubba.cognition.jspace.hooks import (
    ActivationMonitor,
    decoder_layers,
    final_norm,
    layer_prefix,
    output_head,
)
from bubba.cognition.jspace.jacobian import JacobianMatrix, jacobian_average, jacobian_row
from bubba.cognition.jspace.lens import (
    LensCapacityError,
    aggregate_stability,
    logit_lens,
)
from bubba.config import ModelConfig
from bubba.modeling import BubbaForCausalLM
from bubba.modeling.architecture import ArchitectureSpec, ModuleSpec

ROOT = Path(__file__).resolve().parents[1]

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


@pytest.fixture(scope="module")
def bus_model():
    """A tiny model with one sidecar gate open, so the bus is in the path."""

    torch.manual_seed(0)
    spec = ArchitectureSpec(
        name="jspace-bus-test",
        version="test",
        modules=(
            ModuleSpec(
                name="moe",
                kind="moe",
                attach_layers={"4": (1,)},
                gate="open",
                config={"experts": 2, "top_k": 1, "shared": True, "intermediate": 128},
            ),
        ),
        policy={},
        parameter_budget={},
    )
    model = BubbaForCausalLM(TINY, architecture=spec)
    model.eval()
    return model


def _ids(*tokens: int) -> torch.Tensor:
    return torch.tensor([list(tokens)])


# --- JS-03: the lens is bounded and chunked ---------------------------------


def test_js03_capacity_guard_refuses_an_oversized_readout(tiny_model) -> None:
    monitor = ActivationMonitor(tiny_model, max_layers=2)
    capture = monitor.capture(_ids(1, 2, 3, 4), layers=[0, 3], positions=[0, -1])
    with pytest.raises(LensCapacityError) as error:
        logit_lens(tiny_model, capture, max_logits_bytes=64)
    message = str(error.value)
    assert "MiB" in message
    assert "max_logits_bytes" in message


def test_js03_chunked_projection_equals_a_single_run(tiny_model) -> None:
    monitor = ActivationMonitor(tiny_model, max_layers=4)
    capture = monitor.capture(_ids(1, 2, 3, 4, 5), layers=[0, 1, 2, 3], positions=[0, 2, -1])
    single = logit_lens(tiny_model, capture, top_k=3, chunk_positions=1024)
    chunked = logit_lens(tiny_model, capture, top_k=3, chunk_positions=1)
    assert single.final_top1 == chunked.final_top1
    for layer, value in single.layers.items():
        assert value.top1 == chunked.layers[layer].top1
        assert value.kl_to_final == pytest.approx(chunked.layers[layer].kl_to_final, abs=1e-6)


# --- JS-02: the averaged, saved Jacobian row --------------------------------


def test_js02_average_of_identical_rows_is_the_row(tiny_model) -> None:
    ids = _ids(1, 2, 3, 4)
    row = jacobian_row(tiny_model, ids, layer=0, target_token=7, position=-1)
    matrix = jacobian_average(
        tiny_model,
        [ids, ids.clone()],
        layer=0,
        target_token=7,
        position=-1,
        seeds=(0, 1),
    )
    assert matrix.rows == 4
    assert torch.allclose(matrix.matrix, row.gradient.float(), atol=1e-6)
    assert matrix.method == "autograd-exact-row-averaged"
    assert "not a full Jacobian" in matrix.approximation


def test_js02_matrix_saves_and_loads(tmp_path) -> None:
    ids = _ids(1, 2, 3, 4)
    matrix = jacobian_average(tiny_model_for_save(), [ids], layer=0, target_token=7)
    path = matrix.save(tmp_path / "jacobian.npz")
    assert path.exists()
    restored = JacobianMatrix.load(path)
    assert restored.layer == matrix.layer
    assert restored.target_token == matrix.target_token
    assert restored.rows == matrix.rows
    assert restored.prompt_sha256s == matrix.prompt_sha256s
    assert torch.allclose(restored.matrix, matrix.matrix)


def tiny_model_for_save() -> BubbaForCausalLM:
    torch.manual_seed(0)
    spec = ArchitectureSpec(
        name="jspace-save-test",
        version="test",
        modules=(),
        policy={},
        parameter_budget={},
    )
    model = BubbaForCausalLM(TINY, architecture=spec, with_sidecars=False)
    model.eval()
    return model


# --- JS-06: one path resolver, PEFT nesting included ------------------------


class _Block(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.norm(hidden_states)


class _Inner(nn.Module):
    def __init__(self, hidden: int, layers: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(64, hidden)
        self.layers = nn.ModuleList([_Block(hidden) for _ in range(layers)])
        self.norm = nn.LayerNorm(hidden)
        self.lm_head = nn.Linear(hidden, 32, bias=False)

    def forward(self, input_ids=None, attention_mask=None):
        hidden_states = self.embed(input_ids)
        for block in self.layers:
            hidden_states = block(hidden_states)
        return self.lm_head(self.norm(hidden_states))


class _Wrapper(nn.Module):
    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.model = inner


class _Base(nn.Module):
    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.model = _Wrapper(inner)


class _Peft(nn.Module):
    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.base_model = _Base(inner)

    def forward(self, input_ids=None, attention_mask=None):
        return self.base_model.model.model(input_ids=input_ids, attention_mask=attention_mask)


def test_js06_one_resolver_handles_peft_nesting() -> None:
    inner = _Inner(hidden=16, layers=3)
    peft = _Peft(inner)
    assert layer_prefix(peft) == "base_model.model.model"
    assert len(decoder_layers(peft)) == 3
    assert final_norm(peft) is inner.norm
    assert output_head(peft) is inner.lm_head.weight


def test_js06_the_lens_uses_the_same_resolver() -> None:
    """A capture on the PEFT tree must not fail in the lens."""

    inner = _Inner(hidden=16, layers=3)
    peft = _Peft(inner)
    peft.eval()
    monitor = ActivationMonitor(peft, max_layers=3)
    capture = monitor.capture(_ids(1, 2, 3), layers=[0, 1, 2], positions=[-1])
    report = logit_lens(peft, capture, top_k=2)
    assert set(report.layers) == {0, 1, 2}
    assert len(report.final_top1) == 1


# --- JS-15: stability is aggregated, not just computed ----------------------


def test_js15_aggregate_stability_reports_mean_min_max() -> None:
    monitor = ActivationMonitor(tiny_model_for_save(), max_layers=2)
    reports = []
    for tokens in ((1, 2, 3), (4, 5, 6, 7)):
        capture = monitor.capture(_ids(*tokens), layers=[0, 3], positions=[-1])
        reports.append(logit_lens(tiny_model_for_save(), capture, top_k=2))
    summary = aggregate_stability(reports)
    assert summary["runs"] == 2
    assert summary["min"] <= summary["mean"] <= summary["max"]
    assert 0.0 <= summary["min"] and summary["max"] <= 1.0
    assert aggregate_stability([]) == {"runs": 0, "mean": 0.0, "min": 0.0, "max": 0.0}


# --- JS-19: the lens agrees with the model's own head -----------------------


def test_js19_lens_matches_the_model_head(tiny_model) -> None:
    ids = _ids(1, 2, 3, 4, 5)
    monitor = ActivationMonitor(tiny_model, max_layers=4)
    capture = monitor.capture(ids, layers=[0, 1, 2, 3], positions=[-1])
    report = logit_lens(tiny_model, capture, top_k=3)
    with torch.no_grad():
        out = tiny_model(input_ids=ids)
        logits = getattr(out, "logits", out)
        own = int(logits[0, -1].argmax())
    assert report.final_top1[-1] == own


def test_js19_lens_matches_the_model_head_with_the_bus_attached(bus_model) -> None:
    ids = _ids(1, 2, 3, 4, 5)
    monitor = ActivationMonitor(bus_model, max_layers=3)
    capture = monitor.capture(ids, layers=[0, 1, 2], positions=[-1])
    report = logit_lens(bus_model, capture, top_k=3)
    with torch.no_grad():
        out = bus_model(input_ids=ids)
        logits = getattr(out, "logits", out)
        own = int(logits[0, -1].argmax())
    assert report.final_top1[-1] == own
    assert set(report.layers) == {0, 1, 2}


# --- JS-13: the eval script writes a real artifact --------------------------


def test_js13_eval_script_writes_the_report(tmp_path) -> None:
    spec = importlib.util.spec_from_file_location(
        "jspace_eval", ROOT / "scripts" / "jspace_eval.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    payload = module.run(tmp_path)
    report = tmp_path / "eval.json"
    assert report.exists()
    written = json.loads(report.read_text(encoding="utf-8"))
    assert written["gate7"]["pass"] is True
    assert all(written["gate7"]["checks"].values())
    assert written["lens"]["stability"]["runs"] == 3
    assert written["jacobian"]["rows"] == 6
    assert (tmp_path / Path(written["jacobian"]["file"]).name).exists()
    assert payload["gate7"]["pass"] is True
