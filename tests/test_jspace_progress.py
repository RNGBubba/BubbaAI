"""The optional progress callbacks on the lens and the interventions.

Both callbacks are off by default. These tests prove that a caller that passes
one receives results as they are computed, and that a caller that does not gets
exactly the same values as before.
"""

from __future__ import annotations

import inspect

import pytest
import torch

from bubba.cognition.jspace.hooks import ActivationMonitor
from bubba.cognition.jspace.interventions import (
    intervene,
    random_direction_control,
)
from bubba.cognition.jspace.lens import LensCapacityError, logit_lens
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
def tiny_model() -> BubbaForCausalLM:
    torch.manual_seed(0)
    spec = ArchitectureSpec(
        name="jspace-progress-test",
        version="test",
        modules=(),
        policy={},
        parameter_budget={},
    )
    model = BubbaForCausalLM(TINY, architecture=spec, with_sidecars=False)
    model.eval()
    return model


@pytest.fixture(scope="module")
def capture(tiny_model):
    monitor = ActivationMonitor(tiny_model, max_layers=2)
    return monitor.capture(
        torch.tensor([[1, 2, 3, 4]]),
        layers=[0, 3],
        positions=[0, -1],
    )


# ----------------------------------------------------------------- the lens
def test_lens_reports_each_layer_in_order_and_identity(tiny_model, capture) -> None:
    seen: list[tuple[int, object]] = []
    report = logit_lens(
        tiny_model, capture, top_k=3, progress=lambda layer, data: seen.append((layer, data))
    )

    assert [layer for layer, _ in seen] == [0, 3]
    for layer, data in seen:
        # The very object the report keeps, so a viewer cannot drift from it.
        assert data is report.layers[layer]
        assert data.layer == layer
        assert len(data.top1) == len(capture.positions)


def test_lens_without_progress_is_unchanged(tiny_model, capture) -> None:
    silent = logit_lens(tiny_model, capture, top_k=3)
    calls: list[int] = []
    loud = logit_lens(
        tiny_model, capture, top_k=3, progress=lambda layer, _data: calls.append(layer)
    )

    assert calls == [0, 3]
    assert silent.to_dict() == loud.to_dict()


def test_lens_total_cap_is_separate_from_the_per_layer_cap(tiny_model, capture) -> None:
    # Four position-layer readouts at 512 vocabulary rows are 8192 bytes, well
    # under the per-layer default, so only the total cap can refuse it.
    with pytest.raises(LensCapacityError) as error:
        logit_lens(tiny_model, capture, max_total_logits_bytes=4096)
    message = str(error.value)
    assert "positions x layers" in message
    assert "cap is" in message
    # The same readout is fine once the total cap has room.
    logit_lens(tiny_model, capture, max_total_logits_bytes=1 << 20)


def test_lens_progress_default_is_none() -> None:
    assert inspect.signature(logit_lens).parameters["progress"].default is None


# ------------------------------------------------------------- interventions
def _ids() -> torch.Tensor:
    return torch.tensor([[1, 2, 3, 4]])


def test_intervene_reports_baseline_steered_and_restored(tiny_model) -> None:
    direction = torch.ones(TINY.hidden_size, dtype=torch.float32)
    stages: list[tuple[str, dict]] = []
    result = intervene(
        tiny_model,
        _ids(),
        layer=2,
        direction=direction,
        scale=2.0,
        positions=-1,
        target_token=None,
        keep_logits=True,
        progress=lambda stage, payload: stages.append((stage, payload)),
    )

    assert [stage for stage, _ in stages] == ["baseline", "steered", "restored"]
    assert all(payload["control"] is False for _, payload in stages)
    assert all(payload["target_token"] == result.target_token for _, payload in stages)
    baseline, _intervened, _restored = result.logits
    position = result.positions[-1]
    assert stages[0][1]["target_logit"] == pytest.approx(
        float(baseline[0, position, result.target_token].item())
    )
    assert stages[0][1]["top1"] == int(baseline[0, position].argmax().item())


def test_random_control_reports_control_stages(tiny_model) -> None:
    direction = torch.ones(TINY.hidden_size, dtype=torch.float32)
    stages: list[dict] = []
    result = random_direction_control(
        tiny_model,
        _ids(),
        layer=2,
        reference_direction=direction,
        scale=2.0,
        seed=3407,
        progress=lambda _stage, payload: stages.append(payload),
    )

    assert [payload["stage"] for payload in stages] == ["baseline", "steered", "restored"]
    assert all(payload["control"] is True for payload in stages)
    assert result.control is True
    assert result.record["direction_norm"] == pytest.approx(float(direction.norm()), rel=1e-5)


def test_intervention_progress_defaults_are_none() -> None:
    for function in (intervene, random_direction_control):
        assert inspect.signature(function).parameters["progress"].default is None


def test_random_control_takes_the_norm_on_the_cpu(tiny_model) -> None:
    """A GPU reference direction must not be mixed with the CPU random vector.

    The Jacobian row that seeds a steering run lives on the card, so the old code
    multiplied a CUDA norm by a CPU tensor and threw. The tiny model runs on the
    CPU here, so the test re-runs it on a device if one exists and otherwise
    checks that the direction the control builds stays a plain CPU tensor.
    """

    reference = torch.ones(TINY.hidden_size, dtype=torch.float32)
    if torch.cuda.is_available():  # pragma: no cover - only on a CUDA machine
        model = tiny_model.to("cuda")
        reference = reference.to("cuda")
        result = random_direction_control(
            model, _ids().to("cuda"), layer=2, reference_direction=reference, scale=2.0
        )
        assert result.control is True
        assert torch.isfinite(torch.tensor(result.summary["delta_norm"]))
        tiny_model.to("cpu")
        return
    result = random_direction_control(
        tiny_model, _ids(), layer=2, reference_direction=reference, scale=2.0
    )
    values = result.record["direction_values"]
    assert result.control is True
    assert len(values) == TINY.hidden_size
    assert result.record["direction_norm"] == pytest.approx(float(reference.norm()), rel=1e-4)


def test_a_three_layer_capture_only_reports_its_own_layers(tiny_model) -> None:
    """A layer that was not captured must not appear, even with a callback."""

    spec_monitor = ActivationMonitor(tiny_model, max_layers=3)
    states = spec_monitor.capture(_ids(), layers=[1, 2], positions=[-1])
    seen: list[int] = []
    logit_lens(tiny_model, states, progress=lambda layer, _data: seen.append(layer))
    assert seen == [1, 2]
