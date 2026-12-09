"""Tests for the J-Space lows: JS-04, JS-07..JS-12, JS-16..JS-18, JS-21.

Each test builds a tiny CPU model, so nothing here needs a GPU, a checkpoint or
the live store.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from bubba.cognition.jspace.hooks import (
    ActivationMonitor,
    input_device,
    model_dtype,
    model_revision,
)
from bubba.cognition.jspace.interventions import (
    control_effect,
    intervene,
    patch_activation,
    random_direction_control,
    reproduce,
    steer_concept,
)
from bubba.cognition.jspace.jacobian import jacobian_row

HIDDEN = 8
VOCAB = 16


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(HIDDEN, HIDDEN)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden + torch.tanh(self.linear(hidden))


class TinyModel(nn.Module):
    """A three-block model with a ``layers`` list, a ``norm`` and an ``lm_head``."""

    def __init__(self, layers: int = 3, source: str | None = None) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.embed = nn.Embedding(VOCAB, HIDDEN)
        self.layers = nn.ModuleList([Block() for _ in range(layers)])
        self.norm = nn.LayerNorm(HIDDEN)
        self.lm_head = nn.Linear(HIDDEN, VOCAB, bias=False)
        self.config = SimpleNamespace(model_type="tiny", _name_or_path=source)

    def forward(self, input_ids, attention_mask=None):
        hidden = self.embed(input_ids)
        for layer in self.layers:
            hidden = layer(hidden)
        return SimpleNamespace(logits=self.lm_head(self.norm(hidden)))


def _ids() -> torch.Tensor:
    return torch.tensor([[1, 2, 3]])


def _vector(seed: int) -> torch.Tensor:
    return torch.randn(HIDDEN, generator=torch.Generator().manual_seed(seed))


def test_js04_the_result_keeps_a_summary_not_full_logits() -> None:
    model = TinyModel()
    result = intervene(model, _ids(), layer=0, direction=_vector(1), target_token=5)

    assert result.logits is None
    assert result.summary["positions"] == [2]
    assert set(result.summary) >= {"baseline_top1", "delta_norm", "target_delta", "changed"}
    assert "baseline_logits" not in result.to_dict()

    kept = intervene(model, _ids(), layer=0, direction=_vector(1), target_token=5, keep_logits=True)
    assert kept.logits is not None
    assert kept.logits[0].shape == (1, 3, VOCAB)
    kept.release()
    assert kept.logits is None


def test_js07_dtype_is_the_compute_dtype_not_the_raw_parameter_dtype() -> None:
    model = nn.Module()
    model.quantised = nn.Parameter(torch.zeros(2, dtype=torch.uint8), requires_grad=False)
    model.weight = nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))

    compute, raw = model_dtype(model)
    assert compute == "bfloat16"
    assert raw == "uint8"


def test_js08_capture_evaluates_and_restores_training_mode() -> None:
    model = TinyModel()
    model.train()
    capture = ActivationMonitor(model).capture(_ids())

    assert capture.states
    assert capture.extra["parameter_dtype"] == "float32"
    assert model.training is True, "capture must put the model back in training mode"


def test_js08_the_restore_check_is_numerical() -> None:
    model = TinyModel()
    result = intervene(model, _ids(), layer=0, direction=_vector(2), target_token=5)
    assert result.restored is True
    assert result.summary["restored_top1"] == result.summary["baseline_top1"]


def test_js09_jacobian_row_works_inside_no_grad() -> None:
    model = TinyModel()
    with torch.no_grad():
        row = jacobian_row(model, _ids(), layer=0, target_token=7, position=-1)

    assert row.gradient.shape == (HIDDEN,)
    assert float(row.gradient.norm()) > 0


def test_js10_steering_and_patching_change_the_logits() -> None:
    model = TinyModel()
    steered = steer_concept(model, _ids(), layer=0, concept_vector=_vector(3), scale=0.5)

    assert steered.kind == "steer"
    assert steered.summary["changed"] is True
    assert steered.restored is True

    patched = patch_activation(model, _ids(), layer=0, position=-1, source_hidden=_vector(4))
    assert patched.kind == "patch"
    assert patched.summary["changed"] is True
    assert patched.restored is True


def test_js11_the_control_is_compared_not_just_labelled() -> None:
    model = TinyModel()
    direction = _vector(5)
    steered = intervene(model, _ids(), layer=0, direction=direction, scale=0.5, target_token=5)
    control = random_direction_control(
        model, _ids(), layer=0, reference_direction=direction, scale=0.5, target_token=5
    )

    effect = control_effect(steered, control)
    assert effect["matched"] is True
    assert effect["steered_delta"] > 0
    assert effect["control_delta"] > 0
    assert effect["ratio"] is not None
    assert control.record["seed"] == 3407

    with pytest.raises(ValueError, match="not a control run"):
        control_effect(steered, steered)


def test_js12_a_saved_result_can_be_reproduced(tmp_path: Path) -> None:
    model = TinyModel()
    direction = _vector(6)
    first = intervene(model, _ids(), layer=1, direction=direction, scale=0.25, target_token=5)

    path = first.save(tmp_path / "runs" / "steer.json")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["record"]["prompt_sha256"]
    assert saved["record"]["direction_sha256"]
    assert saved["record"]["model_revision"] is None

    again = reproduce(model, _ids(), direction, saved["record"])
    assert again.summary["target_delta"] == pytest.approx(first.summary["target_delta"], abs=1e-6)

    with pytest.raises(ValueError, match="direction_sha256"):
        reproduce(model, _ids(), direction * 2, saved["record"])


def test_n_js01_a_control_run_replays_from_its_own_manifest(tmp_path: Path) -> None:
    """N-JS-01: a saved control must carry the material to replay itself."""

    model = TinyModel()
    reference = _vector(7)
    control = random_direction_control(
        model, _ids(), layer=1, reference_direction=reference, scale=0.5, target_token=5
    )
    saved = json.loads(control.save(tmp_path / "control.json").read_text(encoding="utf-8"))
    record = saved["record"]

    assert saved["control"] is True
    assert record["direction_values"], "a control record must carry its own direction"

    replay = reproduce(model, _ids(), None, record)
    assert replay.control is True
    assert replay.kind == "control"
    assert replay.summary["baseline_top1"] == control.summary["baseline_top1"]
    assert replay.summary["target_delta"] == pytest.approx(
        control.summary["target_delta"], abs=1e-6
    )

    steered = intervene(model, _ids(), layer=1, direction=reference, scale=0.5, target_token=5)
    assert control_effect(steered, replay)["matched"] is True

    with pytest.raises(ValueError, match="direction_sha256"):
        reproduce(model, _ids(), reference, record)


def test_js16_capture_refuses_more_positions_than_the_cap() -> None:
    model = TinyModel()
    monitor = ActivationMonitor(model, max_positions=2)

    with pytest.raises(ValueError, match="cap is 2"):
        monitor.capture(torch.tensor([[1, 2, 3, 4]]), positions=[0, 1, 2])

    assert monitor.capture(torch.tensor([[1, 2, 3, 4]]), positions=[0, 1]).states


def test_js17_revision_is_a_hash_not_a_display_name(tmp_path: Path) -> None:
    export = tmp_path / "export"
    export.mkdir()
    digest = "a" * 64
    (export / "manifest.json").write_text(
        json.dumps({"files": {"model.safetensors": digest}}), encoding="utf-8"
    )
    assert model_revision(TinyModel(source=str(export))) == "manifest:" + "a" * 16

    local = tmp_path / "plain"
    local.mkdir()
    assert model_revision(TinyModel(source=str(local))).startswith("local:")

    assert model_revision(TinyModel(source=None)) is None


def test_js18_a_padded_batch_is_refused_with_a_clear_error() -> None:
    model = TinyModel()
    monitor = ActivationMonitor(model)

    with pytest.raises(ValueError, match="one sequence at a time"):
        monitor.capture(torch.tensor([[1, 2], [3, 4]]))


def test_js21_input_device_comes_from_the_model_not_its_parameters() -> None:
    model = TinyModel()
    assert input_device(model).type == "cpu"

    model.device = torch.device("meta")
    assert input_device(model).type == "meta"
