from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from bubba.evaluation.harness import (
    ablation_table,
    build_windows,
    evaluate_loaded,
    family_table,
)
from bubba.modeling.families import FAMILIES


class FakeTokenizer:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text.split())))}


class FakeModel:
    training = True

    def __init__(self, vocab: int = 8) -> None:
        self.vocab = vocab
        self.training = True
        self.logits = None

    def eval(self):
        self.training = False
        return self

    def train(self, mode=True):
        self.training = mode
        return self

    def __call__(self, input_ids, attention_mask=None):
        batch, length = input_ids.shape
        logits = torch.zeros(batch, length, self.vocab)
        self.logits = logits
        return SimpleNamespace(logits=logits)


def test_build_windows_is_fixed_and_bounded() -> None:
    tokenizer = FakeTokenizer()
    text = " ".join(f"w{index}" for index in range(100))
    windows = build_windows(text, tokenizer, seq_len=8, max_windows=2)
    assert len(windows) == 2
    assert all(len(window) == 9 for window in windows)
    with pytest.raises(ValueError):
        build_windows("short", tokenizer, seq_len=20, max_windows=1)


def test_evaluate_loaded_returns_loss_and_restores_mode() -> None:
    model = FakeModel(vocab=8)
    result = evaluate_loaded(model, [[0, 1, 2, 3]], device="cpu")
    assert result["tokens"] == 3
    assert result["windows"] == 1
    assert math.isclose(result["loss"], math.log(8), rel_tol=1e-5)
    assert model.training is True


def test_ablation_disables_and_restores_sidecars() -> None:
    class Bus:
        names = ["alpha", "beta"]
        disabled: set[str] = set()
        enabled = True

        def disable(self, name):
            self.disabled.add(name)

        def enable(self, name):
            self.disabled.discard(name)

        def state(self):
            return {
                "names": list(self.names),
                "disabled": sorted(self.disabled),
                "enabled": self.enabled,
            }

    model = FakeModel(vocab=8)
    model.model = SimpleNamespace(bus=Bus())
    result = ablation_table(model, [[0, 1, 2, 3]], device="cpu")
    assert [row["sidecar"] for row in result["sidecars"]] == ["alpha", "beta"]
    assert all(row["status"] == "measured" for row in result["sidecars"])
    assert model.model.bus.disabled == set()


def test_family_table_covers_all_nineteen_families() -> None:
    ablation = {
        "sidecars": [
            {
                "sidecar": "moe",
                "baseline_loss": 1.0,
                "ablated_loss": 1.1,
                "delta_loss": 0.1,
                "status": "measured",
            }
        ]
    }
    table = family_table(ablation, {"names": ["moe"]})
    assert len(table) == 19
    assert {row["family"] for row in table} == {family.name for family in FAMILIES}
    moe = next(row for row in table if row["family"] == "moe")
    assert moe["ablation"] == "measured"
    assert moe["delta_loss"] == 0.1
    dense = next(row for row in table if row["family"] == "dense_decoder")
    assert dense["ablation"] == "not-a-sidecar"
    assert dense["implementation"] == "core"
    assert dense["present_in_export"] is True
    mode = next(row for row in table if row["family"] == "encoder_only")
    assert mode["presence"] == "config-selectable"
    assert mode["present_in_export"] is True
    recurrent = next(row for row in table if row["family"] == "mamba3")
    if recurrent["sidecar"] == "recurrent":
        assert recurrent["shared_sidecar"] is True
