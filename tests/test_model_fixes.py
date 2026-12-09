"""Phase 4 model fixes: FS-05, FS-09, FS-18, FS-21, FS-22, FS-24.

Every test here runs on the CPU with the tiny four-layer config. Nothing loads
an export, writes a checkpoint or touches ``store/``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from bubba.config import ModelConfig
from bubba.modeling import BubbaForCausalLM
from bubba.modeling.architecture import ArchitectureSpec, ModuleSpec
from bubba.modeling.bus import LatentBus
from bubba.modeling.core import KVCacheUnsupported
from bubba.modeling.engram import Engram
from bubba.modeling.hnet import HNetFrontend
from bubba.modeling.kv import KVCache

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


def _module(name, kind, layers, config=None):
    return ModuleSpec(
        name=name,
        kind=kind,
        attach_layers={"4": tuple(layers)},
        gate="closed",
        config=config or {},
    )


def _spec(*modules):
    return ArchitectureSpec(
        name="tiny-fixes",
        version="test",
        policy={},
        parameter_budget={},
        modules=tuple(modules),
    )


def _tiny_model(*modules):
    spec = _spec(
        *(modules or (_module("engram", "engram", (2,), {"table_size": 256, "ngram": 2}),))
    )
    model = BubbaForCausalLM(TINY, architecture=spec)
    return model.eval()


# -- FS-05: the cache refusal is explicit and named -------------------------


def test_fs05_cache_refusal_names_the_blocking_sidecars():
    model = _tiny_model()
    model.model.bus.get("engram").open_()
    assert model.model.cache_supported is False
    assert model.model.cache_blockers == ["engram"]

    cache = KVCache(TINY.num_hidden_layers, 256, TINY.kv_dim)
    with pytest.raises(KVCacheUnsupported) as caught:
        model(input_ids=torch.randint(0, 512, (1, 4)), cache=cache, use_cache=True)
    assert caught.value.blockers == ["engram"]
    assert "engram" in str(caught.value)


def test_fs05_cache_is_supported_once_every_gate_is_closed():
    model = _tiny_model()
    model.model.bus.get("engram").open_()
    model.model.bus.close_all()
    assert model.model.cache_supported is True
    assert model.model.cache_blockers == []


# -- FS-09: no module is silently outside the FLOP budget -------------------


@pytest.mark.parametrize("name", ["architecture-release.json", "architecture-non-moe.json"])
def test_fs09_every_module_is_in_the_flops_budget(name):
    config = json.loads((ROOT / "configs" / name).read_text(encoding="utf-8"))
    modules = [module["name"] for module in config["modules"]]
    budget = config["parameter_budget"]
    assert budget["release_budget_excludes"] == []
    counted = budget["flops_budget"]["counted_modules"]
    assert budget["flops_budget"]["excluded"] == []
    assert sorted(counted) == sorted(modules)


# -- FS-18: the Engram default table is small -------------------------------


def test_fs18_engram_default_table_is_small():
    with torch.device("meta"):
        engram = Engram(1536)
    assert engram.table_size == 1 << 16
    parameters = sum(parameter.numel() for parameter in engram.parameters())
    assert parameters < 110_000_000


def test_fs18_the_large_table_is_still_available_explicitly():
    with torch.device("meta"):
        engram = Engram(1536, table_size=1 << 20)
    assert engram.table_size == 1 << 20
    assert engram.table.weight.numel() == (1 << 20) * 1536


# -- FS-21: the bus does not rebuild the active list per layer --------------


def test_fs21_forward_does_not_build_the_active_sidecar_list(monkeypatch):
    model = _tiny_model()
    model.model.bus.get("engram").open_()
    calls = {"count": 0}
    original = LatentBus._active_sidecars

    def counting(self):
        calls["count"] += 1
        return original(self)

    monkeypatch.setattr(LatentBus, "_active_sidecars", counting)
    with torch.no_grad():
        model(input_ids=torch.randint(0, 512, (1, 8)))
    assert calls["count"] == 0


# -- FS-22: the byte front end handles empty input and scans in tensors -----


def _reference_spans(probabilities, sequence, max_chunk, causal):
    spans = []
    start = 0
    while start < sequence:
        end = min(sequence, start + max_chunk)
        for candidate in range(start + 1, end + 1):
            if candidate == sequence:
                end = candidate
                break
            boundary = candidate - 1 if causal else candidate
            if float(probabilities[boundary]) > 0.5:
                end = max(candidate, start + 1)
                break
        spans.append((start, end))
        start = end
    return spans


def test_fs22_empty_byte_input_returns_empty_chunks():
    frontend = HNetFrontend(32, byte_embedding=8, kernel_size=2, max_chunk=4)
    out = frontend(torch.zeros(2, 0, dtype=torch.long))
    assert out["chunk_embeddings"].shape == (2, 0, 32)
    assert out["chunk_mask"].shape == (2, 0)
    assert out["boundary_logits"].shape == (2, 0)
    assert out["spans"] == [[], []]


@pytest.mark.parametrize("causal", [True, False])
def test_fs22_chunk_spans_match_the_reference_algorithm(causal):
    torch.manual_seed(7)
    frontend = HNetFrontend(16, byte_embedding=8, kernel_size=2, max_chunk=5, causal=causal)
    byte_ids = torch.randint(0, 256, (1, 16))
    out = frontend(byte_ids)
    probabilities = torch.sigmoid(out["boundary_logits"][0]).tolist()
    expected = _reference_spans(probabilities, 16, 5, causal)
    assert out["spans"][0] == expected
    assert out["spans"][0][0][0] == 0
    assert out["spans"][0][-1][1] == 16


# -- FS-24: the GGUF manifest records what the dropped sidecars change ------


def test_fs24_sidecar_logit_delta_is_measured_and_restored():
    from trainer.export import sidecar_logit_delta

    model = _tiny_model()
    bus = model.model.bus
    bus.get("engram").open_()
    ids = torch.randint(0, 512, (1, 6))
    result = sidecar_logit_delta(model, ids)
    assert result["status"] == "compared"
    assert result["open_sidecars"] == 1
    assert result["max_abs_logit_delta"] > 0.0
    # The probe must leave the graph exactly as it found it.
    assert bus.open_count == 1


def test_fs24_a_closed_graph_reports_zero_delta():
    from trainer.export import sidecar_logit_delta

    model = _tiny_model()
    result = sidecar_logit_delta(model, torch.randint(0, 512, (1, 6)))
    assert result["status"] == "compared"
    assert result["open_sidecars"] == 0
    assert result["max_abs_logit_delta"] == 0.0
