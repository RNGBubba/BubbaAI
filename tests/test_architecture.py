"""The release architecture contract: every family present, gated, and counted.

These tests use a tiny four-layer manifest so the whole graph can run on the CPU
in seconds, plus one meta-device test that measures the real 154M and 1.785B
presets against the checked-in parameter budget. The tiny model is not a claim
about quality; it is the structural proof that the bus, gates, cache and
checkpoints are wired correctly.
"""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from bubba.config import CORE_1_785B, CORE_154M, ModelConfig
from bubba.modeling import BubbaForCausalLM, KVCache
from bubba.modeling.architecture import (
    ArchitectureSpec,
    ModuleSpec,
    count_parameters,
    manifest_path,
    release_architecture,
)
from bubba.modeling.attention import sparse_window_attention
from bubba.modeling.engram import Engram
from bubba.modeling.families import FAMILIES, SIDECARS, unmapped_sidecars
from bubba.modeling.hnet import HNetFrontend
from bubba.modeling.lrc import build_kernel
from bubba.modeling.ring import ring_attention
from bubba.training.lora import apply_lora, merge_lora, trainable_parameters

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


def tiny_spec():
    return ArchitectureSpec(
        name="tiny-test",
        version="test",
        policy={},
        parameter_budget={},
        modules=(
            _module(
                "moe",
                "moe",
                (1, 2),
                {"experts": 2, "top_k": 1, "shared": True, "intermediate": 128},
            ),
            _module(
                "latent_moe",
                "latentmoe",
                (1, 3),
                {"latent": 32, "experts": 2, "top_k": 1, "intermediate": 64},
            ),
            _module("engram", "engram", (2,), {"table_size": 256, "ngram": 2}),
            _module("hypernetwork", "hypernetwork", (2, 3), {"rank": 4}),
            _module("looped_depth", "looped", (1,), {"loops": 2}),
            _module("cross_attention", "cross_attention", (2,), {"heads": 2}),
            _module("concept", "concept", (3,), {"concept_dim": 128}),
            _module("diffusion", "diffusion", (2,), {"vocab_size": 512, "steps": 2}),
            _module("jepa", "jepa", (3,), {"projection": 64}),
            _module("liquid", "liquid", (1, 2), {}),
            _module("recurrent", "recurrent", (1, 3), {"kernel": "gdn", "heads": 2}),
        ),
    )


def build_pair(open_all=False):
    """A full hybrid and a core model holding exactly the same core weights."""

    torch.manual_seed(0)
    full = BubbaForCausalLM(TINY, architecture=tiny_spec())
    torch.manual_seed(0)
    core = BubbaForCausalLM(TINY, architecture=tiny_spec(), with_sidecars=False)
    core.load_state_dict(
        {
            name: value
            for name, value in full.state_dict().items()
            if not name.startswith("model.bus.")
        },
        strict=True,
    )
    if open_all:
        full.model.bus.open_all()
    return full, core


def token_ids(length=8):
    return torch.randint(1, TINY.vocab_size, (2, length))


def test_closed_hybrid_is_bit_exact_to_the_core():
    full, core = build_pair()
    assert full.model.bus.closed
    ids = token_ids()
    logits_full = full(ids)
    logits_core = core(ids)
    assert torch.equal(logits_full, logits_core)
    loss_full = F.cross_entropy(
        logits_full[:, :-1].reshape(-1, TINY.vocab_size), ids[:, 1:].reshape(-1)
    )
    loss_core = F.cross_entropy(
        logits_core[:, :-1].reshape(-1, TINY.vocab_size), ids[:, 1:].reshape(-1)
    )
    assert torch.equal(loss_full, loss_core)

    full.zero_grad(set_to_none=True)
    core.zero_grad(set_to_none=True)
    loss_full.backward()
    loss_core.backward()
    paired = dict(full.named_parameters())
    for name, parameter in core.named_parameters():
        assert torch.equal(parameter.grad, paired[name].grad), name


def test_opening_one_gate_changes_output_and_closing_restores_it():
    full, _ = build_pair()
    ids = token_ids()
    with torch.no_grad():
        closed = full(ids)
    full.model.bus.get("moe").open_(seed=0)
    assert not full.model.bus.closed
    with torch.no_grad():
        opened = full(ids)
    assert not torch.equal(closed, opened)
    full.model.bus.get("moe").close()
    assert full.model.bus.closed
    with torch.no_grad():
        restored = full(ids)
    assert torch.equal(closed, restored)


def test_all_gates_open_train_forward_and_backward():
    full, _ = build_pair(open_all=True)
    assert full.model.bus.open_count == 11
    assert not full.model.bus.closed
    ids = token_ids()
    logits = full(ids)
    assert bool(torch.isfinite(logits).all())
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, TINY.vocab_size), ids[:, 1:].reshape(-1))
    loss.backward()
    for sidecar in full.model.bus.sidecars:
        gradient = sidecar.out_proj.weight.grad
        assert gradient is not None, sidecar.name
        assert float(gradient.norm()) > 0, sidecar.name
        assert sidecar.alpha.grad is not None, sidecar.name
        assert bool(torch.isfinite(sidecar.alpha.grad).all()), sidecar.name


def test_closed_families_are_not_executed_when_another_gate_is_open():
    full, _ = build_pair()
    full.model.bus.get("moe").open_(seed=0)
    ids = token_ids()
    logits = full(ids)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, TINY.vocab_size), ids[:, 1:].reshape(-1))
    loss.backward()
    assert full.model.bus.get("moe").out_proj.weight.grad is not None
    assert full.model.bus.get("liquid").out_proj.weight.grad is None
    assert full.model.bus.get("recurrent").out_proj.weight.grad is None


def test_open_is_idempotent_and_preserves_trained_weights():
    full, _ = build_pair()
    ids = token_ids()
    with torch.no_grad():
        closed = full(ids)
    moe = full.model.bus.get("moe")
    moe.open_(seed=0)
    with torch.no_grad():
        moe.out_proj.weight.add_(0.5)
    trained = moe.out_proj.weight.detach().clone()
    moe.open_(seed=1)
    assert torch.equal(moe.out_proj.weight.detach(), trained)
    moe.close()
    assert torch.equal(moe.out_proj.weight.detach(), trained)
    with torch.no_grad():
        assert torch.equal(full(ids), closed)
    moe.open_(seed=2)
    assert torch.equal(moe.out_proj.weight.detach(), trained)
    with torch.no_grad():
        assert not torch.equal(full(ids), closed)


def test_disabled_open_gate_is_not_counted_or_run():
    full, core = build_pair()
    full.model.bus.get("moe").open_(seed=0)
    full.model.bus.disable("moe")
    assert full.model.bus.closed
    assert full.model.bus.open_count == 0
    ids = token_ids()
    with torch.no_grad():
        assert torch.equal(full(ids), core(ids))
    full.model.bus.enable("moe")
    assert not full.model.bus.closed
    assert full.model.bus.open_count == 1


def test_every_open_gate_is_causal():
    ids = token_ids()
    changed = ids.clone()
    changed[:, -1] = 5
    for module in tiny_spec().modules:
        name = module.name
        full, _ = build_pair()
        full.model.bus.get(name).open_(seed=0)
        with torch.no_grad():
            original = full(ids)
            perturbed = full(changed)
        assert torch.equal(original[:, :-1], perturbed[:, :-1]), name
        assert not torch.equal(original[:, -1], perturbed[:, -1]), name


def test_kv_cache_matches_a_full_forward_pass():
    full, _ = build_pair()
    ids = token_ids()[0:1]
    for gate in (None, "moe", "latent_moe", "hypernetwork", "looped_depth", "diffusion", "jepa"):
        full.model.bus.close_all()
        if gate is not None:
            full.model.bus.get(gate).open_(seed=0)
        with torch.no_grad():
            reference = full(ids)
            cache = KVCache(
                num_layers=TINY.num_hidden_layers,
                max_len=32,
                kv_dim=TINY.kv_dim,
                dtype=torch.float32,
                device="cpu",
            )
            chunks = [
                full(
                    ids[:, :5],
                    position_ids=torch.arange(5).unsqueeze(0),
                    cache=cache,
                    use_cache=True,
                )
            ]
            for position in range(5, ids.shape[1]):
                chunks.append(
                    full(
                        ids[:, position : position + 1],
                        position_ids=torch.tensor([[position]]),
                        cache=cache,
                        use_cache=True,
                    )
                )
            combined = torch.cat(chunks, dim=1)
        assert torch.allclose(combined, reference, atol=1e-5, rtol=1e-4), gate


@pytest.mark.slow
def test_gradient_checkpointing_with_all_gates_open():
    full, _ = build_pair(open_all=True)
    full.model.gradient_checkpointing = True
    ids = token_ids()
    logits = full(ids)
    assert bool(torch.isfinite(logits).all())
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, TINY.vocab_size), ids[:, 1:].reshape(-1))
    loss.backward()
    assert full.model.embed_tokens.weight.grad is not None
    for sidecar in full.model.bus.sidecars:
        assert sidecar.out_proj.weight.grad is not None, sidecar.name
        assert float(sidecar.out_proj.weight.grad.norm()) > 0, sidecar.name


def test_generate_with_a_stateless_gate_open():
    full, _ = build_pair()
    full.eval()
    full.model.bus.get("moe").open_(seed=0)
    ids = token_ids()[0:1, :4]
    with torch.no_grad():
        generated = full.generate(ids, max_new_tokens=3, max_model_len=32, temperature=0.0)
    assert generated.shape == (1, 3)
    assert bool(torch.isfinite(generated).all())


def test_streaming_blockers_ignore_disabled_and_a_disabled_bus():
    full, _ = build_pair()
    ids = token_ids()[0:1]
    full.model.bus.get("liquid").open_(seed=0)
    full.model.bus.disable("liquid")
    assert full.model.bus.streaming_blockers() == []
    assert full.model.bus.closed
    assert full.model.bus.open_count == 0

    def make_cache():
        return KVCache(
            num_layers=TINY.num_hidden_layers,
            max_len=32,
            kv_dim=TINY.kv_dim,
            dtype=torch.float32,
            device="cpu",
        )

    with torch.no_grad():
        full(
            ids[:, :4],
            position_ids=torch.arange(4).unsqueeze(0),
            cache=make_cache(),
            use_cache=True,
        )
    full.model.bus.enable("liquid")
    assert full.model.bus.streaming_blockers() == ["liquid"]
    full.model.bus.enabled = False
    assert full.model.bus.streaming_blockers() == []
    assert full.model.bus.closed
    assert full.model.bus.open_count == 0
    with torch.no_grad():
        full(
            ids[:, :4],
            position_ids=torch.arange(4).unsqueeze(0),
            cache=make_cache(),
            use_cache=True,
        )
    full.model.bus.enabled = True


def test_stateful_sidecars_refuse_chunked_decode():
    full, _ = build_pair()
    full.model.bus.get("liquid").open_(seed=0)
    ids = token_ids()[0:1]
    cache = KVCache(
        num_layers=TINY.num_hidden_layers,
        max_len=32,
        kv_dim=TINY.kv_dim,
        dtype=torch.float32,
        device="cpu",
    )
    with pytest.raises(ValueError, match="liquid"):
        full(
            ids[:, :4],
            position_ids=torch.arange(4).unsqueeze(0),
            cache=cache,
            use_cache=True,
        )
    full.model.bus.close_all()
    full(
        ids[:, :4],
        position_ids=torch.arange(4).unsqueeze(0),
        cache=KVCache(
            num_layers=TINY.num_hidden_layers,
            max_len=32,
            kv_dim=TINY.kv_dim,
            dtype=torch.float32,
            device="cpu",
        ),
        use_cache=True,
    )


def test_gates_stay_fp32_through_a_model_dtype_cast():
    full, _ = build_pair(open_all=True)
    full.model.to(torch.bfloat16)
    for sidecar in full.model.bus.sidecars:
        assert sidecar.alpha.dtype == torch.float32, sidecar.name
        assert sidecar.out_proj.weight.dtype == torch.bfloat16, sidecar.name
    assert full.model.bus.open_count == 11


def test_ring_attention_matches_causal_sdpa():
    torch.manual_seed(0)
    query = torch.randn(2, 3, 10, 8)
    key = torch.randn(2, 3, 10, 8)
    value = torch.randn(2, 3, 10, 8)
    for chunk_size in (3, 4, 10):
        ring = ring_attention(query, key, value, chunk_size=chunk_size)
        reference = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        assert torch.allclose(ring, reference, atol=1e-5, rtol=1e-4), chunk_size


def test_checkpoint_round_trip_preserves_weights_and_gates(tmp_path):
    full, _ = build_pair()
    full.model.bus.get("concept").open_(seed=0)
    ids = token_ids()
    with torch.no_grad():
        expected = full(ids)
    full.save_pretrained(tmp_path)
    loaded = BubbaForCausalLM.from_pretrained(tmp_path, architecture=tiny_spec())
    with torch.no_grad():
        actual = loaded(ids)
    assert torch.equal(expected, actual)
    assert not loaded.model.bus.get("concept").is_closed()
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["bus"]["open_count"] == 1
    assert manifest["bus"]["gates"]["concept"] == [1.0]


def test_manifest_rejects_invalid_entries():
    with pytest.raises(ValueError):
        _module("moe", "moe", (4,)).layers_for(4)
    with pytest.raises(ValueError):
        _module("moe", "moe", (1, 1)).layers_for(4)
    with pytest.raises(ValueError):
        ModuleSpec(name="moe", kind="moe", attach_layers={"4": (1,)}, gate="ajar")
    module = _module("moe", "moe", (1,))
    with pytest.raises(ValueError):
        ArchitectureSpec(
            name="duplicate",
            version="test",
            modules=(module, module),
            policy={},
            parameter_budget={},
        )
    with pytest.raises(KeyError):
        release_architecture().by_kind("unknown")


def test_unknown_sidecar_kind_is_rejected():
    spec = ArchitectureSpec(
        name="unknown-kind",
        version="test",
        modules=(_module("mystery", "mystery", (1,)),),
        policy={},
        parameter_budget={},
    )
    with pytest.raises(KeyError):
        BubbaForCausalLM(TINY, architecture=spec)


@pytest.mark.slow
@pytest.mark.model
def test_manifest_budget_matches_the_measured_graph():
    budget = json.loads(manifest_path().read_text(encoding="utf-8"))["parameter_budget"]
    spec = release_architecture()
    with torch.device("meta"):
        full = BubbaForCausalLM(CORE_154M, architecture=spec)
        core = BubbaForCausalLM(CORE_154M, architecture=spec, with_sidecars=False)
        release = BubbaForCausalLM(CORE_1_785B, architecture=spec)
        release_core = BubbaForCausalLM(CORE_1_785B, architecture=spec, with_sidecars=False)
    counts = count_parameters(full)
    assert counts["total"] == budget["total_154m"]
    assert counts["per_prefix"]["sidecar"] == budget["sidecars_154m"]
    assert count_parameters(core)["total"] == budget["core_154m"]
    assert core.parameter_count() == CORE_154M.param_count() == budget["core_154m"]
    assert sum(full.model.sidecar_parameter_counts().values()) == budget["sidecars_154m"]

    big = count_parameters(release)
    assert big["total"] == budget["total_1.785b"]
    assert big["per_prefix"]["sidecar"] == budget["sidecars_1.785b"]
    assert count_parameters(release_core)["total"] == budget["core_1.785b"]
    assert release_core.parameter_count() == CORE_1_785B.param_count() == budget["core_1.785b"]

    assert (
        abs(budget["sidecars_154m"] / budget["core_154m"] - budget["sidecar_overhead"]["154m"])
        < 1e-4
    )
    assert (
        abs(
            budget["sidecars_1.785b"] / budget["core_1.785b"] - budget["sidecar_overhead"]["1.785b"]
        )
        < 1e-4
    )
    assert budget["total_154m"] == budget["core_154m"] + budget["sidecars_154m"]
    assert budget["total_1.785b"] == budget["core_1.785b"] + budget["sidecars_1.785b"]


def test_all_19_families_are_accounted_for():
    assert len(FAMILIES) == 19
    assert [family.id for family in FAMILIES] == list(range(1, 20))
    assert len({family.name for family in FAMILIES}) == 19
    assert {family.name for family in FAMILIES if family.training == "user_trained"} == {
        "moe",
        "latent_moe",
    }


def test_every_release_sidecar_has_a_ledger_row():
    manifest = release_architecture()
    names = [module.name for module in manifest.modules]
    assert len(names) == 11
    assert unmapped_sidecars(names) == []
    # N-FS-03: a bare call checks the ledger against itself.
    assert unmapped_sidecars() == []
    assert unmapped_sidecars([*names, "not-a-sidecar"]) == ["not-a-sidecar"]
    assert {sidecar.name for sidecar in SIDECARS} == set(names)


def test_family_ledger_marks_inactive_and_disabled_rows():
    by_name = {family.name: family for family in FAMILIES}
    assert by_name["encoder_decoder"].training == "inactive"
    assert by_name["looped_core"].training == "disabled"
    assert by_name["looped_core"].manifest_name is None
    assert "looped" not in by_name
    assert "self-attention" in by_name["encoder_decoder"].note


def test_export_metadata_matches_its_own_sidecar_set():
    root = Path(__file__).resolve().parent.parent
    # (sidecars present, sidecars active on load, sidecar params, total params)
    expected = {
        "bubba-1_785b-256k-non-moe": (9, 9, 71_228_954, 1_856_541_722),
        "bubba-1_785b-256k-with-moe": (11, 9, 101_910_049, 1_887_222_817),
    }
    for folder, (present, active, sidecars, total) in expected.items():
        data = json.loads((root / "exports" / folder / "config.json").read_text(encoding="utf-8"))
        budget = data["architecture"]["parameter_budget"]
        assert data["gate_state"]["open_count"] == active
        assert len(data["bubba_families"]) == present
        assert set(data["gate_state"]["disabled"]) == set(data.get("disabled_sidecars") or [])
        assert budget["sidecars_1.785b"] == sidecars
        assert budget["total_1.785b"] == total
        assert budget["total_1.785b"] == budget["core_1.785b"] + budget["sidecars_1.785b"]
        assert data["sidecar_training"] == "untrained"
        policy = data["architecture"]["policy"]["gate_policy"]
        assert "gated shut" not in policy
        assert "open at alpha 1.0" in policy


def _all_values(value: object, key: str) -> list:
    """Every value stored under ``key`` anywhere in a nested JSON document."""

    found: list = []
    if isinstance(value, dict):
        for name, item in value.items():
            if name == key:
                found.append(item)
            found.extend(_all_values(item, key))
    elif isinstance(value, list):
        for item in value:
            found.extend(_all_values(item, key))
    return found


def test_every_metadata_file_agrees_with_its_own_folder():
    """FS-01/FS-02: config.json, manifest.json and bubba_export.json must agree."""

    root = Path(__file__).resolve().parent.parent
    expected = {
        "bubba-1_785b-256k-non-moe": (9, 9, 71_228_954, 1_856_541_722),
        "bubba-1_785b-256k-with-moe": (11, 9, 101_910_049, 1_887_222_817),
    }
    for folder, (_present, active, sidecars, total) in expected.items():
        directory = root / "exports" / folder
        files = {
            name: json.loads((directory / name).read_text(encoding="utf-8"))
            for name in ("config.json", "manifest.json", "bubba_export.json")
            if (directory / name).is_file()
        }
        assert len(files) == 3, folder
        for name, data in files.items():
            opens = set(_all_values(data, "open_count"))
            budgets = set(_all_values(data, "sidecars_1.785b"))
            training = set(_all_values(data, "sidecar_training"))
            if opens:
                assert opens == {active}, (folder, name, opens)
            if budgets:
                assert budgets == {sidecars}, (folder, name, budgets)
            if name != "manifest.json":
                assert training == {"untrained"}, (folder, name, training)
            for policy in _all_values(data, "gate_policy"):
                assert "gated shut by default" not in policy, (folder, name, policy)
        for data in files.values():
            for value in _all_values(data, "total_1.785b"):
                assert value == 1_785_312_768 + sidecars, (folder, value)
        assert total == 1_785_312_768 + sidecars


def test_non_moe_architecture_variant_matches_the_export():
    root = Path(__file__).resolve().parent.parent
    variant = json.loads(
        (root / "configs" / "architecture-non-moe.json").read_text(encoding="utf-8")
    )
    export = json.loads(
        (root / "exports" / "bubba-1_785b-256k-non-moe" / "config.json").read_text(encoding="utf-8")
    )
    assert variant["schema_version"] == 1
    assert {module["name"] for module in variant["modules"]} == set(export["bubba_families"])
    assert (
        variant["parameter_budget"]["sidecars_1.785b"]
        == export["architecture"]["parameter_budget"]["sidecars_1.785b"]
    )


def test_encoder_only_is_bidirectional_and_generation_is_causal_only():
    full, _ = build_pair()
    ids = token_ids()
    changed = ids.clone()
    changed[:, -1] = 5
    with torch.no_grad():
        encoded = full.encode(ids)
        encoded_changed = full.encode(changed)
    assert encoded.shape == (2, ids.shape[1], TINY.hidden_size)
    assert not torch.equal(encoded[:, :-1], encoded_changed[:, :-1])
    with pytest.raises(ValueError):
        full.generate(ids[0:1, :4], max_new_tokens=1, mode="bidirectional")


def test_sparse_attention_matches_causal_when_window_covers_sequence():
    config = replace(TINY, attention_mode="sparse", attention_window=8)
    torch.manual_seed(0)
    model = BubbaForCausalLM(config, architecture=tiny_spec(), with_sidecars=False)
    ids = torch.randint(1, TINY.vocab_size, (1, 8))
    with torch.no_grad():
        sparse = model(ids)
        dense = model(ids, mode="causal")
    assert torch.allclose(sparse, dense, atol=1e-5, rtol=1e-4)

    long_ids = torch.randint(1, TINY.vocab_size, (1, 16))
    changed = long_ids.clone()
    changed[:, -1] = 5
    with torch.no_grad():
        original = model(long_ids)
        perturbed = model(changed)
    assert torch.equal(original[:, :-1], perturbed[:, :-1])
    assert not torch.equal(original[:, -1], perturbed[:, -1])


def test_sparse_attention_long_sequences_and_global_tokens_are_bounded():
    torch.manual_seed(0)
    for seq in (8192, 32768):
        query = torch.randn(1, 2, seq, 16)
        key = torch.randn(1, 2, seq, 16)
        value = torch.randn(1, 2, seq, 16)
        global_indices = torch.arange(4)
        output = sparse_window_attention(
            query, key, value, window=64, global_indices=global_indices
        )
        assert output.shape == query.shape
        assert torch.isfinite(output).all()
        # The query-chunk implementation never materializes an S x S matrix.
        assert output.shape[2] == seq


@pytest.mark.parametrize("kernel_name", ["gdn", "mamba3", "rwkv7", "retnet", "lstm"])
def test_each_recurrent_kernel_matches_step_and_is_causal(kernel_name):
    torch.manual_seed(0)
    kernel = build_kernel(kernel_name, 64, num_heads=4)
    x = torch.randn(2, 6, 64)
    parallel = kernel.parallel(x)
    state = kernel.initial_state(2, x.device, x.dtype)
    stepped = []
    for position in range(x.shape[1]):
        state, value = kernel.step(state, x[:, position, :])
        stepped.append(value)
    assert torch.allclose(parallel, torch.stack(stepped, dim=1), atol=1e-5, rtol=1e-4)
    changed = x.clone()
    changed[:, -1] += 1.0
    perturbed = kernel.parallel(changed)
    assert torch.equal(parallel[:, :-1], perturbed[:, :-1])


@pytest.mark.parametrize("kernel_name", ["gdn", "mamba3", "rwkv7", "retnet", "lstm"])
def test_each_recurrent_kernel_serializes_and_accepts_float64(kernel_name):
    torch.manual_seed(0)
    kernel = build_kernel(kernel_name, 32, num_heads=2).double()
    x = torch.randn(1, 5, 32, dtype=torch.float64)
    expected = kernel.parallel(x)
    clone = build_kernel(kernel_name, 32, num_heads=2).double()
    clone.load_state_dict(kernel.state_dict())
    actual = clone.parallel(x)
    assert torch.equal(expected, actual)
    assert torch.isfinite(actual).all()


def test_recurrent_kernel_selector_wires_each_kernel_into_the_bus():
    ids = token_ids()
    for kernel_name in ("gdn", "mamba3", "rwkv7", "retnet", "lstm"):
        full, _ = build_pair()
        full.model.bus.get("recurrent").module.set_kernel(kernel_name)
        full.model.bus.get("recurrent").open_(seed=0)
        logits = full(ids)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, TINY.vocab_size), ids[:, 1:].reshape(-1))
        loss.backward()
        gradient = full.model.bus.get("recurrent").out_proj.weight.grad
        assert gradient is not None, kernel_name
        assert float(gradient.norm()) > 0, kernel_name


def test_hnet_batches_examples_and_does_not_use_future_bytes():
    torch.manual_seed(0)
    frontend = HNetFrontend(64, byte_embedding=32, kernel_size=4, max_chunk=8)
    bytes_batch = torch.randint(0, 256, (2, 20))
    output = frontend(bytes_batch)
    assert output["chunk_embeddings"].shape[0] == 2
    assert output["chunk_embeddings"].shape[1] == output["chunk_mask"].shape[1]
    assert len(output["spans"]) == 2
    single = frontend(bytes_batch[0:1])
    assert output["spans"][0] == single["spans"][0]
    assert output["chunk_mask"][0, : single["chunk_embeddings"].shape[1]].all()
    assert torch.allclose(
        output["chunk_embeddings"][0, : single["chunk_embeddings"].shape[1]],
        single["chunk_embeddings"][0],
        atol=5e-2,
        rtol=5e-2,
    )
    changed = bytes_batch.clone()
    changed[:, -1] = (changed[:, -1] + 1) % 256
    changed_output = frontend(changed)
    assert torch.equal(output["chunk_embeddings"][0, 0], changed_output["chunk_embeddings"][0, 0])


def test_engram_short_sequence_keeps_the_token_axis():
    torch.manual_seed(0)
    engram = Engram(16, table_size=64, ngram=3)
    for length in (1, 2, 3, 5):
        ids = torch.randint(1, 50, (2, length))
        hidden = torch.randn(2, length, 16)
        output = engram(ids, hidden)
        assert output.shape == hidden.shape
        assert torch.isfinite(output).all()


def test_looped_execution_is_equivalent_at_one_repeat_and_causal():
    config = replace(TINY, loop_layers=(1, 2), loop_repeats=1)
    torch.manual_seed(0)
    base = BubbaForCausalLM(TINY, architecture=tiny_spec())
    torch.manual_seed(0)
    looped = BubbaForCausalLM(config, architecture=tiny_spec())
    looped.load_state_dict(base.state_dict())
    ids = token_ids()
    with torch.no_grad():
        assert torch.equal(base(ids), looped(ids))

    repeated = BubbaForCausalLM(replace(config, loop_repeats=2), architecture=tiny_spec())
    assert repeated.parameter_count() > base.parameter_count()
    changed = ids.clone()
    changed[:, -1] = 5
    with torch.no_grad():
        original = repeated(ids)
        perturbed = repeated(changed)
    assert torch.equal(original[:, :-1], perturbed[:, :-1])
    assert not torch.equal(original[:, -1], perturbed[:, -1])
    with pytest.raises(ValueError, match="looped"):
        repeated(
            ids[0:1, :4],
            position_ids=torch.arange(4).unsqueeze(0),
            cache=KVCache(
                num_layers=TINY.num_hidden_layers,
                max_len=32,
                kv_dim=TINY.kv_dim,
                dtype=torch.float32,
                device="cpu",
            ),
            use_cache=True,
        )


def test_hybrid_layout_is_causal_and_refuses_kv_cache():
    config = replace(TINY, hybrid_layers=(1, 3), recurrent_kernel="gdn")
    torch.manual_seed(0)
    model = BubbaForCausalLM(config, architecture=tiny_spec(), with_sidecars=False)
    ids = token_ids()
    changed = ids.clone()
    changed[:, -1] = 5
    with torch.no_grad():
        original = model(ids)
        perturbed = model(changed)
    assert torch.equal(original[:, :-1], perturbed[:, :-1])
    assert not torch.equal(original[:, -1], perturbed[:, -1])
    with pytest.raises(ValueError, match="hybrid"):
        model(
            ids[0:1, :4],
            position_ids=torch.arange(4).unsqueeze(0),
            cache=KVCache(
                num_layers=TINY.num_hidden_layers,
                max_len=32,
                kv_dim=TINY.kv_dim,
                dtype=torch.float32,
                device="cpu",
            ),
            use_cache=True,
        )


def test_encoder_decoder_source_pass_is_masked_and_target_is_causal():
    config = replace(TINY, encoder_decoder=True, source_encoder_layers=1)
    torch.manual_seed(0)
    model = BubbaForCausalLM(config, architecture=tiny_spec())
    model.model.bus.get("cross_attention").open_(seed=0)
    assert (
        model.parameter_count()
        > BubbaForCausalLM(
            replace(TINY, encoder_decoder=False), architecture=tiny_spec()
        ).parameter_count()
    )
    source = torch.randint(1, TINY.vocab_size, (2, 6))
    target = token_ids()
    source_mask = torch.ones_like(source)
    with torch.no_grad():
        original = model(target, source_ids=source, source_mask=source_mask)
    changed_source = source.clone()
    changed_source[:, -1] = 5
    with torch.no_grad():
        assert not torch.equal(
            original,
            model(target, source_ids=changed_source, source_mask=source_mask),
        )
    changed_target = target.clone()
    changed_target[:, -1] = 5
    with torch.no_grad():
        target_perturbed = model(changed_target, source_ids=source, source_mask=source_mask)
    assert torch.equal(original[:, :-1], target_perturbed[:, :-1])
    with pytest.raises(ValueError, match="encoder_decoder"):
        model(target)
    with pytest.raises(ValueError, match="source_ids"):
        build_pair()[0](target, source_ids=source)


@pytest.mark.slow
def test_hf_export_round_trip_matches_native_logits(tmp_path):
    pytest.importorskip("transformers")
    import json as json_module

    from transformers import AutoModelForCausalLM

    from bubba.modeling.hf import BubbaHFConfig, BubbaHFForCausalLM

    full, _ = build_pair(open_all=True)
    ids = token_ids()
    with torch.no_grad():
        expected = full(ids)
    hf_dir = tmp_path / "hf"
    hf_dir.mkdir()
    config = BubbaHFConfig(
        model_config=TINY.to_dict(),
        architecture=tiny_spec().to_dict(),
        gate_state=full.model.bus.state(),
        architectures=["BubbaHFForCausalLM"],
        auto_map={
            "AutoConfig": "configuration_bubba.BubbaHFConfig",
            "AutoModelForCausalLM": "modeling_bubba.BubbaHFForCausalLM",
        },
    )
    hf_model = BubbaHFForCausalLM(config)
    missing, unexpected = hf_model.load_state_dict(full.state_dict(), strict=False)
    assert not missing and not unexpected
    hf_model.save_pretrained(hf_dir)
    from scripts.export_hf import _write_shims

    _write_shims(hf_dir, tiny_spec().to_dict())
    payload = json_module.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    payload["architectures"] = ["BubbaHFForCausalLM"]
    payload["auto_map"] = {
        "AutoConfig": "configuration_bubba.BubbaHFConfig",
        "AutoModelForCausalLM": "modeling_bubba.BubbaHFForCausalLM",
    }
    (hf_dir / "config.json").write_text(
        json_module.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    loaded = AutoModelForCausalLM.from_pretrained(
        hf_dir, trust_remote_code=True, dtype=torch.float32
    )
    loaded.eval()
    assert loaded.__class__._can_set_experts_implementation() is False
    with torch.no_grad():
        actual = loaded(input_ids=ids, labels=ids)
    assert torch.equal(actual.logits, expected)
    assert actual.loss is not None
    with torch.no_grad():
        plain = loaded(input_ids=ids)
        masked = loaded(input_ids=ids, attention_mask=torch.ones_like(ids))
    assert torch.equal(plain.logits, masked.logits)
    with torch.no_grad():
        last_only = loaded(input_ids=ids, num_logits_to_keep=1)
    assert last_only.logits.shape[1] == 1
    assert torch.allclose(last_only.logits[:, -1], plain.logits[:, -1], atol=1e-5)
    generated = loaded.generate(ids[:, :4], max_new_tokens=1, do_sample=False)
    assert generated.shape[1] == 5
    fresh_config = type(loaded.config).from_pretrained(hf_dir)
    fresh = loaded.__class__(fresh_config).eval()
    assert fresh.model.bus.open_count == len(loaded.config.gate_state["names"])


def test_hf_config_build_on_meta_device_opens_gates():
    """Transformers 5 builds from_pretrained models on the meta device first.

    Opening a gate must not inspect tensor values there: the real weights arrive
    with the state dict. This used to raise "Tensor.item() cannot be called on
    meta tensors" for every export with open gates.
    """

    pytest.importorskip("transformers")
    from bubba.modeling.hf import BubbaHFConfig, BubbaHFForCausalLM

    architecture = ArchitectureSpec(
        name="tiny-meta",
        version="test",
        policy={},
        parameter_budget={},
        modules=tuple(
            replace(module, gate="open") if module.name == "moe" else module
            for module in tiny_spec().modules
        ),
    )
    config = BubbaHFConfig(
        model_config=TINY.to_dict(),
        architecture=architecture.to_dict(),
        gate_state={"gates": {"moe": [1.0, 1.0]}},
    )
    with torch.device("meta"):
        model = BubbaHFForCausalLM(config)
    assert next(model.parameters()).is_meta
    assert model.model.bus.open_count == 1
    assert model.model.bus.get("moe").alpha.is_meta
    assert model.model.bus.get("concept").is_closed()


def test_unsloth_lora_hook_targets_every_linear():
    """Unsloth's default/all-linear LoRA must reach the bus sidecars and MoE."""

    pytest.importorskip("transformers")
    import torch.nn as nn

    from bubba.modeling.hf import BubbaHFConfig, BubbaHFForCausalLM

    full, _ = build_pair(open_all=True)
    config = BubbaHFConfig(
        model_config=TINY.to_dict(),
        architecture=tiny_spec().to_dict(),
        gate_state=full.model.bus.state(),
    )
    model = BubbaHFForCausalLM(config)
    model.load_state_dict(full.state_dict(), strict=False)
    targets = model.unsloth_lora_target_modules(None)
    linear_names = {name for name, module in model.named_modules() if isinstance(module, nn.Linear)}
    assert any(target.endswith(".q_proj") for target in targets)
    assert any(target.endswith(".out_proj") for target in targets)
    assert any(target.endswith(".router") for target in targets)
    assert "lm_head" not in targets
    assert targets == sorted(linear_names - {"lm_head"})
    assert model.unsloth_lora_target_modules("all-linear") == targets
    assert model.unsloth_lora_target_modules(["q_proj"]) == ["q_proj"]
    assert model.unsloth_lora_target_modules("q_proj|k_proj") == "q_proj|k_proj"


def test_auto_tokenizer_loads_the_saved_tokenizer(tmp_path):
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer

    from bubba.tokenizer import BubbaTokenizer, train_bpe

    tokenizer = BubbaTokenizer(
        train_bpe(["hello world " * 40, "the quick brown fox " * 40], vocab_size=400)
    )
    tokenizer.save(tmp_path)
    loaded = AutoTokenizer.from_pretrained(tmp_path)
    text = "hello world"
    assert loaded.encode(text, add_special_tokens=False) == tokenizer.encode(text)
    tokenizer_config = json.loads((tmp_path / "tokenizer_config.json").read_text(encoding="utf-8"))
    # Transformers versions disagree about resolving a relative tokenizer_file;
    # the standard sibling tokenizer.json lookup works everywhere.
    assert "tokenizer_file" not in tokenizer_config
    assert tokenizer_config["model_max_length"] == tokenizer.max_length


def test_hnet_front_end_is_available_from_the_model():
    config = replace(TINY, hnet_frontend=True)
    torch.manual_seed(0)
    model = BubbaForCausalLM(config, architecture=tiny_spec(), with_sidecars=False)
    bytes_batch = torch.randint(0, 256, (2, 16))
    output = model.encode_bytes(bytes_batch)
    assert output["chunk_embeddings"].shape[0] == 2
    assert output["chunk_mask"].shape[0] == 2
    with pytest.raises(ValueError, match="hnet_frontend"):
        build_pair()[0].encode_bytes(bytes_batch)


def test_manual_lora_trains_a_small_adapter_and_merges_back():
    torch.manual_seed(0)
    model = BubbaForCausalLM(TINY, architecture=tiny_spec(), with_sidecars=False)
    ids = token_ids()
    replaced = apply_lora(model, rank=4, alpha=8)
    assert replaced
    trainable = trainable_parameters(model)
    assert trainable
    total = sum(parameter.numel() for parameter in model.parameters())
    assert sum(parameter.numel() for parameter in trainable) < total * 0.1
    logits = model(ids)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, TINY.vocab_size), ids[:, 1:].reshape(-1))
    loss.backward()
    assert any(parameter.grad is not None for parameter in trainable)
    with torch.no_grad():
        before = model(ids)
    merge_lora(model)
    with torch.no_grad():
        after = model(ids)
    assert torch.equal(before, after)
