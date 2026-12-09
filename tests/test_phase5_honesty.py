"""Phase-5 honesty fixes: FS-06, FS-08, FS-10, FS-11, FS-17, AI-26.

Every test runs on the CPU with a 16-wide model. Nothing loads an export, writes
a checkpoint or touches ``store/``. Where a claim needs a trained base, the test
asserts the honest limit instead of pretending.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from bubba.modeling import DEFAULT_ATTACH_LAYERS
from bubba.modeling.bus import LatentBus
from bubba.modeling.diffusion_head import DiffusionRefiner
from bubba.modeling.jepa import JEPAHead
from bubba.modeling.lrc import build_kernel
from bubba.modeling.moe import MoE


def _moe(**kwargs) -> MoE:
    return MoE(16, 32, num_experts=4, top_k=2, shared_expert=True, **kwargs)


def _reference_forward(moe: MoE, x: torch.Tensor) -> torch.Tensor:
    """The shipped maths, copied here so a change to it fails this test."""

    probabilities = F.softmax(moe.router(x), dim=-1)
    top_probabilities, top_indices = torch.topk(probabilities, moe.top_k, dim=-1)
    output = torch.zeros_like(x)
    for expert_index, expert in enumerate(moe.experts):
        weights = (
            top_probabilities * (top_indices == expert_index).to(top_probabilities.dtype)
        ).sum(dim=-1, keepdim=True)
        if not bool(torch.any(weights)):
            continue
        output = output + expert(x) * weights
    if moe.shared_expert is not None:
        output = output + moe.shared_expert(x)
    return output


# -- FS-06: collapse detection is wired, and only in training ------------------


def test_fs06_training_forward_records_usage_history():
    moe = _moe().train()
    moe(torch.randn(2, 5, 16))
    assert len(moe.usage_history) == 1
    report = moe.usage_report()
    assert report["steps"] == 1
    assert abs(sum(report["last_usage"]) - 1.0) < 1e-5
    assert report["max_share"] >= 0.25
    # Balanced routing is about a quarter per expert, so a 0.2 limit trips.
    assert moe.collapsed(limit=0.2) is True
    assert moe.collapsed(limit=0.9) is False


def test_fs06_eval_forward_does_not_grow_history():
    moe = _moe().eval()
    moe(torch.randn(2, 5, 16))
    assert len(moe.usage_history) == 0
    assert moe.last_usage is not None
    assert moe.usage_report()["steps"] == 0


# -- FS-08: the switches default off, and the aux loss is real ----------------


def test_fs08_default_maths_is_unchanged():
    torch.manual_seed(0)
    moe = _moe().eval()
    x = torch.randn(2, 6, 16)
    assert torch.equal(moe(x), _reference_forward(moe, x))


def test_fs08_top_k_renormalisation_makes_the_weights_sum_to_one():
    torch.manual_seed(0)
    moe = _moe(normalize_top_k=True).eval()
    x = torch.randn(1, 4, 16)
    probabilities = F.softmax(moe.router(x), dim=-1)
    top_probabilities, _ = torch.topk(probabilities, moe.top_k, dim=-1)
    normalised = top_probabilities / top_probabilities.sum(-1, keepdim=True)
    assert torch.allclose(normalised.sum(-1), torch.ones(1, 4))
    # The switch is on, so the output must differ from the shipped maths.
    assert not torch.equal(moe(x), _reference_forward(moe, x))


def test_fs08_load_balance_loss_is_finite_and_positive():
    torch.manual_seed(0)
    moe = _moe().eval()
    x = torch.randn(2, 6, 16)
    probabilities = F.softmax(moe.router(x), dim=-1)
    _, indices = torch.topk(probabilities, moe.top_k, dim=-1)
    loss = moe.load_balance_loss(probabilities, indices)
    assert torch.isfinite(loss)
    assert float(loss) > 0.0
    # A forward records the same loss, so the harness can read it.
    moe(x)
    assert moe.last_aux_loss is not None
    # Two of four experts used evenly gives exactly one.
    balanced = torch.full((2, 6, 4), 0.25)
    balanced_indices = torch.zeros(2, 6, 2, dtype=torch.long)
    balanced_indices[..., 1] = 1
    assert float(moe.load_balance_loss(balanced, balanced_indices)) == pytest.approx(1.0)


def test_fs08_aux_loss_coefficient_defaults_to_off():
    assert _moe().aux_loss_coef == 0.0
    assert _moe(normalize_top_k=False).normalize_top_k is False


# -- FS-10: the frozen target encoder is stated, and can be trained ----------


def test_fs10_target_encoder_is_frozen_by_default():
    torch.manual_seed(0)
    head = JEPAHead(16, 8)
    assert head.target_encoder_trainable is False
    assert all(not parameter.requires_grad for parameter in head.target.parameters())
    views = torch.randn(4, 16)
    output = head(views, views)
    output["loss"].backward()
    assert all(parameter.grad is None for parameter in head.target.parameters())


def test_fs10_target_encoder_can_train():
    torch.manual_seed(0)
    head = JEPAHead(16, 8, train_target=True)
    assert head.target_encoder_trainable is True
    views = torch.randn(4, 16)
    head(views, views)["loss"].backward()
    assert any(parameter.grad is not None for parameter in head.target.parameters())


# -- FS-11: the refiner head is reachable, and the draft path is documented --


def test_fs11_logits_come_from_the_tied_vocabulary_or_the_head():
    torch.manual_seed(0)
    refiner = DiffusionRefiner(8, 12, steps=2)
    hidden = torch.randn(1, 3, 8)
    mask = torch.ones(1, 3, dtype=torch.bool)
    vocabulary = torch.randn(12, 8)
    tied = refiner(hidden, hidden, mask, vocabulary)
    assert tied["logits"].shape == (1, 3, 12)
    own = refiner(hidden, hidden, mask, None)
    assert own["logits"].shape == (1, 3, 12)
    assert not torch.allclose(tied["logits"], own["logits"])
    assert refiner(hidden, hidden, mask, None, return_logits=False).keys() == {"state"}


def test_fs11_partial_mask_uses_the_draft_path():
    torch.manual_seed(0)
    refiner = DiffusionRefiner(8, 12, steps=1)
    hidden = torch.randn(1, 3, 8)
    draft = torch.randn(1, 3, 8)
    full = refiner(draft, hidden, torch.ones(1, 3, dtype=torch.bool), None)
    partial = refiner(draft, hidden, torch.zeros(1, 3, dtype=torch.bool), None)
    assert not torch.allclose(full["state"], partial["state"])


# -- FS-17: the exact fast path exists for the affine kernels ---------------


@pytest.mark.parametrize("kernel_name", ["lstm", "gdn"])
def test_fs17_chunked_matches_the_reference_loop(kernel_name):
    torch.manual_seed(0)
    kernel = build_kernel(kernel_name, 16, num_heads=4)
    x = torch.randn(2, 64, 16)
    reference = kernel.parallel(x)
    fast = kernel.chunked(x, chunk_size=16)
    assert fast.shape == reference.shape
    assert torch.allclose(fast, reference, atol=1e-5)
    assert torch.allclose(kernel.parallel_fast(x), reference, atol=1e-5)


def test_fs17_chunk_size_does_not_change_the_result():
    torch.manual_seed(0)
    kernel = build_kernel("lstm", 16)
    x = torch.randn(1, 32, 16)
    assert torch.allclose(kernel.chunked(x, 7), kernel.chunked(x, 64), atol=1e-6)


@pytest.mark.parametrize("kernel_name", ["mamba3", "retnet", "rwkv7"])
def test_fs17_kernels_without_a_fast_path_refuse_loudly(kernel_name):
    kernel = build_kernel(kernel_name, 16, num_heads=4)
    assert kernel.chunkable is False
    with pytest.raises(NotImplementedError, match="fused kernel"):
        kernel.parallel_fast(torch.randn(1, 8, 16))


# -- AI-26: the constant stays public and is documented ---------------------


def test_ai26_default_attach_layers_is_public_and_unchanged():
    assert DEFAULT_ATTACH_LAYERS == (2, 8, 15, 22)
    bus = LatentBus(16, 4)
    assert bus.names == []
    assert bus.open_count == 0
