"""Hugging Face adapters for the clean-room Bubba graph.

This is an inference/export interface, not a new model: the native ``BubbaModel``
remains the implementation. The adapter exposes a ``PreTrainedModel`` with a
causal-LM loss so Transformers/Unsloth can load the checkpoint for inference or
for the user's own Unsloth training run.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast

from ..config import ModelConfig
from .architecture import ArchitectureSpec, release_architecture
from .core import BubbaModel


def _prepare_attention_mask(
    attention_mask: torch.Tensor | None, sequence_length: int
) -> torch.Tensor | None:
    """Keep the common all-ones mask off the quadratic path.

    A normal generation or single-document prefill passes an all-ones 2-D
    mask. The attention kernel already applies causal masking, so expanding
    that mask into ``(B, 1, S, S)`` wastes memory and makes 256K impossible.
    Packed padding still gets the exact 4-D mask for moderate lengths; at
    very long lengths a dense mask would be tens of GiB, so reject it with a
    clear error instead of silently attempting the allocation.
    """

    if attention_mask is None:
        return None
    if attention_mask.dim() == 4:
        return attention_mask
    if attention_mask.dim() != 2:
        raise ValueError("attention_mask must be 2-D or 4-D")
    if bool(attention_mask.bool().all()):
        return None
    if sequence_length > 8192:
        raise ValueError(
            "packed padding above 8192 tokens is not supported by the dense "
            "mask fallback; use unpadded documents or segment_ids"
        )
    causal = torch.ones(
        sequence_length,
        sequence_length,
        device=attention_mask.device,
        dtype=torch.bool,
    ).tril()
    return attention_mask.bool()[:, None, None, :] & causal[None, None, :, :]


class BubbaHFConfig(PretrainedConfig):
    model_type = "bubba_core"

    def __init__(
        self,
        model_config: dict | None = None,
        architecture: dict | None = None,
        gate_state: dict | None = None,
        **kwargs,
    ) -> None:
        self.model_config = dict(model_config or {})
        self.architecture = dict(architecture or {})
        self.gate_state = dict(gate_state or {})
        super().__init__(**kwargs)
        for key, value in self.model_config.items():
            setattr(self, key, value)
        self.vocab_size = int(self.model_config.get("vocab_size", 65536))
        self.tie_word_embeddings = True
        # The core graph has no KV cache; make the generation contract explicit
        # in config.json instead of only assuming it.
        self.use_cache = False


class BubbaHFForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = BubbaHFConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    all_tied_weights_keys: dict[str, str] = {}
    _tied_weights_keys: list[str] = []
    # Transformers 5 unions these with a set during loading; some patched
    # loaders leave a list behind, so pin the public type here.
    _keys_to_ignore_on_load_unexpected: set[str] = set()
    _keys_to_ignore_on_load_missing: set[str] = set()

    def __init__(self, config: BubbaHFConfig) -> None:
        super().__init__(config)
        model_config = ModelConfig.from_dict(config.model_config)
        architecture = (
            ArchitectureSpec.from_dict(config.architecture)
            if config.architecture
            else release_architecture()
        )
        self.model = BubbaModel(model_config, architecture=architecture)
        if config.gate_state:
            self.model.bus.load_state(config.gate_state)
        for module in architecture.modules:
            if module.gate == "open":
                self.model.bus.get(module.name).open_()

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        # The decoder's LM head is the tied embedding matrix, so output and
        # input embeddings are the same module by construction.
        return self.model.embed_tokens

    def set_output_embeddings(self, value: nn.Module) -> None:
        self.model.embed_tokens = value

    def tie_weights(self, *args, **kwargs) -> None:
        # Already tied: BubbaModel applies the LM head with ``F.linear`` against
        # ``embed_tokens.weight``. Keep the no-op explicit for Transformers.
        return None

    def _set_gradient_checkpointing(self, module=None, value: bool = True) -> None:
        self.model.gradient_checkpointing = bool(value)

    @classmethod
    def _can_set_experts_implementation(cls) -> bool:
        """Transformers 5.5 probes the class source file for grouped-MM MoE.

        This model computes its own experts inside ``BubbaModel`` and never uses
        the decorator the probe looks for. Returning False makes Transformers
        fall back to its eager experts setting instead of opening ``__file__``.
        """

        return False

    def unsloth_lora_target_modules(
        self,
        target_modules=None,
        attention: bool = True,
        mlp: bool = True,
    ) -> list[str] | str:
        """Map Unsloth's LoRA targets onto every Linear projection here.

        Unsloth calls this hook when the model class defines it. Its default
        (``None``) and ``"all-linear"`` expand to every ``nn.Linear`` leaf, so
        the bus sidecars and MoE routers/experts are adapted alongside the
        attention and MLP blocks. An explicit PEFT target string or list is
        passed through unchanged, leaving a narrowed request to the caller.
        """

        if isinstance(target_modules, str) and target_modules != "all-linear":
            return target_modules
        if isinstance(target_modules, (list, tuple)) and target_modules:
            return list(target_modules)
        targets: set[str] = set()
        for name, module in self.named_modules():
            # Exact paths avoid matching non-Linear containers such as
            # ConceptHead, which shares the leaf name "head" with its child.
            # Only the top-level tied LM head is excluded; the diffusion
            # refiner's own ``lm_head`` Linear is a trainable sidecar.
            if isinstance(module, nn.Linear) and name != "lm_head":
                targets.add(name)
        return sorted(targets)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        source_ids: torch.Tensor | None = None,
        source_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        if input_ids is None:
            raise ValueError("input_ids is required")
        attention_mask = _prepare_attention_mask(attention_mask, input_ids.shape[1])
        logits_to_keep = kwargs.pop("num_logits_to_keep", kwargs.pop("logits_to_keep", None))
        if logits_to_keep is not None and labels is None:
            logits_to_keep = int(logits_to_keep)
            if logits_to_keep <= 0:
                logits_to_keep = None
        else:
            logits_to_keep = None
        logits = self.model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            source_ids=source_ids,
            source_mask=source_mask,
            logits_to_keep=logits_to_keep,
        )
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return CausalLMOutputWithPast(loss=loss, logits=logits)

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> dict:
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "use_cache": False,
        }


__all__ = ["BubbaHFConfig", "BubbaHFForCausalLM"]
