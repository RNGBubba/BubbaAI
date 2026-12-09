"""The Bubba core decoder: pre-norm GQA + SwiGLU, tied embeddings.

A deliberately conventional, auditable decoder implemented here from scratch.
The novelty of Bubba is the gated family bus, the 256K training programme and
the cognitive layer, not a secret attention equation.

No vendor checkpoint, tokenizer or model code is loaded anywhere in this file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ..config import ModelConfig
from ..util import now_iso, read_json, sha256_file, write_json
from .architecture import ArchitectureSpec, count_parameters, release_architecture
from .attention import VALID_MODES, BubbaAttention
from .bus import LatentBus
from .encoder_decoder import SourceEncoder, source_attention_mask
from .errors import ContextLengthError
from .hnet import HNetFrontend
from .kv import KVCache
from .layers import Linear, RMSNorm, RotaryEmbedding, SwiGLU
from .lrc import build_kernel
from .release import build_sidecars

TORCH_DTYPES = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


class KVCacheUnsupported(ValueError):
    """A KV cache cannot reproduce this graph; decode the full sequence instead.

    The shipped exports open every sidecar, and several families read the whole
    chunk (engram, cross-attention, concept, liquid, recurrent). Chunked decode
    would feed them a different input, so the cache is refused instead of
    returning silently different logits.
    """

    def __init__(self, message: str, *, blockers: list[str] | None = None) -> None:
        super().__init__(message)
        self.blockers = list(blockers or [])


class BubbaBlock(nn.Module):
    """One pre-norm decoder block, with the bus applied after the MLP."""

    def __init__(
        self,
        config: ModelConfig,
        layer_idx: int,
        rotary: RotaryEmbedding,
        recurrent: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.recurrent = recurrent
        self.self_attn = None
        if recurrent is None:
            self.self_attn = BubbaAttention(
                hidden_size=config.hidden_size,
                num_attention_heads=config.num_attention_heads,
                num_key_value_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
                rotary=rotary,
                layer_idx=layer_idx,
                attention_dropout=config.attention_dropout,
                window=config.attention_window,
                global_tokens=config.global_tokens,
            )
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = SwiGLU(config.hidden_size, config.intermediate_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        segment_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        mode: str = "causal",
        cache: KVCache | None = None,
        use_cache: bool = False,
        bus: LatentBus | None = None,
        bus_context: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        if self.recurrent is not None:
            if cache is not None:
                raise ValueError("hybrid recurrent layers do not support a KV cache")
            if attention_mask is not None or segment_ids is not None:
                raise ValueError("hybrid recurrent layers do not support padding masks yet")
            mixed = self.recurrent.parallel(self.input_layernorm(hidden_states))
        else:
            mixed = self.self_attn(
                self.input_layernorm(hidden_states),
                attention_mask=attention_mask,
                segment_ids=segment_ids,
                position_ids=position_ids,
                mode=mode,
                cache=cache,
                use_cache=use_cache,
            )
        hidden_states = hidden_states + mixed
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        if bus is not None:
            hidden_states = bus(hidden_states, self.layer_idx, bus_context)
        return hidden_states


class BubbaModel(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        architecture: ArchitectureSpec | None = None,
        with_sidecars: bool = True,
    ) -> None:
        super().__init__()
        self.config = config
        self.rotary = RotaryEmbedding(
            config.head_dim, config.max_position_embeddings, config.rope_theta
        )
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        hybrid = set(config.hybrid_layers)
        self.layers = nn.ModuleList(
            [
                BubbaBlock(
                    config,
                    layer_idx,
                    self.rotary,
                    recurrent=(
                        build_kernel(config.recurrent_kernel, config.hidden_size)
                        if layer_idx in hybrid
                        else None
                    ),
                )
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.source_encoder = None
        if config.encoder_decoder:
            self.source_encoder = SourceEncoder(
                hidden_size=config.hidden_size,
                num_attention_heads=config.num_attention_heads,
                num_key_value_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
                intermediate_size=config.intermediate_size,
                rotary=self.rotary,
                num_layers=config.source_encoder_layers,
                eps=config.rms_norm_eps,
            )
        self.loop_step_embedding = None
        self.loop_exit_gate = None
        if config.loop_layers and config.loop_repeats > 1:
            self.loop_step_embedding = nn.Embedding(config.loop_repeats, config.hidden_size)
            nn.init.zeros_(self.loop_step_embedding.weight)
            self.loop_exit_gate = Linear(config.hidden_size, 1)
            nn.init.zeros_(self.loop_exit_gate.weight)
        self.hnet = HNetFrontend(config.hidden_size) if config.hnet_frontend else None
        self.bus = LatentBus(config.hidden_size, config.num_hidden_layers)
        self.architecture = architecture or release_architecture()
        self.bus.architecture = self.architecture.name
        self.gradient_checkpointing = False
        self.init_weights()
        if with_sidecars:
            build_sidecars(self.bus, self.architecture, config)

    def init_weights(self) -> None:
        """Normal initialization; the bus subtree keeps its exact zeros."""

        std = self.config.initializer_range
        for name, module in self.named_modules():
            if name.split(".")[0] == "bus":
                continue
            if isinstance(module, (Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def sidecar_parameter_counts(self) -> dict[str, int]:
        return {
            sidecar.name: sum(parameter.numel() for parameter in sidecar.parameters())
            for sidecar in self.bus.sidecars
        }

    def authoritative_parameter_count(self) -> dict[str, int]:
        return count_parameters(self)

    @property
    def cache_blockers(self) -> list[str]:
        """Open families that make a KV cache incorrect (empty means supported)."""

        return self.bus.streaming_blockers()

    @property
    def cache_supported(self) -> bool:
        return not self.cache_blockers

    def forward(
        self,
        input_ids: torch.Tensor,
        segment_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        mode: str | None = None,
        cache: KVCache | None = None,
        use_cache: bool = False,
        source_ids: torch.Tensor | None = None,
        source_mask: torch.Tensor | None = None,
        return_hidden_states: bool = False,
        logits_to_keep: int | None = None,
    ) -> torch.Tensor:
        mode = self.config.attention_mode if mode is None else mode
        if mode not in VALID_MODES:
            raise ValueError(f"unknown attention mode {mode!r}")
        if input_ids.dim() != 2:
            raise ValueError("input_ids must be (batch, seq)")
        batch, seq = input_ids.shape
        if seq == 0:
            raise ValueError("input_ids must contain at least one token")
        if seq > self.config.max_position_embeddings:
            raise ContextLengthError(
                f"sequence length {seq} exceeds max_position_embeddings "
                f"{self.config.max_position_embeddings}",
                limit=self.config.max_position_embeddings,
                requested=seq,
            )
        if cache is not None:
            if self.config.hybrid_layers:
                raise KVCacheUnsupported("the hybrid layout does not support a KV cache yet")
            if self.config.loop_layers and self.config.loop_repeats > 1:
                raise KVCacheUnsupported("looped layers do not support a KV cache yet")
            if mode != "causal":
                raise KVCacheUnsupported("only causal mode can use a KV cache")
            if batch != 1:
                raise KVCacheUnsupported("the KV cache supports batch size 1")
            blockers = self.bus.streaming_blockers()
            if blockers:
                raise KVCacheUnsupported(
                    "chunked decoding would change these sidecars: "
                    f"{blockers}; close them or pass the full sequence without a cache",
                    blockers=blockers,
                )
            if position_ids is None:
                position_ids = torch.arange(
                    cache.length, cache.length + seq, device=input_ids.device
                ).unsqueeze(0)
        if source_ids is not None and self.source_encoder is None:
            raise ValueError("source_ids were given but encoder_decoder is disabled")
        source_memory = None
        if self.source_encoder is not None:
            if source_ids is None:
                raise ValueError("encoder_decoder requires source_ids")
            source_hidden = self.embed_tokens(source_ids)
            source_positions = (
                torch.arange(source_ids.shape[1], device=input_ids.device)
                .unsqueeze(0)
                .expand(source_ids.shape[0], -1)
            )
            source_memory = self.source_encoder(
                source_hidden,
                attention_mask=source_attention_mask(source_mask),
                position_ids=source_positions,
            )
        hidden_states = self.embed_tokens(input_ids)
        context = {
            "input_ids": input_ids,
            "segment_ids": segment_ids,
            "vocabulary": self.embed_tokens.weight,
            "source_memory": source_memory,
            "source_mask": source_mask,
        }

        def run_layer(layer: BubbaBlock) -> torch.Tensor:
            if self.gradient_checkpointing and self.training and cache is None:
                return torch.utils.checkpoint.checkpoint(
                    layer,
                    hidden_states,
                    attention_mask,
                    segment_ids,
                    position_ids,
                    mode,
                    None,
                    False,
                    self.bus,
                    context,
                    use_reentrant=False,
                )
            return layer(
                hidden_states,
                attention_mask=attention_mask,
                segment_ids=segment_ids,
                position_ids=position_ids,
                mode=mode,
                cache=cache,
                use_cache=use_cache,
                bus=self.bus,
                bus_context=context,
            )

        loop_layers = tuple(sorted(self.config.loop_layers))
        loop_set = set(loop_layers)
        for layer in self.layers:
            if loop_set and layer.layer_idx == loop_layers[0]:
                base = hidden_states
                for repeat in range(self.config.loop_repeats):
                    if repeat > 0:
                        step = torch.full(
                            (hidden_states.shape[0], hidden_states.shape[1]),
                            repeat,
                            device=hidden_states.device,
                            dtype=torch.long,
                        )
                        hidden_states = hidden_states + self.loop_step_embedding(step)
                    for index in loop_layers:
                        hidden_states = run_layer(self.layers[index])
                if self.config.loop_repeats > 1 and self.loop_exit_gate is not None:
                    gate = torch.sigmoid(self.loop_exit_gate(hidden_states))
                    hidden_states = base + gate * (hidden_states - base)
                continue
            if layer.layer_idx in loop_set:
                continue
            hidden_states = run_layer(layer)
        if cache is not None:
            cache.commit(seq)
        hidden_states = self.norm(hidden_states)
        if return_hidden_states:
            return hidden_states
        if logits_to_keep is not None and logits_to_keep > 0:
            hidden_states = hidden_states[:, -int(logits_to_keep) :, :]
        return F.linear(hidden_states, self.embed_tokens.weight)


def _dtype_from_name(name: str) -> torch.dtype:
    if name not in TORCH_DTYPES:
        raise ValueError(f"unsupported dtype {name!r}")
    return TORCH_DTYPES[name]


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Greedy when temperature is 0, otherwise temperature/top-k/top-p sampling."""

    if logits.dim() != 2 or logits.shape[0] != 1:
        raise ValueError("logits must be (1, vocab)")
    if temperature < 0:
        raise ValueError("temperature must be non-negative")
    logits = logits.float()
    if temperature == 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    scaled = logits / temperature
    if top_k is not None:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        k = min(int(top_k), scaled.shape[-1])
        values, indices = torch.topk(scaled, k, dim=-1)
        filtered = torch.full_like(scaled, float("-inf"))
        filtered.scatter_(1, indices, values)
        scaled = filtered
    if top_p is not None:
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        probabilities = F.softmax(sorted_logits, dim=-1)
        cumulative = probabilities.cumsum(dim=-1)
        remove = cumulative - probabilities >= top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        scaled = torch.full_like(scaled, float("-inf"))
        scaled.scatter_(1, sorted_indices, sorted_logits)
    probabilities = F.softmax(scaled, dim=-1)
    return torch.multinomial(probabilities, num_samples=1, generator=generator)


class BubbaForCausalLM(nn.Module):
    """Full language model: core decoder plus tied LM head and save/load."""

    def __init__(self, config: ModelConfig, **kwargs: Any) -> None:
        super().__init__()
        self.config = config
        self.model = BubbaModel(config, **kwargs)

    def forward(self, *args, **kwargs) -> torch.Tensor:
        return self.model(*args, **kwargs)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        source_ids: torch.Tensor | None = None,
        source_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encoder-only mode: bidirectional hidden states, never logits."""

        return self.model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            mode="bidirectional",
            source_ids=source_ids,
            source_mask=source_mask,
            return_hidden_states=True,
        )

    def encode_bytes(self, byte_ids: torch.Tensor) -> dict:
        """Run the optional H-Net byte front end; returns chunks, not token logits."""

        if self.model.hnet is None:
            raise ValueError("hnet_frontend is disabled")
        return self.model.hnet(byte_ids)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        eos_token_id: int | None = None,
        max_model_len: int | None = None,
        chunk_size: int = 2048,
        cache_quantize: str | None = None,
        generator: torch.Generator | None = None,
        mode: str = "causal",
    ) -> torch.Tensor:
        if mode != "causal":
            raise ValueError("generation is causal-only; encoder-only mode is not a decoder")
        if input_ids.dim() != 2 or input_ids.shape[0] != 1:
            raise ValueError("generate supports exactly one sequence (batch size 1)")
        limit = int(max_model_len or self.config.max_position_embeddings)
        if limit > self.config.max_position_embeddings:
            raise ContextLengthError(
                f"max_model_len {limit} exceeds the checkpoint maximum "
                f"{self.config.max_position_embeddings}",
                limit=self.config.max_position_embeddings,
                requested=limit,
            )
        prompt_length = int(input_ids.shape[1])
        if prompt_length > limit:
            raise ContextLengthError(
                f"prompt has {prompt_length} tokens, above max_model_len {limit}",
                limit=limit,
                requested=prompt_length,
            )
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        if prompt_length + max_new_tokens > limit:
            raise ContextLengthError(
                f"request needs {prompt_length + max_new_tokens} tokens "
                f"(prompt {prompt_length} + new {max_new_tokens}) but the limit is {limit}",
                limit=limit,
                requested=prompt_length + max_new_tokens,
            )
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        device = next(self.parameters()).device
        cache = KVCache(
            num_layers=self.config.num_hidden_layers,
            max_len=limit,
            kv_dim=self.config.kv_dim,
            dtype=self.model.embed_tokens.weight.dtype,
            device=device,
            quantize=cache_quantize,
        )
        logits = None
        for start in range(0, prompt_length, chunk_size):
            end = min(prompt_length, start + chunk_size)
            chunk = input_ids[:, start:end].to(device)
            position_ids = torch.arange(start, end, device=device).unsqueeze(0)
            logits = self.forward(
                chunk,
                position_ids=position_ids,
                cache=cache,
                use_cache=True,
            )
        if logits is None:
            raise RuntimeError("prefill produced no logits")
        produced: list[torch.Tensor] = []
        total = prompt_length
        for _ in range(max_new_tokens):
            next_token = sample_next_token(
                logits[:, -1, :],
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                generator=generator,
            )
            produced.append(next_token)
            if eos_token_id is not None and int(next_token.item()) == int(eos_token_id):
                break
            total += 1
            if total >= limit:
                break
            position_ids = torch.tensor([[total - 1]], device=device)
            logits = self.forward(
                next_token.to(device),
                position_ids=position_ids,
                cache=cache,
                use_cache=True,
            )
        return torch.cat(produced, dim=1)

    def save_pretrained(
        self,
        directory: str | Path,
        tokenizer=None,
        stage: str = "unspecified",
        extra_manifest: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        from safetensors.torch import save_file

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.config.save(directory / "config.json")
        generation_config = {
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
            "max_new_tokens": 2048,
            "do_sample": False,
            "temperature": 1.0,
            "top_k": 50,
            "top_p": 0.9,
        }
        write_json(directory / "generation_config.json", generation_config)
        tensors = {
            name: tensor.detach().cpu().contiguous() for name, tensor in self.state_dict().items()
        }
        save_file(tensors, str(directory / "model.safetensors"))
        files = ["config.json", "generation_config.json", "model.safetensors"]
        if tokenizer is not None:
            tokenizer.save(directory)
            files.extend(["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"])
        manifest: dict[str, Any] = {
            "model": self.config.name,
            "model_type": self.config.model_type,
            "parameters": self.parameter_count(),
            "max_position_embeddings": self.config.max_position_embeddings,
            "stage": stage,
            "created_at": now_iso(),
            "config_sha256": sha256_file(directory / "config.json"),
            "files": {
                name: sha256_file(directory / name) for name in files if (directory / name).exists()
            },
            "bus": self.model.bus.state(),
            "closed_gate": bool(self.model.bus.closed),
        }
        if tokenizer is not None:
            manifest["tokenizer_sha256"] = tokenizer.hash()
        if extra_manifest:
            manifest.update(extra_manifest)
        write_json(directory / "manifest.json", manifest)
        return manifest

    @classmethod
    def from_pretrained(
        cls,
        directory: str | Path,
        device: str | torch.device = "cpu",
        dtype: str | None = None,
        **kwargs: Any,
    ) -> BubbaForCausalLM:
        from safetensors.torch import load_file

        directory = Path(directory)
        config = ModelConfig.load(directory / "config.json")
        model = cls(config, **kwargs)
        state = load_file(str(directory / "model.safetensors"))
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"checkpoint does not match the model: missing={missing[:5]}, "
                f"unexpected={unexpected[:5]}"
            )
        model.to(device)
        if dtype is not None:
            model.to(_dtype_from_name(dtype))
        model.eval()
        return model

    def load_manifest(self, directory: str | Path) -> dict[str, Any] | None:
        data = read_json(Path(directory) / "manifest.json")
        return data if isinstance(data, dict) else None
