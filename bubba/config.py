"""Model geometry, parameter arithmetic and project paths.

The release model is the blueprint geometry with 36 layers instead of 28:
hidden 1536, 12 query heads x 128, 2 KV heads x 128, MLP 8960, vocab 65,536,
tied embeddings, 256K positions. That is 1.785B parameters, not 1.41B.

The development model keeps the blueprint's dev row as written. That row is
arithmetically ~154M (12 x 768 with a 3072 MLP), so it is named honestly.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .util import ensure_dir, human_bytes

BYTES_PER_PARAM = {"float32": 4, "bfloat16": 2, "float16": 2, "int8": 1, "q4": 0.5}


@dataclass
class ModelConfig:
    """A decoder-only Bubba core configuration (own architecture, no vendor code)."""

    model_type: str = "bubba_core"
    name: str = "Bubba-Core"
    hidden_size: int = 1536
    intermediate_size: int = 8960
    num_hidden_layers: int = 36
    num_attention_heads: int = 12
    num_key_value_heads: int = 2
    head_dim: int = 128
    vocab_size: int = 65536
    max_position_embeddings: int = 262144
    rope_theta: float = 1_000_000.0
    rope_scaling: dict[str, Any] | None = None
    rms_norm_eps: float = 1e-6
    hidden_act: str = "silu"
    tie_word_embeddings: bool = True
    attention_dropout: float = 0.0
    initializer_range: float = 0.02
    dtype: str = "bfloat16"
    kv_cache_dtype: str = "auto"
    attention_mode: str = "causal"
    attention_window: int = 4096
    global_tokens: int = 64
    hybrid_layers: tuple[int, ...] = ()
    recurrent_kernel: str = "gdn"
    loop_layers: tuple[int, ...] = ()
    loop_repeats: int = 1
    encoder_decoder: bool = False
    source_encoder_layers: int = 2
    hnet_frontend: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "hybrid_layers", tuple(int(x) for x in self.hybrid_layers))
        object.__setattr__(self, "loop_layers", tuple(int(x) for x in self.loop_layers))
        self.validate()

    # -- geometry -----------------------------------------------------------

    def validate(self) -> None:
        if self.model_type != "bubba_core":
            raise ValueError(f"unsupported model_type {self.model_type!r}")
        integer_fields = (
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "vocab_size",
            "max_position_embeddings",
        )
        for field_name in integer_fields:
            value = getattr(self, field_name)
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{field_name} must be a positive int, got {value!r}")
        if self.num_attention_heads * self.head_dim != self.hidden_size:
            raise ValueError(
                "num_attention_heads * head_dim must equal hidden_size "
                f"({self.num_attention_heads} * {self.head_dim} != {self.hidden_size})"
            )
        if self.num_key_value_heads > self.num_attention_heads:
            raise ValueError("num_key_value_heads cannot exceed num_attention_heads")
        if self.hidden_size % 2:
            raise ValueError("head_dim must be even for rotary embeddings")
        if not self.tie_word_embeddings:
            raise ValueError("Bubba cores tie the input and output embedding")
        if self.rope_theta <= 0:
            raise ValueError("rope_theta must be positive")
        if self.dtype not in BYTES_PER_PARAM:
            raise ValueError(f"unsupported dtype {self.dtype!r}")
        if self.attention_mode not in {"causal", "bidirectional", "sparse", "ring"}:
            raise ValueError(f"unsupported attention_mode {self.attention_mode!r}")
        if self.attention_window <= 0:
            raise ValueError("attention_window must be positive")
        if self.global_tokens < 0:
            raise ValueError("global_tokens must be non-negative")
        if len(set(self.hybrid_layers)) != len(self.hybrid_layers):
            raise ValueError("hybrid_layers must be unique")
        if any(not 0 <= layer < self.num_hidden_layers for layer in self.hybrid_layers):
            raise ValueError("hybrid layer is outside the model depth")
        if len(set(self.loop_layers)) != len(self.loop_layers):
            raise ValueError("loop_layers must be unique")
        if any(not 0 <= layer < self.num_hidden_layers for layer in self.loop_layers):
            raise ValueError("loop layer is outside the model depth")
        if self.loop_repeats < 1:
            raise ValueError("loop_repeats must be >= 1")
        if self.source_encoder_layers < 1:
            raise ValueError("source_encoder_layers must be >= 1")
        if self.recurrent_kernel not in {"gdn", "mamba3", "rwkv7", "retnet", "lstm"}:
            raise ValueError(f"unknown recurrent_kernel {self.recurrent_kernel!r}")

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def q_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    # -- arithmetic ---------------------------------------------------------

    def layer_param_count(self) -> int:
        attn = self.hidden_size * self.q_dim + 2 * self.hidden_size * self.kv_dim
        attn += self.q_dim * self.hidden_size
        mlp = 3 * self.hidden_size * self.intermediate_size
        return attn + mlp

    def embedding_param_count(self) -> int:
        count = self.vocab_size * self.hidden_size
        return count if self.tie_word_embeddings else 2 * count

    def norm_param_count(self) -> int:
        """Every RMSNorm weight, including the final norm: these are real parameters."""

        return self.num_hidden_layers * 2 * self.hidden_size + self.hidden_size

    def param_count(self) -> int:
        return (
            self.embedding_param_count()
            + self.num_hidden_layers * self.layer_param_count()
            + self.norm_param_count()
        )

    def weight_bytes(self, dtype: str | None = None) -> int:
        dtype = dtype or self.dtype
        return int(self.param_count() * BYTES_PER_PARAM[dtype])

    def kv_bytes_per_token(self, dtype_bytes: int = 2) -> int:
        """Bytes of KV cache per token: K and V for every layer."""

        return 2 * self.kv_dim * self.num_hidden_layers * dtype_bytes

    def kv_bytes_at(self, context: int, dtype_bytes: int = 2) -> int:
        if context > self.max_position_embeddings:
            raise ValueError(
                f"context {context} exceeds max_position_embeddings {self.max_position_embeddings}"
            )
        return self.kv_bytes_per_token(dtype_bytes) * context

    def summary(self) -> dict[str, Any]:
        kv_bf16 = self.kv_bytes_per_token(2)
        kv_fp8 = self.kv_bytes_per_token(1)
        return {
            "name": self.name,
            "parameters": self.param_count(),
            "weights_bf16": human_bytes(self.weight_bytes("bfloat16")),
            "weights_4bit": human_bytes(self.weight_bytes("q4")),
            "kv_per_token_bf16": human_bytes(kv_bf16),
            "kv_per_token_fp8": human_bytes(kv_fp8),
            "kv_at_256k_bf16": human_bytes(kv_bf16 * self.max_position_embeddings),
            "kv_at_256k_fp8": human_bytes(kv_fp8 * self.max_position_embeddings),
        }

    # -- serialization ------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        allowed = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**data)

    def save(self, path: str | os.PathLike[str]) -> None:
        from .util import write_json

        write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> ModelConfig:
        from .util import read_json

        data = read_json(path)
        if not isinstance(data, dict):
            raise ValueError(f"{path} does not contain a model config")
        return cls.from_dict(data)


def _load_config(name: str, default: ModelConfig, configs_dir: Path | None = None) -> ModelConfig:
    """Load ``configs/<name>.json`` so the JSON is the source of truth (R-11).

    The built-in default is used only when the file is missing or invalid, so a
    JSON edit changes the constant on the next import instead of doing nothing.
    """

    base = configs_dir or Path(__file__).resolve().parent.parent / "configs"
    path = base / f"{name}.json"
    if not path.is_file():
        return default
    try:
        return ModelConfig.load(path)
    except (OSError, ValueError, KeyError, TypeError):
        return default


CORE_154M = _load_config(
    "core-154m",
    ModelConfig(
        name="Bubba-Core-154M",
        hidden_size=768,
        intermediate_size=3072,
        num_hidden_layers=12,
        num_attention_heads=12,
        num_key_value_heads=4,
        head_dim=64,
        vocab_size=65536,
        max_position_embeddings=262144,
    ),
)

CORE_1_785B = _load_config(
    "core-1.785b",
    ModelConfig(
        name="Bubba-Core-1.785B",
        hidden_size=1536,
        intermediate_size=8960,
        num_hidden_layers=36,
        num_attention_heads=12,
        num_key_value_heads=2,
        head_dim=128,
        vocab_size=65536,
        max_position_embeddings=262144,
    ),
)

LONG_256K = _load_config(
    "long-256k",
    ModelConfig(
        name="Bubba-Core-1.785B-256K",
        hidden_size=1536,
        intermediate_size=8960,
        num_hidden_layers=36,
        num_attention_heads=12,
        num_key_value_heads=2,
        head_dim=128,
        vocab_size=65536,
        max_position_embeddings=262144,
        rope_theta=1_000_000.0,
    ),
)

CONFIGS: dict[str, ModelConfig] = {
    "core-154m": CORE_154M,
    "core-1.785b": CORE_1_785B,
    "long-256k": LONG_256K,
}
DEFAULT_MODEL = CORE_1_785B


@dataclass(frozen=True)
class ProjectPaths:
    """Every project directory lives under one root, normally ``<repo-root>``."""

    root: Path
    store: Path
    raw: Path
    tokenized: Path
    data: Path
    manifests: Path
    checkpoints: Path
    reports: Path
    docs: Path
    vault: Path
    inbox: Path
    cache: Path

    @classmethod
    def from_env(cls, root: str | os.PathLike[str] | None = None) -> ProjectPaths:
        base = Path(root or os.environ.get("BUBBA_ROOT") or Path(__file__).resolve().parent.parent)
        base = base.resolve()
        return cls(
            root=base,
            store=base / "store",
            raw=base / "data" / "raw",
            tokenized=base / "data" / "tokenized",
            data=base / "data",
            manifests=base / "data" / "manifests",
            checkpoints=base / "checkpoints",
            reports=base / "reports",
            docs=base / "docs",
            vault=base / "vault",
            inbox=base / "inbox",
            cache=base / ".cache",
        )

    def ensure(self) -> None:
        for value in asdict(self).values():
            ensure_dir(value)


def resolve_config(name: str) -> ModelConfig:
    """Look up a named config, or load it from ``configs/<name>.json``."""

    if name in CONFIGS:
        return CONFIGS[name]
    root = ProjectPaths.from_env().root
    candidate = root / "configs" / f"{name}.json"
    if candidate.exists():
        return ModelConfig.load(candidate)
    raise KeyError(f"unknown model config {name!r}; known: {sorted(CONFIGS)}")
