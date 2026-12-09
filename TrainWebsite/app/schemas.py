"""Pydantic request bodies. The trainer receives the same keys on disk."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .config import DEFAULT_SEQ_LEN


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str = Field(default="", max_length=120)
    model: str = Field(min_length=1, max_length=120)
    dataset_id: str = Field(min_length=1, max_length=160)
    seq_len: int = Field(default=DEFAULT_SEQ_LEN, ge=128, le=8192)
    batch_size: int = Field(default=1, ge=1, le=8)
    grad_accum: int = Field(default=8, ge=1, le=512)
    max_steps: int = Field(default=100, ge=0, le=10_000_000)
    epochs: float = Field(default=1.0, ge=0.0, le=1000.0)
    lr: float = Field(default=2e-4, gt=0.0, le=1.0)
    weight_decay: float = Field(default=0.01, ge=0.0, le=1.0)
    warmup_steps: int = Field(default=5, ge=0, le=100_000)
    lr_scheduler: Literal["linear", "cosine", "constant"] = "linear"
    lora_r: int = Field(default=16, ge=1, le=256)
    lora_alpha: int = Field(default=32, ge=1, le=1024)
    lora_dropout: float = Field(default=0.05, ge=0.0, le=0.9)
    max_grad_norm: float = Field(default=1.0, ge=0.0, le=100.0)
    eval_steps: int = Field(default=25, ge=0, le=100_000)
    save_steps: int = Field(default=25, ge=0, le=100_000)
    seed: int = Field(default=3407, ge=0, le=2**31 - 1)
    load_in_4bit: bool = True
    gradient_checkpointing: bool = True
    packing: bool = True
    # full = every sidecar (slow at long context), fast = skip the two
    # per-token sequential sidecars (liquid/recurrent), core = dense core only.
    train_mode: Literal["full", "fast", "core"] = "fast"
    resume_from: str | None = Field(default=None, max_length=300)

    @model_validator(mode="after")
    def _needs_a_stop_condition(self) -> RunConfig:
        if self.max_steps == 0 and self.epochs <= 0:
            raise ValueError("set max_steps or epochs")
        return self


class DatasetDownload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    repo: str = Field(min_length=3, max_length=200)
    config: str | None = Field(default=None, max_length=120)
    split: str = Field(default="train", min_length=1, max_length=120)
    rows: int | None = Field(default=None, ge=1, le=500_000_000)
    text_field: str | None = Field(default=None, max_length=120)
    format: Literal["auto", "text", "chat"] = "auto"
    name: str | None = Field(default="", max_length=120)
    full: bool = False

    @model_validator(mode="after")
    def _rows_for_mode(self) -> DatasetDownload:
        if self.full:
            self.rows = None
        elif self.rows is None:
            self.rows = 100_000
        return self


class DatasetPreview(BaseModel):
    repo: str = Field(min_length=3, max_length=200)
    config: str | None = Field(default=None, max_length=120)
    split: str = Field(default="train", min_length=1, max_length=120)
    rows: int = Field(default=8, ge=1, le=50)
    text_field: str | None = Field(default=None, max_length=120)
    format: Literal["auto", "text", "chat"] = "auto"


class DownloadAll(BaseModel):
    mode: Literal["full", "slice"] = "slice"
    rows: int | None = Field(default=100_000, ge=1, le=500_000_000)


class ExportRequest(BaseModel):
    kind: Literal["merged", "gguf"] = "merged"
    # If llama-quantize is not built, export.py honestly falls back to BF16 and
    # records the requested quant in the manifest.
    quant: Literal["q4_k_m", "q5_k_m", "q8_0", "bf16"] = "q4_k_m"
    checkpoint: str | None = Field(default=None, max_length=300)
    overwrite: bool = True


class JSpaceCapture(BaseModel):
    """One J-Space capture. The caps here stop a bad request before a job starts.

    ``trainer/internals.py`` applies the same caps again, because it is the
    process that owns the model and memory.
    """

    model_config = ConfigDict(extra="ignore")

    model: str = Field(min_length=1, max_length=120)
    prompt: str = Field(min_length=1, max_length=20_000)
    layers: list[int] | None = Field(default=None, max_length=12)
    positions: list[int] | None = Field(default=None, max_length=32)
    top_k: int = Field(default=5, ge=1, le=20)
    target_token: int | None = Field(default=None, ge=0)
    jacobian_layer: int | None = Field(default=None, ge=0)
    # False turns steering off; an object sets layer, scale, seed and direction.
    steer: dict[str, Any] | bool | None = None

    @model_validator(mode="after")
    def _sane_lists(self) -> JSpaceCapture:
        # A position may be negative (``-1`` is the last token, which is the
        # default); a layer number may not.
        if self.layers and any(int(value) < 0 for value in self.layers):
            raise ValueError("layers must be zero or greater")
        for name, values in (("layers", self.layers), ("positions", self.positions)):
            if values and len(set(values)) != len(values):
                raise ValueError(f"{name} must not repeat a value")
        if (
            self.steer is not None
            and not isinstance(self.steer, bool)
            and not isinstance(self.steer, dict)
        ):
            raise ValueError("steer must be an object or a boolean")
        return self


class RagTrace(BaseModel):
    """One traced retrieval. The caps stop a bad request before any work runs.

    ``deep`` needs a reason of at least 12 characters; the pack builder enforces
    that and the route turns its refusal into a 400.
    """

    model_config = ConfigDict(extra="ignore")

    query: str = Field(min_length=1, max_length=2000)
    # The budget names are the retriever's own (bubba/budgets.py).
    budget: Literal["cheap", "standard", "deep"] = "standard"
    max_tokens: int | None = Field(default=None, ge=256, le=262144)
    reason: str | None = Field(default=None, max_length=200)
    limit: int | None = Field(default=None, ge=1, le=120)
