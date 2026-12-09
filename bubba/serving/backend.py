"""Backend protocol and a plain-Transformers inference implementation.

The HTTP layer only knows this protocol, which keeps tests fast and makes the
serving layer usable with a fake, a future vLLM wrapper, or the exported
Bubba checkpoint. No backend method updates weights or saves files.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


class ExportHashError(ValueError):
    """The export's weights do not match the hash in its own manifest."""


@dataclass(frozen=True)
class GenerationResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    prefill_ms: float
    decode_ms: float
    peak_memory_bytes: int | None = None
    finish_reason: str = "length"


def _sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_export_hashes(path: str | Path) -> str | None:
    """Check ``model.safetensors`` against the hash in ``manifest.json``.

    Returns the verified hash, or ``None`` when the folder has no manifest (an
    older development export). A mismatch raises :class:`ExportHashError`: the
    folder is loaded with ``trust_remote_code=True``, so a replaced weight file
    or a replaced ``modeling_bubba.py`` must not be trusted silently.
    """

    folder = Path(path)
    manifest_path = folder / "manifest.json"
    weights = folder / "model.safetensors"
    if not manifest_path.is_file():
        warnings.warn(
            f"{folder.name} has no manifest.json; the weight hash cannot be verified",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExportHashError(f"cannot read {manifest_path}: {exc}") from exc
    files = manifest.get("files") if isinstance(manifest, dict) else None
    expected = files.get("model.safetensors") if isinstance(files, dict) else None
    if not isinstance(expected, str) or not expected:
        warnings.warn(
            f"{manifest_path} has no model.safetensors hash; the weight hash cannot be verified",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    if not weights.is_file():
        raise ExportHashError(f"{weights} is missing but the manifest lists a hash")
    actual = _sha256_file(weights)
    if actual != expected:
        raise ExportHashError(
            "model.safetensors does not match manifest.json "
            f"(expected {expected[:12]}…, got {actual[:12]}…); refusing to load code from this folder"
        )
    return actual


class ServingBackend(Protocol):
    model_id: str
    max_model_len: int

    def count_tokens(self, text: str) -> int: ...

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | None = None,
    ) -> GenerationResult: ...


class TransformersBackend:
    """Load an exported folder with ``AutoModelForCausalLM``.

    The export has no KV cache; decoding recomputes the prefix each step. That
    is slower than a cached serving engine but keeps the exact checkpoint
    contract. The prefill and decode timings are therefore measured separately
    and honestly labelled.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str | None = None,
        dtype: str = "bfloat16",
        max_model_len: int | None = None,
        verify_weights: bool = True,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.path = Path(model_path).resolve()
        self.model_id = self.path.name
        # The folder is loaded with trust_remote_code=True, so its own manifest
        # is the only thing that can prove the weights were not replaced.
        self.weights_sha256 = verify_export_hashes(self.path) if verify_weights else None
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.path), trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            str(self.path),
            trust_remote_code=True,
            torch_dtype=getattr(torch, dtype) if dtype else None,
            low_cpu_mem_usage=True,
        )
        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(resolved_device)
        self.model.to(self.device)
        self.model.eval()
        config_len = int(getattr(self.model.config, "max_position_embeddings", 0) or 0)
        requested = int(max_model_len or config_len or 262144)
        # The checkpoint limit is a hard ceiling: a larger --max-model-len must
        # not advertise a window the weights cannot hold.
        self.max_model_len = min(requested, config_len) if config_len else requested
        self.model_max_len = self.max_model_len
        self.model_path = str(self.path)
        self.dtype = dtype

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def _sample(self, logits, temperature: float, top_p: float):
        torch = self._torch
        if temperature <= 0:
            return int(torch.argmax(logits).item())
        filtered = logits.float() / float(temperature)
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(filtered, descending=True)
            probabilities = torch.softmax(sorted_logits, dim=-1)
            cumulative = torch.cumsum(probabilities, dim=-1)
            keep = cumulative <= float(top_p)
            keep[..., 0] = True
            filtered = torch.full_like(filtered, float("-inf"))
            filtered[sorted_indices[keep]] = sorted_logits[keep]
        probabilities = torch.softmax(filtered, dim=-1)
        return int(torch.multinomial(probabilities, num_samples=1).item())

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | None = None,
    ) -> GenerationResult:
        import time

        torch = self._torch
        encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = encoded["input_ids"].to(self.device)
        prompt_tokens = int(input_ids.shape[1])
        if prompt_tokens > self.max_model_len:
            raise ValueError(f"prompt has {prompt_tokens} tokens, limit is {self.max_model_len}")
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if prompt_tokens + max_tokens > self.max_model_len:
            raise ValueError(f"prompt plus max_tokens exceeds the {self.max_model_len}-token limit")
        generated: list[int] = []
        finish_reason = "length"
        stop_hit: str | None = None
        prefill_ms = 0.0
        decode_ms = 0.0
        on_cuda = self.device.type == "cuda"
        if on_cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        with torch.no_grad():
            started = time.perf_counter()
            output = self.model(input_ids=input_ids)
            prefill_ms = (time.perf_counter() - started) * 1000.0
            logits = output.logits[:, -1, :]
            for _ in range(int(max_tokens)):
                token = self._sample(logits[0], temperature, top_p)
                generated.append(token)
                if token == int(getattr(self.tokenizer, "eos_token_id", -1) or -1):
                    finish_reason = "stop"
                    break
                if stop:
                    # Role and turn-end markers are special tokens, so the scan
                    # must keep them: skipping them would hide the stop string.
                    so_far = self.tokenizer.decode(generated, skip_special_tokens=False)
                    stop_hit = next((s for s in stop if s and s in so_far), None)
                    if stop_hit is not None:
                        finish_reason = "stop"
                        break
                if len(generated) >= int(max_tokens):
                    break
                next_ids = torch.cat(
                    [input_ids, torch.tensor([[token]], device=self.device, dtype=input_ids.dtype)],
                    dim=1,
                )
                started = time.perf_counter()
                output = self.model(input_ids=next_ids)
                decode_ms += (time.perf_counter() - started) * 1000.0
                input_ids = next_ids
                logits = output.logits[:, -1, :]
        peak = None
        if on_cuda:
            peak = int(torch.cuda.max_memory_allocated(self.device))
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        if stop_hit:
            text = text.split(stop_hit, 1)[0]
        return GenerationResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=len(generated),
            prefill_ms=round(prefill_ms, 3),
            decode_ms=round(decode_ms, 3),
            peak_memory_bytes=peak,
            finish_reason=finish_reason,
        )
