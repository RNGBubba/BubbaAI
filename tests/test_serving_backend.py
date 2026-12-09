"""The real serving backend, not a fake (audit T-22).

It loads the 154M development export on the CPU and generates two tokens
through ``TransformersBackend.generate``, which is the code path the HTTP
server uses. The 1.785B exports are not used: they need more memory than the
test machine has.
"""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from bubba.serving.backend import TransformersBackend  # noqa: E402

EXPORT = Path(__file__).resolve().parents[1] / "exports" / "bubba-154m-hf"


@pytest.mark.slow
def test_real_backend_generates_from_the_154m_export() -> None:
    if not (EXPORT / "model.safetensors").is_file():
        pytest.skip("the 154M development export is not present")

    backend = TransformersBackend(
        EXPORT,
        device="cpu",
        dtype="float32",
        max_model_len=64,
        verify_weights=False,
    )
    try:
        assert backend.max_model_len <= 64
        result = backend.generate("Hello", max_tokens=2, temperature=0.0)
    finally:
        del backend

    assert result.prompt_tokens >= 1
    assert 1 <= result.completion_tokens <= 2
    assert result.finish_reason in {"stop", "length"}
    assert result.prefill_ms >= 0.0
    assert isinstance(result.text, str)


@pytest.mark.slow
def test_real_backend_refuses_a_prompt_over_its_limit() -> None:
    if not (EXPORT / "model.safetensors").is_file():
        pytest.skip("the 154M development export is not present")

    backend = TransformersBackend(
        EXPORT,
        device="cpu",
        dtype="float32",
        max_model_len=8,
        verify_weights=False,
    )
    try:
        with pytest.raises(ValueError, match="limit"):
            backend.generate("word " * 64, max_tokens=2, temperature=0.0)
    finally:
        del backend
