"""Inference-only serving for an exported Bubba checkpoint.

The server never trains, never calls an optimizer and never writes to the
checkpoint directory. It wraps ``AutoModelForCausalLM`` (or any injected
backend) behind a small stdlib HTTP API.
"""

from .backend import GenerationResult, ServingBackend, TransformersBackend
from .server import ServingConfig, create_server

__all__ = [
    "GenerationResult",
    "ServingBackend",
    "ServingConfig",
    "TransformersBackend",
    "create_server",
]
