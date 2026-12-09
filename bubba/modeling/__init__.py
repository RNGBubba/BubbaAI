"""The Bubba clean-room decoder and its gated family bus."""

from .bus import DEFAULT_ATTACH_LAYERS, LatentBus, Sidecar
from .core import BubbaBlock, BubbaForCausalLM, BubbaModel, sample_next_token
from .errors import ContextLengthError
from .kv import KVCache
from .layers import RMSNorm, RotaryEmbedding, SwiGLU

__all__ = [
    "BubbaBlock",
    "BubbaForCausalLM",
    "BubbaModel",
    "ContextLengthError",
    "DEFAULT_ATTACH_LAYERS",
    "KVCache",
    "LatentBus",
    "RMSNorm",
    "RotaryEmbedding",
    "Sidecar",
    "SwiGLU",
    "sample_next_token",
]
