"""The interchangeable recurrent-slot registry."""

from __future__ import annotations

from .base import LinearRecurrentCore
from .gdn import GatedDeltaNetCore
from .lstm import LSTMCore
from .mamba3 import Mamba3Core
from .retnet import RetNetCore
from .rwkv7 import RWKV7Core

KERNELS: dict[str, type[LinearRecurrentCore]] = {
    "lstm": LSTMCore,
    "gdn": GatedDeltaNetCore,
    "mamba3": Mamba3Core,
    "rwkv7": RWKV7Core,
    "retnet": RetNetCore,
}

RELEASE_CANDIDATES = ("gdn", "mamba3", "rwkv7", "retnet")


def build_kernel(name: str, hidden_size: int, num_heads: int = 4) -> LinearRecurrentCore:
    if name not in KERNELS:
        raise KeyError(f"unknown recurrent kernel {name!r}; known: {sorted(KERNELS)}")
    return KERNELS[name](hidden_size, num_heads=num_heads)
