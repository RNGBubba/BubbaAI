"""A paged KV cache for decoding and chunked prefill.

Pages of ``page_size`` tokens are appended lazily, so a short prompt never pays
for a 256K allocation. One sequence per cache, batch size 1: that is the serving
contract, and it is enforced instead of quietly mixed up.

``fp8`` mode stores K/V in ``float8_e4m3fn`` and converts to the compute dtype
on read. That conversion is a measured cost, documented as a mode, never a
silent replacement for bf16.
"""

from __future__ import annotations

import torch

STORE_DTYPES = {
    None: None,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp8": torch.float8_e4m3fn,
}


class KVCache:
    def __init__(
        self,
        num_layers: int,
        max_len: int,
        kv_dim: int,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
        page_size: int = 256,
        quantize: str | None = None,
    ) -> None:
        if num_layers <= 0 or max_len <= 0 or kv_dim <= 0:
            raise ValueError("num_layers, max_len and kv_dim must be positive")
        if page_size <= 0:
            raise ValueError("page_size must be positive")
        if quantize not in STORE_DTYPES:
            raise ValueError(f"unsupported quantize mode {quantize!r}")
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        if quantize == "fp8" and self.device.type != "cuda":
            raise ValueError("fp8 KV cache needs a CUDA device in this torch build")
        self.num_layers = int(num_layers)
        self.max_len = int(max_len)
        self.kv_dim = int(kv_dim)
        self.dtype = dtype
        self.page_size = int(page_size)
        self.quantize = quantize
        self._store_dtype = STORE_DTYPES[quantize] or dtype
        self._keys: list[list[torch.Tensor]] = [[] for _ in range(self.num_layers)]
        self._values: list[list[torch.Tensor]] = [[] for _ in range(self.num_layers)]
        self.length = 0
        self._pending = 0

    def __len__(self) -> int:
        return self.length

    def _new_page(self) -> torch.Tensor:
        return torch.zeros(
            1, self.page_size, self.kv_dim, dtype=self._store_dtype, device=self.device
        )

    def append(self, layer: int, key: torch.Tensor, value: torch.Tensor) -> None:
        """Write this step's keys/values for one layer at ``self.length``."""

        if not 0 <= layer < self.num_layers:
            raise IndexError(f"layer {layer} out of range")
        if key.shape[0] != 1 or value.shape[0] != 1:
            raise ValueError("KVCache supports exactly one sequence")
        steps = int(key.shape[1])
        if steps != int(value.shape[1]):
            raise ValueError("key and value must have the same sequence length")
        if steps == 0:
            return
        if self.length + steps > self.max_len:
            from .errors import ContextLengthError

            raise ContextLengthError(
                f"KV cache would hold {self.length + steps} tokens, above {self.max_len}",
                limit=self.max_len,
                requested=self.length + steps,
            )
        if self._pending not in (0, steps):
            raise RuntimeError("every layer in a step must append the same token count")
        self._pending = steps
        flat_key = key.reshape(1, steps, self.kv_dim)
        flat_value = value.reshape(1, steps, self.kv_dim)
        offset = 0
        while offset < steps:
            page_index = (self.length + offset) // self.page_size
            slot = (self.length + offset) % self.page_size
            take = min(steps - offset, self.page_size - slot)
            if page_index == len(self._keys[layer]):
                self._keys[layer].append(self._new_page())
                self._values[layer].append(self._new_page())
            elif page_index > len(self._keys[layer]):
                raise RuntimeError("KV page table is not contiguous")
            self._keys[layer][page_index][:, slot : slot + take] = flat_key[
                :, offset : offset + take
            ].to(self._store_dtype, non_blocking=True)
            self._values[layer][page_index][:, slot : slot + take] = flat_value[
                :, offset : offset + take
            ].to(self._store_dtype, non_blocking=True)
            offset += take

    def commit(self, steps: int) -> None:
        """Make this step's tokens readable after every layer has appended."""

        if steps != self._pending:
            raise RuntimeError(
                f"commit({steps}) does not match appended {self._pending}; every layer "
                "must append before commit"
            )
        self.length += steps
        self._pending = 0

    def read(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 <= layer < self.num_layers:
            raise IndexError(f"layer {layer} out of range")
        pages = self._keys[layer]
        if not pages:
            raise ValueError("KV cache is empty")
        key = torch.cat(pages, dim=1) if len(pages) > 1 else pages[0]
        value_pages = self._values[layer]
        value = torch.cat(value_pages, dim=1) if len(value_pages) > 1 else value_pages[0]
        total = self.length + self._pending
        key = key[:, :total]
        value = value[:, :total]
        if self._store_dtype is not self.dtype:
            key = key.to(self.dtype)
            value = value.to(self.dtype)
        return key, value

    def reset(self) -> None:
        self._keys = [[] for _ in range(self.num_layers)]
        self._values = [[] for _ in range(self.num_layers)]
        self.length = 0
        self._pending = 0

    def bytes_allocated(self) -> int:
        page_bytes = self.page_size * self.kv_dim * self._store_dtype.itemsize
        return (
            sum(len(pages) for pages in self._keys) * page_bytes
            + sum(len(pages) for pages in self._values) * page_bytes
        )
