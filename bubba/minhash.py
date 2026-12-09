"""Deterministic MinHash + LSH for near-duplicate detection.

Used twice with the same semantics: the corpus pipeline deduplicates documents,
and the memory store finds near-duplicate records. Hashing is
``blake2b``-based so a signature computed in one process compares with a
signature computed in another one after a restart.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Sequence

PRIME = (1 << 61) - 1
_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)


def word_tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def shingles(tokens: Sequence[str], k: int = 5) -> list[str]:
    if k < 1:
        raise ValueError("k must be >= 1")
    if not tokens:
        return []
    if len(tokens) < k:
        return ["\x1f".join(tokens)]
    return [" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)]


def _hash64(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little")


class MinHash:
    """MinHash signatures with ``num_hashes`` permutations of the shingle set."""

    def __init__(self, num_hashes: int = 64, shingle_size: int = 5, seed: int = 7) -> None:
        if not 8 <= num_hashes <= 256:
            raise ValueError("num_hashes must be between 8 and 256")
        self.num_hashes = num_hashes
        self.shingle_size = shingle_size
        self.seed = seed
        self._a: list[int] = []
        self._b: list[int] = []
        for index in range(num_hashes):
            raw = hashlib.blake2b(f"{seed}:{index}".encode(), digest_size=16).digest()
            a = int.from_bytes(raw[:8], "little") % PRIME
            b = int.from_bytes(raw[8:], "little") % PRIME
            self._a.append(a or 1)
            self._b.append(b)

    def signature(self, text: str) -> tuple[int, ...]:
        return self.signature_from_tokens(word_tokens(text))

    def signature_from_tokens(self, tokens: Sequence[str]) -> tuple[int, ...]:
        hashed = {_hash64(shingle) for shingle in shingles(tokens, self.shingle_size)}
        if not hashed:
            return tuple([PRIME] * self.num_hashes)
        return tuple(
            min((a * h + b) % PRIME for h in hashed) for a, b in zip(self._a, self._b, strict=False)
        )

    @staticmethod
    def estimate_jaccard(left: Sequence[int], right: Sequence[int]) -> float:
        if len(left) != len(right):
            raise ValueError("signatures must have the same length")
        if not left:
            return 0.0
        return sum(1 for x, y in zip(left, right, strict=False) if x == y) / float(len(left))

    def band_keys(self, signature: Sequence[int], bands: int = 16) -> list[int]:
        if bands < 1 or bands > len(signature):
            raise ValueError("bands must be between 1 and the signature length")
        rows = len(signature) // bands
        keys = []
        for band in range(bands):
            chunk = signature[band * rows : (band + 1) * rows]
            keys.append(_hash64(",".join(str(x) for x in chunk)))
        return keys


class NearDuplicateIndex:
    """An LSH band index for near-duplicate *candidates* (verify with Jaccard)."""

    def __init__(self, minhash: MinHash | None = None, bands: int = 16) -> None:
        self.minhash = minhash or MinHash()
        if self.minhash.num_hashes % bands:
            raise ValueError("bands must divide minhash.num_hashes")
        self.bands = bands
        self._buckets: dict[int, list[str]] = {}
        self._signatures: dict[str, tuple[int, ...]] = {}

    def add(self, key: str, text: str) -> tuple[int, ...]:
        signature = self.minhash.signature(text)
        self._signatures[key] = signature
        for band_key in self.minhash.band_keys(signature, self.bands):
            self._buckets.setdefault(band_key, []).append(key)
        return signature

    def candidates(self, text: str) -> list[str]:
        signature = self.minhash.signature(text)
        seen: dict[str, None] = {}
        for band_key in self.minhash.band_keys(signature, self.bands):
            for key in self._buckets.get(band_key, ()):
                seen.setdefault(key, None)
        return list(seen)

    def duplicates(self, text: str, threshold: float = 0.85) -> list[tuple[str, float]]:
        signature = self.minhash.signature(text)
        found: list[tuple[str, float]] = []
        for key in self.candidates(text):
            other = self._signatures.get(key)
            if other is None:
                continue
            similarity = self.minhash.estimate_jaccard(signature, other)
            if similarity >= threshold:
                found.append((key, similarity))
        found.sort(key=lambda item: item[1], reverse=True)
        return found

    def __len__(self) -> int:
        return len(self._signatures)


def jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    """Exact Jaccard similarity of two token sets (small inputs, tests)."""

    a, b = set(left), set(right)
    if not a and not b:
        return 1.0
    return len(a & b) / float(len(a | b))


def duplicate_documents(
    documents: Iterable[tuple[str, str]],
    threshold: float = 0.85,
    bands: int = 16,
) -> tuple[list[str], dict[str, str]]:
    """Return ``(kept_keys, duplicate_to_canonical)`` for ``(key, text)`` pairs."""

    index = NearDuplicateIndex(bands=bands)
    kept: list[str] = []
    duplicates: dict[str, str] = {}
    for key, text in documents:
        matches = index.duplicates(text, threshold=threshold)
        if matches:
            duplicates[key] = matches[0][0]
            continue
        index.add(key, text)
        kept.append(key)
    return kept, duplicates
