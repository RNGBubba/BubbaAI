"""Duplicate detection and consolidation of near-identical records.

Exact duplicates share a content hash. Near duplicates are found with MinHash
signatures persisted per record and an LSH band index; candidates are verified
with the estimated Jaccard similarity before anything is merged. Merging keeps
one canonical record, unions sources and tags, and supersedes the duplicate; it
never deletes raw evidence.
"""

from __future__ import annotations

from typing import Any

from ...minhash import MinHash, jaccard, shingles, word_tokens
from ...util import normalize_text
from .records import RecordStore

MINHASH = MinHash(num_hashes=64, shingle_size=5, seed=11)
DEFAULT_THRESHOLD = 0.9


class DuplicateDetector:
    def __init__(self, records: RecordStore) -> None:
        self.records = records

    def find_duplicates(self, threshold: float = DEFAULT_THRESHOLD) -> list[dict[str, Any]]:
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        rows = self.records.signatures()
        buckets: dict[int, list[int]] = {}
        for index, row in enumerate(rows):
            for band_key in row["bands"]:
                buckets.setdefault(int(band_key), []).append(index)
        shingle_cache: dict[str, set[str]] = {}

        def shingle_set(row: dict[str, Any]) -> set[str]:
            record_id = row["record_id"]
            if record_id not in shingle_cache:
                tokens = word_tokens(normalize_text(row["content"]))
                shingle_cache[record_id] = set(shingles(tokens, MINHASH.shingle_size))
            return shingle_cache[record_id]

        seen: set[tuple[str, str]] = set()
        groups: list[dict[str, Any]] = []
        for indexes in buckets.values():
            if len(indexes) < 2:
                continue
            for left_offset in range(len(indexes)):
                for right_offset in range(left_offset + 1, len(indexes)):
                    left = rows[indexes[left_offset]]
                    right = rows[indexes[right_offset]]
                    if left["record_id"] == right["record_id"]:
                        continue
                    # LSH produced the candidate; exact shingle Jaccard decides.
                    # MinHash estimates have variance and must not merge on their own.
                    similarity = jaccard(shingle_set(left), shingle_set(right))
                    if similarity < threshold:
                        continue
                    pair = tuple(sorted((left["record_id"], right["record_id"])))
                    if pair in seen:
                        continue
                    seen.add(pair)
                    groups.append(
                        {
                            "left": left["record_id"],
                            "right": right["record_id"],
                            "similarity": round(similarity, 6),
                            "kind": left["kind"],
                        }
                    )
        groups.sort(key=lambda item: item["similarity"], reverse=True)
        return groups

    def merge(
        self,
        keep_id: str,
        duplicate_id: str,
        similarity: float | None = None,
        reason: str = "near-duplicate",
    ) -> dict[str, Any]:
        if keep_id == duplicate_id:
            raise ValueError("cannot merge a record with itself")
        keep = self.records.require(keep_id)
        duplicate = self.records.require(duplicate_id)
        if keep["tombstoned"] or duplicate["tombstoned"]:
            raise ValueError("cannot merge a tombstoned record")
        combined_confidence = 1.0 - (1.0 - float(keep["confidence"])) * (
            1.0 - float(duplicate["confidence"])
        )
        kept_tags = list(
            dict.fromkeys(list(keep.get("tags") or []) + list(duplicate.get("tags") or []))
        )
        keep_meta = dict(keep.get("meta") or {})
        merged_from = list(keep_meta.get("merged_from", []))
        if duplicate_id not in merged_from:
            merged_from.append(duplicate_id)
        keep_meta["merged_from"] = merged_from
        if similarity is not None:
            keep_meta["last_merge_similarity"] = float(similarity)
        self.records.edit(
            keep_id,
            confidence=combined_confidence,
            tags=kept_tags,
            meta_patch=keep_meta,
            reason=reason,
            actor="consolidation",
        )
        for source in duplicate.get("sources", []):
            self.records.add_source(keep_id, source["raw_id"], float(source["weight"]))
        self.records.supersede(duplicate_id, keep_id, reason=reason)
        return {
            "kept": keep_id,
            "merged": duplicate_id,
            "similarity": similarity,
            "confidence": round(combined_confidence, 6),
        }

    def consolidate(
        self, threshold: float = DEFAULT_THRESHOLD, max_merges: int = 100
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        superseded: set[str] = set()
        for group in self.find_duplicates(threshold=threshold):
            if len(results) >= max_merges:
                break
            if group["left"] in superseded or group["right"] in superseded:
                continue
            left = self.records.get(group["left"])
            right = self.records.get(group["right"])
            if left is None or right is None:
                continue
            if right["confidence"] > left["confidence"]:
                keep, drop = group["right"], group["left"]
            elif (
                right["confidence"] == left["confidence"]
                and right["created_at"] < left["created_at"]
            ):
                keep, drop = group["right"], group["left"]
            else:
                keep, drop = group["left"], group["right"]
            results.append(self.merge(keep, drop, similarity=group["similarity"]))
            superseded.add(drop)
        return results
