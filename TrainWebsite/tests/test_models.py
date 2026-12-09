"""Export trust tests: a folder under exports/ runs its own Python.

These tests never touch a real export and never need a GPU. They build a tiny
fake folder with a fake model.safetensors and a manifest that records (or
mismatches) its sha256.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import config  # noqa: E402


def _write_export(
    root: Path,
    name: str,
    *,
    digest: str | None,
    manifest: str = "manifest.json",
    weights: bytes = b"weights",
) -> Path:
    folder = root / "exports" / name
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    (folder / "model.safetensors").write_bytes(weights)
    if digest is not None:
        (folder / manifest).write_text(
            json.dumps({"files": {"model.safetensors": digest}}), encoding="utf-8"
        )
    return folder


class VerifyExportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        config._HASH_CACHE.clear()

    def tearDown(self) -> None:
        config._HASH_CACHE.clear()
        self.tmp.cleanup()

    def test_matching_hash_is_verified(self) -> None:
        digest = hashlib.sha256(b"weights").hexdigest()
        folder = _write_export(self.root, "good", digest=digest)
        ok, reason = config.verify_export(folder)
        self.assertTrue(ok, reason)
        self.assertIn("manifest.json", reason)

    def test_mismatch_is_refused(self) -> None:
        folder = _write_export(self.root, "bad", digest="0" * 64)
        ok, reason = config.verify_export(folder)
        self.assertFalse(ok)
        self.assertIn("mismatch", reason)

    def test_missing_manifest_is_unverified(self) -> None:
        folder = _write_export(self.root, "nomanifest", digest=None)
        ok, reason = config.verify_export(folder)
        self.assertFalse(ok)
        self.assertIn("no model.safetensors sha256", reason)

    def test_bubba_export_json_is_accepted(self) -> None:
        digest = hashlib.sha256(b"weights").hexdigest()
        folder = _write_export(self.root, "legacy", digest=digest, manifest="bubba_export.json")
        ok, reason = config.verify_export(folder)
        self.assertTrue(ok, reason)
        self.assertIn("bubba_export.json", reason)

    def test_hash_is_cached_per_file_state(self) -> None:
        digest = hashlib.sha256(b"weights").hexdigest()
        folder = _write_export(self.root, "cached", digest=digest)
        with mock.patch.object(config, "sha256_file", wraps=config.sha256_file) as spy:
            config.verify_export(folder)
            config.verify_export(folder)
        self.assertEqual(spy.call_count, 1)

    def test_require_verified_export_raises_on_mismatch(self) -> None:
        folder = _write_export(self.root, "bad2", digest="0" * 64)
        with self.assertRaises(RuntimeError):
            config.require_verified_export(folder)

    def test_require_verified_export_raises_without_hash(self) -> None:
        folder = _write_export(self.root, "nohash", digest=None)
        with self.assertRaises(RuntimeError):
            config.require_verified_export(folder)

    def test_opt_in_allows_unhashed_but_not_mismatch(self) -> None:
        folder = _write_export(self.root, "optin", digest=None)
        note = config.require_verified_export(folder, allow_unverified=True)
        self.assertIn("UNVERIFIED", note)
        bad = _write_export(self.root, "optin-bad", digest="0" * 64)
        with self.assertRaises(RuntimeError):
            config.require_verified_export(bad, allow_unverified=True)


class ModelRegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        config._HASH_CACHE.clear()
        self.patches = [
            mock.patch.object(config, "EXPORTS", self.root / "exports"),
            mock.patch.object(config, "PROJECT", self.root),
        ]
        for patch in self.patches:
            patch.start()

    def tearDown(self) -> None:
        for patch in reversed(self.patches):
            patch.stop()
        config._HASH_CACHE.clear()
        self.tmp.cleanup()

    def test_unverifiable_folder_is_listed_but_not_loadable(self) -> None:
        _write_export(self.root, "dropped", digest=None)
        items = {item["folder"]: item for item in config.model_registry()}
        self.assertIn("dropped", items)
        self.assertFalse(items["dropped"]["loadable"])
        self.assertIn("sha256", items["dropped"]["verify_reason"])

    def test_verified_folder_is_loadable(self) -> None:
        digest = hashlib.sha256(b"weights").hexdigest()
        _write_export(self.root, "shipped", digest=digest)
        items = {item["folder"]: item for item in config.model_registry()}
        self.assertTrue(items["shipped"]["loadable"])
        self.assertEqual(items["shipped"]["manifest_hash"], digest)


if __name__ == "__main__":
    unittest.main()
