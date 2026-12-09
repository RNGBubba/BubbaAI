"""One source for the version and for the model geometry (audit R-11, R-21)."""

from __future__ import annotations

import json
from pathlib import Path

try:  # `tomllib` is 3.11+; the `dev` extra installs `tomli` on 3.10 (N-T-01).
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - 3.10 only
    import tomli as tomllib  # type: ignore[no-redef]

import pytest

import bubba
from bubba.config import CORE_1_785B, CORE_154M, LONG_256K, ModelConfig, _load_config

ROOT = Path(__file__).resolve().parents[1]


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_version_has_one_source():
    project = _pyproject()["project"]
    assert "version" not in project, "pyproject must not repeat the version"
    assert "version" in project["dynamic"]
    assert project["name"] == "bubba-ai"
    assert bubba.__version__ == "0.1.0"


@pytest.mark.parametrize(
    "name,constant",
    [
        ("core-154m", CORE_154M),
        ("core-1.785b", CORE_1_785B),
        ("long-256k", LONG_256K),
    ],
)
def test_the_json_file_drives_the_constant(name, constant):
    payload = json.loads((ROOT / "configs" / f"{name}.json").read_text(encoding="utf-8"))
    assert constant.hidden_size == payload["hidden_size"]
    assert constant.num_hidden_layers == payload["num_hidden_layers"]
    assert constant.name == payload["name"]


def test_an_edited_json_changes_the_loaded_config(tmp_path):
    payload = json.loads((ROOT / "configs" / "core-154m.json").read_text(encoding="utf-8"))
    payload["hidden_size"] = 1024
    payload["head_dim"] = 64
    payload["num_attention_heads"] = 16
    (tmp_path / "core-154m.json").write_text(json.dumps(payload), encoding="utf-8")

    default = ModelConfig(name="default", hidden_size=768, num_attention_heads=12, head_dim=64)
    loaded = _load_config("core-154m", default, configs_dir=tmp_path)
    assert loaded.hidden_size == 1024
    assert loaded.num_attention_heads == 16


def test_the_global_json_flag_reaches_a_subcommand():
    """The scheduler calls `bubba <verb> --json` (audit R-10)."""

    from bubba.cli import _apply_global_flags, build_parser

    parser = build_parser()
    args = _apply_global_flags(parser.parse_args(["--json", "memory", "search", "query"]))
    assert args.json is True
    plain = _apply_global_flags(parser.parse_args(["memory", "search", "query"]))
    assert plain.json is False


def test_a_missing_or_invalid_file_falls_back(tmp_path):
    default = ModelConfig(name="default")
    assert _load_config("nope", default, configs_dir=tmp_path) is default
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    assert _load_config("broken", default, configs_dir=tmp_path) is default


def test_every_environment_variable_is_documented():
    """N-R-01: `.env.example` lists every variable the code reads."""

    import re

    root = Path(__file__).resolve().parent.parent
    shape = re.compile(r"[\"']((?:BUBBA|HF|HUGGING_FACE|TRAINWEBSITE)_[A-Z0-9_]+)[\"']")
    used: set[str] = set()
    for path in (root / "bubba").rglob("*.py"):
        used.update(shape.findall(path.read_text(encoding="utf-8", errors="replace")))
    # Set by the test suite only, never by a user.
    test_only = {"BUBBA_STORE_GUARD", "BUBBA_ALLOW_LIVE_STORE"}
    documented = (root / ".env.example").read_text(encoding="utf-8")
    missing = sorted(name for name in used - test_only if name not in documented)
    assert missing == [], f"add these to .env.example: {missing}"
