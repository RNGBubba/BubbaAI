"""The declared console scripts must exist and run (audit R-08, FS-07)."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

try:  # `tomllib` is 3.11+; the `dev` extra installs `tomli` on 3.10 (N-T-01).
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - 3.10 only
    import tomli as tomllib  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[1]


def test_bubba_memory_console_script_runs() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "bubba.cognition.memory.cli", "version"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    assert "bubba" in result.stdout.lower()


def test_bubba_memory_help_lists_the_memory_verbs() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "bubba.cognition.memory.cli", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    for verb in ("observe", "search", "evidence", "pass", "audit"):
        assert verb in result.stdout


def test_every_console_script_target_imports() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = data["project"]["scripts"]
    assert scripts, "no console scripts declared"
    for name, target in scripts.items():
        module_name, _, attribute = target.partition(":")
        module = importlib.import_module(module_name)
        assert callable(getattr(module, attribute)), f"{name} -> {target} is not callable"


def test_bubba_memory_prefixes_the_memory_subcommand(monkeypatch) -> None:
    from bubba.cognition.memory import cli

    seen: list[list[str]] = []

    def fake_main(argv=None):
        seen.append(list(argv or []))
        return 0

    monkeypatch.setattr(cli, "_bubba_main", fake_main)
    assert cli.main(["search", "sqlite"]) == 0
    assert seen[-1] == ["memory", "search", "sqlite"]
    assert cli.main(["ask", "what is sqlite?"]) == 0
    assert seen[-1] == ["ask", "what is sqlite?"]
    assert cli.main(["--root", "store", "stats"]) == 0
    assert seen[-1] == ["--root", "store", "memory", "stats"]


def test_bubba_memory_without_arguments_prints_memory_help(monkeypatch) -> None:
    from bubba.cognition.memory import cli

    seen: list[list[str]] = []
    monkeypatch.setattr(cli, "_bubba_main", lambda argv=None: seen.append(list(argv or [])) or 0)
    assert cli.main([]) == 0
    assert seen[-1] == ["memory", "--help"]


def test_memory_version_verb_prints_a_version() -> None:
    # Run in a subprocess: ``main()`` installs log handlers on the current
    # stderr, and pytest closes its captured stream at the end of a test.
    result = subprocess.run(
        [sys.executable, "-m", "bubba.cli", "memory", "version"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    assert "0.1.0" in result.stdout
