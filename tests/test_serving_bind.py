"""Serving bind policy, launcher logs, prompts and the harness gate (AI-12, FS-12,
TW-29, AI-20, AI-21).

No test here opens the live store; a non-loopback bind is refused before any
model or store is touched.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bubba.evaluation import harness
from bubba.serving import prompts
from bubba.serving.__main__ import main as serving_main
from bubba.serving.server import (
    ALLOW_REMOTE_ENV,
    RemoteBindRefused,
    ServingConfig,
    assert_loopback,
    create_server,
)

ROOT = Path(__file__).resolve().parents[1]


class _Backend:
    model_id = "fake"
    max_model_len = 1024

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop=None,
    ):
        raise AssertionError("the bind policy must be checked before a generation")


def _config(host: str) -> ServingConfig:
    return ServingConfig(
        model_id="fake",
        model_path=str(ROOT),
        max_model_len=1024,
        default_max_len=1024,
        default_max_tokens=8,
        host=host,
        port=0,
    )


# -- AI-12 / FS-12: loopback only ------------------------------------------------


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1", "[::1]", "127.0.0.1 "])
def test_loopback_hosts_are_accepted(monkeypatch, host):
    monkeypatch.delenv(ALLOW_REMOTE_ENV, raising=False)
    assert_loopback(host)


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.10", "::", "example.com"])
def test_non_loopback_hosts_are_refused(monkeypatch, host):
    monkeypatch.delenv(ALLOW_REMOTE_ENV, raising=False)
    with pytest.raises(RemoteBindRefused) as excinfo:
        assert_loopback(host)
    message = str(excinfo.value)
    assert ALLOW_REMOTE_ENV in message
    assert "no authentication" in message


def test_the_env_var_allows_a_remote_bind(monkeypatch):
    monkeypatch.setenv(ALLOW_REMOTE_ENV, "1")
    assert_loopback("0.0.0.0")


def test_only_the_value_one_allows_a_remote_bind(monkeypatch):
    monkeypatch.setenv(ALLOW_REMOTE_ENV, "true")
    with pytest.raises(RemoteBindRefused):
        assert_loopback("0.0.0.0")


def test_create_server_refuses_a_non_loopback_config(monkeypatch):
    monkeypatch.delenv(ALLOW_REMOTE_ENV, raising=False)
    with pytest.raises(RemoteBindRefused):
        create_server(_config("0.0.0.0"), _Backend())


def test_create_server_refuses_a_non_loopback_address(monkeypatch):
    monkeypatch.delenv(ALLOW_REMOTE_ENV, raising=False)
    with pytest.raises(RemoteBindRefused):
        create_server(_config("127.0.0.1"), _Backend(), address=("0.0.0.0", 0))


def test_the_cli_refuses_a_remote_bind_before_loading_the_model(monkeypatch, capsys):
    monkeypatch.delenv(ALLOW_REMOTE_ENV, raising=False)
    with pytest.raises(SystemExit) as excinfo:
        serving_main(["--model", str(ROOT / "does-not-exist"), "--host", "0.0.0.0"])
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert "refusing to bind" in err
    assert ALLOW_REMOTE_ENV in err
    # The host check ran first: no "model directory does not exist" message.
    assert "model directory does not exist" not in err


# -- TW-29: launchers write no server.log ---------------------------------------


def test_no_launcher_writes_a_server_log():
    launchers = list(ROOT.glob("*.cmd")) + list(ROOT.glob("*.ps1")) + list(ROOT.glob("*.sh"))
    launchers += list((ROOT / "TrainWebsite").glob("*.ps1"))
    launchers += list((ROOT / "TrainWebsite").glob("*.cmd"))
    assert launchers, "expected at least one launcher"
    offenders = [
        str(path.relative_to(ROOT))
        for path in launchers
        if "server.log" in path.read_text(encoding="utf-8", errors="replace")
    ]
    assert offenders == [], f"launchers still write server.log: {offenders}"


def test_the_launchers_bind_loopback():
    for path in list(ROOT.glob("*.cmd")) + list((ROOT / "TrainWebsite").glob("*.ps1")):
        text = path.read_text(encoding="utf-8", errors="replace")
        if "uvicorn" in text:
            assert "--host 0.0.0.0" not in text, f"{path.name} binds all interfaces"


# -- AI-21: prompt library ------------------------------------------------------


def test_prompts_are_named_and_stable():
    assert prompts.get_prompt("smoke_completion") == "The Bubba decoder is"
    assert prompts.get_prompt("evidence") == prompts.SYSTEM_PROMPTS["evidence"]
    assert "evidence" in prompts.get_prompt("evidence")


def test_an_unknown_prompt_raises_with_the_known_names():
    with pytest.raises(KeyError) as excinfo:
        prompts.get_prompt("nope")
    assert "nope" in str(excinfo.value)
    assert "known" in str(excinfo.value)


def test_smoke_uses_the_prompt_library():
    source = (ROOT / "bubba" / "serving" / "smoke.py").read_text(encoding="utf-8")
    assert "get_prompt(" in source
    assert "The Bubba decoder is" not in source


# -- AI-20: the harness gate ----------------------------------------------------


def test_the_harness_gate_passes_without_a_checkpoint(capsys):
    assert harness.main(["--gate"]) == 0
    out = capsys.readouterr().out
    assert "checks passed" in out
    assert "FAIL" not in out


def test_a_failing_check_fails_the_gate(monkeypatch, capsys):
    monkeypatch.setattr(
        harness,
        "gate_checks",
        lambda: [{"name": "injected", "ok": False, "detail": "forced"}],
    )
    assert harness.main(["--gate"]) == 1
    assert "FAIL injected" in capsys.readouterr().out


def test_the_gate_is_off_without_the_flag(capsys):
    assert harness.main([]) == 0
    assert "usage" in capsys.readouterr().out.lower()
