"""The one-shot J-Space capture (phases 3 and 4 of the expansion plan).

Every test uses ``tmp_path`` and an in-process tiny model. No export is loaded,
no GPU is touched and ``store/`` is never opened.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TRAINWEBSITE = Path(__file__).resolve().parent.parent
PROJECT = TRAINWEBSITE.parent
for path in (TRAINWEBSITE, PROJECT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from trainer import internals  # noqa: E402

TINY_VOCAB = 512
TINY_HIDDEN = 64
TINY_LAYERS = 4


# ------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def tiny_model():
    torch = pytest.importorskip("torch")
    from bubba.config import ModelConfig
    from bubba.modeling import BubbaForCausalLM
    from bubba.modeling.architecture import ArchitectureSpec

    torch.manual_seed(0)
    config = ModelConfig(
        hidden_size=TINY_HIDDEN,
        intermediate_size=128,
        num_hidden_layers=TINY_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=TINY_VOCAB,
        max_position_embeddings=256,
    )
    spec = ArchitectureSpec(
        name="internals-capture-test",
        version="test",
        modules=(),
        policy={},
        parameter_budget={},
    )
    model = BubbaForCausalLM(config, architecture=spec, with_sidecars=False)
    model.eval()
    return model


class StubTokenizer:
    """Four tokens, a pad token, and a decodable id."""

    pad_token = "<pad>"
    eos_token = "<eos>"

    def __call__(self, text: str, return_tensors: str | None = None):
        torch = pytest.importorskip("torch")
        return {"input_ids": torch.tensor([[1, 2, 3, 4]])}

    def decode(self, ids) -> str:
        return f"<{ids[0]}>"


def _loader(model):
    meta = {
        "model": "tiny",
        "model_folder": "tiny",
        "model_hash": "abc123",
        "parameter_count": 200_000,
        "layers_total": TINY_LAYERS,
        "export_check": "sha256 matches manifest.json",
        "free_vram_bytes": None,
        "precision": "bf16",
        "dtype": "float32",
        "quantized": False,
        "warning": None,
    }
    return lambda _key: (model, StubTokenizer(), dict(meta))


def _write_request(job_dir: Path, **overrides) -> dict:
    request = {
        "job_id": "int-test",
        "model": "tiny",
        "prompt": "hello world",
        "layers": [0, 1, 2, 3],
        "positions": [-1],
        "top_k": 3,
        "steer": {"layer": 2, "scale": 2.0},
    }
    request.update(overrides)
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "request.json").write_text(json.dumps(request), encoding="utf-8")
    return request


# ------------------------------------------------------------------- planning
def test_plan_reads_a_plain_request() -> None:
    plan = internals.plan_capture(
        {
            "prompt": "hi",
            "layers": [3, 0, 3],
            "positions": [-1, 2],
            "top_k": 4,
            "steer": {"layer": 1, "scale": 1.5, "direction": "jacobian", "seed": 7},
        }
    )
    assert plan["layers"] == [0, 3], "layers are de-duplicated and sorted"
    assert plan["positions"] == [-1, 2]
    assert plan["top_k"] == 4
    assert plan["steer"] == {
        "layer": 1,
        "scale": 1.5,
        "target_token": None,
        "seed": 7,
        "direction": "jacobian",
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"prompt": ""},
        {"prompt": "   "},
        {"layers": list(range(13))},
        {"positions": list(range(33))},
        {"top_k": 21},
        {"steer": {"scale": 20}},
        {"steer": {"direction": "sideways"}},
        # A random steer arm would draw the same vector as the control.
        {"steer": {"direction": "random"}},
        {"layers": "0,1,2"},
    ],
)
def test_plan_rejects_a_request_outside_the_caps(overrides: dict) -> None:
    request = {"prompt": "hi"}
    request.update(overrides)
    with pytest.raises(internals.CaptureError):
        internals.plan_capture(request)


def test_plan_rejects_top_k_zero() -> None:
    # ``request.get("top_k") or DEFAULT`` turns 0 into the default, so a request
    # that asks for no tokens is silently accepted. It must be refused.
    with pytest.raises(internals.CaptureError):
        internals.plan_capture({"prompt": "hi", "top_k": 0})


def test_capacity_returns_bytes_and_refuses_over_the_cap() -> None:
    assert internals.check_capacity(2, 4, 512) == 2 * 4 * 512 * 4
    with pytest.raises(internals.CaptureError) as error:
        internals.check_capacity(32, 12, 65536, cap_mb=50)
    assert "MiB" in str(error.value)


# ------------------------------------------------------------------ precision
def test_precision_is_bf16_when_the_card_has_room() -> None:
    choice = internals.choose_precision(24 * 1024**3, 1_785_000_000, cuda=True)
    assert choice["precision"] == "bf16"
    assert choice["quantized"] is False
    assert choice["warning"] is None


def test_precision_falls_back_to_4bit_with_a_warning() -> None:
    choice = internals.choose_precision(2 * 1024**3, 1_785_000_000, cuda=True)
    assert choice["precision"] == "4bit"
    assert choice["quantized"] is True
    assert "4-bit" in str(choice["warning"])
    assert "approximate" in str(choice["warning"])


def test_precision_without_a_gpu_says_so() -> None:
    choice = internals.choose_precision(None, 1_785_000_000, cuda=False)
    assert choice["precision"] == "bf16"
    assert choice["dtype"] == "float32"
    assert "CPU" in str(choice["warning"])


# --------------------------------------------------------------------- events
def test_event_writer_appends_one_json_line(tmp_path: Path) -> None:
    writer = internals.EventWriter(tmp_path / "events.jsonl")
    writer.write({"event": "status", "text": "one"})
    writer.write({"event": "layer", "layer": 0})
    lines = (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first, second = (json.loads(line) for line in lines)
    assert first["event"] == "status" and first["seq"] == 0
    assert second["seq"] == 1
    assert isinstance(first["at"], float)
    assert writer.count == 2


def test_read_events_stops_at_a_half_written_line(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    # Keep the line endings identical to the bytes the offsets are measured in.
    path.write_text('{"event": "a"}\n{"event": "b"}\n{"event": "c"', encoding="utf-8", newline="\n")

    items, offset = internals.read_events(path)
    assert [item["event"] for item in items] == ["a", "b"]
    assert offset == len(b'{"event": "a"}\n{"event": "b"}\n')

    with path.open("a", encoding="utf-8") as handle:
        handle.write("}\n")
    more, final = internals.read_events(path, offset)
    assert [item["event"] for item in more] == ["c"]
    assert final == path.stat().st_size


def test_read_events_tolerates_a_missing_file_and_a_stale_offset(tmp_path: Path) -> None:
    assert internals.read_events(tmp_path / "none.jsonl") == ([], 0)
    path = tmp_path / "events.jsonl"
    path.write_text('{"event": "a"}\n', encoding="utf-8")
    items, offset = internals.read_events(path, 9999)
    assert [item["event"] for item in items] == ["a"]
    assert offset == path.stat().st_size


# -------------------------------------------------------------- end to end
def test_capture_streams_the_whole_story(tmp_path: Path, tiny_model) -> None:
    job_dir = tmp_path / "job"
    _write_request(job_dir)

    result = internals.capture(job_dir, loader=_loader(tiny_model))
    events, _offset = internals.read_events(job_dir / "events.jsonl")
    kinds = [event["event"] for event in events]

    assert kinds[0] == "status"
    story = [kind for kind in kinds if kind not in {"status", "stage"}]
    assert story == [
        "meta",
        "layer",
        "layer",
        "layer",
        "layer",
        "final",
        "jacobian",
        "intervention",
        "intervention",
        "control",
        "done",
    ]
    assert [event["layer"] for event in events if event["event"] == "layer"] == [0, 1, 2, 3]

    meta = next(event for event in events if event["event"] == "meta")
    assert meta["precision"] == "bf16"
    assert meta["tokens"] == 4
    assert meta["positions"] == [3]
    assert meta["token_texts"] == ["<1>", "<2>", "<3>", "<4>"]
    assert "logit lens" in meta["note"]
    assert meta["layers"] == [0, 1, 2, 3]

    jacobian = next(event for event in events if event["event"] == "jacobian")
    assert jacobian["method"] == "autograd-exact-row"
    assert jacobian["layer"] == 2, "the middle captured layer by default"
    assert jacobian["position"] == 3
    assert len(jacobian["top_dimensions"]) == 8

    interventions = [event for event in events if event["event"] == "intervention"]
    steered, control = interventions
    assert steered["control"] is False and control["control"] is True
    assert steered["restored"] is True and control["restored"] is True
    assert isinstance(steered["changed"], bool)
    assert steered["scale"] == 2.0
    # Same direction norm, different direction: that is the matched control.
    assert control["record"]["direction_norm"] == pytest.approx(
        steered["record"]["direction_norm"], rel=1e-4
    )

    comparison = next(event for event in events if event["event"] == "control")["comparison"]
    assert comparison["matched"] is True
    assert set(comparison) == {"steered_delta", "control_delta", "excess", "ratio", "matched"}

    done = events[-1]
    assert done["event"] == "done"
    # ``events`` is the count at write time, which is the done event's own seq.
    assert done["seq"] == len(events) - 1
    assert done["events"] == done["seq"]

    on_disk = json.loads((job_dir / "result.json").read_text(encoding="utf-8"))
    assert on_disk["lens"]["layers"].keys() == {"0", "1", "2", "3"}
    assert on_disk["steer"]["restored"] is True
    assert on_disk["control"]["control"] is True
    assert result["elapsed_s"] >= 0.0


def test_capture_writes_nothing_outside_the_job_dir(tmp_path: Path, tiny_model) -> None:
    job_dir = tmp_path / "job"
    _write_request(job_dir)
    before = {path.relative_to(tmp_path) for path in tmp_path.rglob("*")}

    internals.capture(job_dir, loader=_loader(tiny_model))

    after = {path.relative_to(tmp_path) for path in tmp_path.rglob("*")}
    added = after - before
    assert added, "the capture wrote its events"
    for path in added:
        assert path.parts[0] == "job", f"unexpected write outside the job folder: {path}"
    assert not (tmp_path / "capture.log").exists()
    assert not (job_dir / "capture.log").exists()


def test_capture_without_steering_writes_no_intervention(tmp_path: Path, tiny_model) -> None:
    job_dir = tmp_path / "job"
    _write_request(job_dir, steer=False)

    result = internals.capture(job_dir, loader=_loader(tiny_model))

    kinds = [event["event"] for event in internals.read_events(job_dir / "events.jsonl")[0]]
    assert "intervention" not in kinds
    assert "control" not in kinds
    assert result["steer"] is None and result["control"] is None


def test_main_refuses_without_the_flag(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(internals.CAPTURE_FLAG, raising=False)
    job_dir = tmp_path / "job"
    _write_request(job_dir)

    code = internals.main(["--job-dir", str(job_dir)])

    assert code == 2
    events, _offset = internals.read_events(job_dir / "events.jsonl")
    assert [event["event"] for event in events] == ["error"]
    assert internals.CAPTURE_FLAG in events[0]["message"]
    assert "meta" not in [event["event"] for event in events]


def test_main_reports_a_broken_request_as_one_error_event(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv(internals.CAPTURE_FLAG, "1")
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    (job_dir / "request.json").write_text(json.dumps({"prompt": ""}), encoding="utf-8")

    code = internals.main(["--job-dir", str(job_dir)])

    assert code == 1
    events, _offset = internals.read_events(job_dir / "events.jsonl")
    assert [event["event"] for event in events] == ["error"]
    assert "prompt is empty" in events[0]["message"]
