from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.datasets import (  # noqa: E402
    _detect,
    _normalise_chat,
    _ShardWriter,
    _stream_rows,
    _with_estimates,
)


class DetectTests(unittest.TestCase):
    def test_blank_text_is_skipped(self) -> None:
        self.assertIsNone(_detect({"text": ""}, "auto", None))
        self.assertIsNone(_detect({"text": "   "}, "auto", None))

    def test_common_text_field(self) -> None:
        self.assertEqual(_detect({"content": "hello"}, "auto", None), ("text", "hello", "content"))

    def test_title_alone_is_not_content(self) -> None:
        self.assertIsNone(_detect({"title": "University_of_Notre_Dame"}, "auto", None))

    def test_explicit_field_does_not_fall_back(self) -> None:
        self.assertIsNone(_detect({"text": "", "content": "hello"}, "auto", "text"))

    def test_squad_pair_becomes_chat(self) -> None:
        row = {
            "title": "University_of_Notre_Dame",
            "context": "The game was played on November 22, 1924.",
            "question": "When was the game played?",
            "answers": {"text": ["November 22, 1924"], "answer_start": [0]},
        }
        detected = _detect(row, "auto", None)
        self.assertIsNotNone(detected)
        assert detected is not None
        kind, messages, field = detected
        self.assertEqual(kind, "chat")
        self.assertIsNone(field)
        self.assertEqual(messages[0]["role"], "user")
        self.assertIn("November 22, 1924", messages[0]["content"])
        self.assertEqual(messages[1], {"role": "assistant", "content": "November 22, 1924"})

    def test_text_mode_renders_qa_pair(self) -> None:
        row = {"question": "Who?", "answers": {"text": ["Lily"]}}
        detected = _detect(row, "text", None)
        self.assertIsNotNone(detected)
        assert detected is not None
        kind, value, _ = detected
        self.assertEqual(kind, "text")
        self.assertIn("Assistant: Lily", value)

    def test_json_messages_are_supported(self) -> None:
        value = '[{"from": "human", "value": "hi"}]'
        self.assertEqual(_normalise_chat(value), [{"role": "user", "content": "hi"}])

    def test_summary_pair_becomes_chat(self) -> None:
        row = {"article": "A long article.", "highlights": "A short summary."}
        detected = _detect(row, "auto", None)
        self.assertIsNotNone(detected)
        assert detected is not None
        kind, messages, field = detected
        self.assertEqual(kind, "chat")
        self.assertIsNone(field)
        self.assertIn("A long article.", messages[0]["content"])
        self.assertEqual(messages[1], {"role": "assistant", "content": "A short summary."})


class RetryTests(unittest.TestCase):
    def test_stream_retries_without_duplicates(self) -> None:
        class FakeStream:
            def __init__(self, rows: list[int], fail_at: int | None = None) -> None:
                self.rows = rows
                self.fail_at = fail_at

            def skip(self, count: int) -> FakeStream:
                return FakeStream(self.rows[count:], self.fail_at)

            def __iter__(self):
                for index, row in enumerate(self.rows):
                    if self.fail_at is not None and index == self.fail_at:
                        raise RuntimeError("simulated disconnect")
                    yield row

        job = {"_cancel": False, "rows_done": 0}
        with (
            mock.patch(
                "app.datasets._load_streaming",
                side_effect=[FakeStream([0, 1, 2], fail_at=2), FakeStream([0, 1, 2, 3, 4])],
            ),
            mock.patch("app.datasets._persist"),
            mock.patch("app.datasets.time.sleep"),
        ):
            rows = list(_stream_rows(job, "org/data", None, "train"))
        self.assertEqual(rows, [0, 1, 2, 3, 4])


class EstimateTests(unittest.TestCase):
    def test_train_tokens_cannot_exceed_total(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            with mock.patch("app.datasets._estimate_tokens", return_value=(1000, 1200)):
                item = _with_estimates(
                    Path(raw),
                    {"rows": 100, "estimated_tokens": 1000, "complete": True},
                )
            self.assertLessEqual(item["train_tokens"], item["estimated_tokens"])


class ShardWriterTests(unittest.TestCase):
    def test_shards_are_five_thousand_rows(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            writer = _ShardWriter(Path(raw))
            for index in range(12_001):
                writer.add({"text": f"row {index}", "messages": None})
            writer.close()
            files = sorted(Path(raw).glob("*.parquet"))
            self.assertEqual(writer.rows, 12_001)
            self.assertEqual(len(files), 3)
            self.assertEqual(
                [pq.ParquetFile(path).metadata.num_rows for path in files],
                [5000, 5000, 2001],
            )


if __name__ == "__main__":
    unittest.main()
