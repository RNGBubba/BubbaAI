"""Assertions, contradiction detection and review.

A contradiction is two assertions with the same normalised subject, predicate
and object but opposite polarity. Both sides are retained and marked disputed;
neither becomes canonical by default. Resolution is explicit and recorded.
"""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from typing import Any

from ...util import now_iso, sha256_text
from .normalize import normalize_name


def normalize_entity(value: str) -> str:
    """The same identity key the graph uses, so one entity keys one way (GK-16)."""

    return normalize_name(value)


def normalize_predicate(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"[^a-z0-9_]+", "_", value).strip("_")


def extract_simple_assertions(text: str) -> list[dict[str, Any]]:
    """A deterministic fallback extractor (``X is Y`` / ``X is not Y``).

    This is not the semantic extractor. AI subsystems should pass structured
    facts to ``MemoryFabric.observe``; this exists so a plain note still yields
    reviewable candidate assertions, clearly labelled with its extractor.
    """

    results: list[dict[str, Any]] = []
    pattern = re.compile(
        r"(?P<subject>[A-Z][\w .'-]{1,60}?)\s+(?P<neg>is\s+not|are\s+not|is|are)\s+"
        r"(?P<object>[^.;\n]{1,120})"
    )
    for match in pattern.finditer(text):
        subject = match.group("subject").strip()
        object_ = match.group("object").strip().rstrip(".,;")
        if not subject or not object_ or len(subject.split()) > 8:
            continue
        results.append(
            {
                "subject": subject,
                "predicate": "is",
                "object": object_,
                "polarity": -1 if "not" in match.group("neg") else 1,
                "confidence": 0.4,
                "extractor": "regex-is-v1",
            }
        )
    return results


def extract_assertions(text: str, *, extractor: str = "regex") -> list[dict[str, Any]]:
    """Run one registered extractor; the result names the extractor used (AI-15)."""

    try:
        function = EXTRACTORS[extractor]
    except KeyError:
        raise ValueError(
            f"unknown extractor {extractor!r}; registered: {sorted(EXTRACTORS)}"
        ) from None
    return function(text)


# One entry today. A model extractor can be registered here without any caller
# pretending it already exists (AI-15).
EXTRACTORS: dict[str, Any] = {"regex": extract_simple_assertions}


def add_assertion(
    connection: sqlite3.Connection,
    record_id: str,
    subject: str,
    predicate: str,
    object_: str,
    polarity: int = 1,
    confidence: float = 0.5,
    meta: dict[str, Any] | None = None,
) -> str:
    if polarity not in (1, -1, True, False):
        raise ValueError("polarity must be 1/True or -1/False")
    if not 0.0 <= float(confidence) <= 1.0:
        raise ValueError("confidence must be in [0, 1]")
    subject_key = normalize_entity(subject)
    predicate_key = normalize_predicate(predicate)
    object_key = normalize_entity(object_)
    if not subject_key or not predicate_key or not object_key:
        raise ValueError("subject, predicate and object must not be empty")
    polarity_value = 1 if int(polarity) == 1 else -1
    assertion_id = (
        "ast_"
        + sha256_text(f"{record_id}|{subject_key}|{predicate_key}|{object_key}|{polarity_value}")[
            :20
        ]
    )
    connection.execute(
        "INSERT OR IGNORE INTO assertion(id, record_id, subject, predicate, object, "
        "polarity, confidence, created_at, meta) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            assertion_id,
            record_id,
            subject_key,
            predicate_key,
            object_key,
            polarity_value,
            float(confidence),
            now_iso(),
            json.dumps(meta or {}),
        ),
    )
    return assertion_id


def assertions_for(connection: sqlite3.Connection, record_id: str) -> list[dict[str, Any]]:
    rows = connection.execute(
        "SELECT * FROM assertion WHERE record_id = ? ORDER BY created_at", (record_id,)
    ).fetchall()
    return [dict(row) for row in rows]


def detect(connection: sqlite3.Connection) -> list[dict[str, Any]]:
    """Create contradiction rows for opposite-polarity assertions on the same triple."""

    rows = connection.execute(
        "SELECT * FROM assertion WHERE status = 'asserted' ORDER BY subject, predicate, object"
    ).fetchall()
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["subject"], row["predicate"], row["object"]), []).append(dict(row))
    created: list[dict[str, Any]] = []
    for (subject, predicate, object_), group in grouped.items():
        positive = [item for item in group if int(item["polarity"]) == 1]
        negative = [item for item in group if int(item["polarity"]) == -1]
        if not positive or not negative:
            continue
        left = positive[0]
        right = negative[0]
        contradiction_id = "con_" + sha256_text(f"{left['id']}|{right['id']}")[:20]
        before = connection.total_changes
        connection.execute(
            "INSERT OR IGNORE INTO contradiction(id, subject, predicate, assertion_a, "
            "assertion_b, created_at, status) VALUES (?, ?, ?, ?, ?, ?, 'disputed')",
            (
                contradiction_id,
                subject,
                predicate,
                left["id"],
                right["id"],
                now_iso(),
            ),
        )
        if connection.total_changes == before:
            continue
        for record_id in {left["record_id"], right["record_id"]}:
            connection.execute(
                "UPDATE memory_record SET status = 'disputed', updated_at = ? "
                "WHERE id = ? AND status = 'active'",
                (now_iso(), record_id),
            )
        created.append(
            {
                "id": contradiction_id,
                "subject": subject,
                "predicate": predicate,
                "object": object_,
                "assertion_a": left["id"],
                "assertion_b": right["id"],
                "records": [left["record_id"], right["record_id"]],
            }
        )
    return created


def list_open(connection: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = connection.execute(
        "SELECT c.*, a1.record_id AS record_a, a2.record_id AS record_b "
        "FROM contradiction c "
        "JOIN assertion a1 ON a1.id = c.assertion_a "
        "JOIN assertion a2 ON a2.id = c.assertion_b "
        "WHERE c.status = 'disputed' ORDER BY c.created_at DESC"
    ).fetchall()
    return [dict(row) for row in rows]


def resolve(
    connection: sqlite3.Connection,
    contradiction_id: str,
    resolution: str,
    winner: str | None = None,
) -> dict[str, Any]:
    row = connection.execute(
        "SELECT * FROM contradiction WHERE id = ?", (contradiction_id,)
    ).fetchone()
    if row is None:
        raise KeyError(f"no contradiction {contradiction_id!r}")
    if not resolution.strip():
        raise ValueError("resolution must explain the decision")
    connection.execute(
        "UPDATE contradiction SET status = 'resolved', resolution = ? WHERE id = ?",
        (resolution.strip(), contradiction_id),
    )
    if winner in (row["assertion_a"], row["assertion_b"]):
        loser = row["assertion_b"] if winner == row["assertion_a"] else row["assertion_a"]
        connection.execute("UPDATE assertion SET status = 'supported' WHERE id = ?", (winner,))
        connection.execute("UPDATE assertion SET status = 'rejected' WHERE id = ?", (loser,))
        winner_record = connection.execute(
            "SELECT record_id FROM assertion WHERE id = ?", (winner,)
        ).fetchone()["record_id"]
        loser_record = connection.execute(
            "SELECT record_id FROM assertion WHERE id = ?", (loser,)
        ).fetchone()["record_id"]
        connection.execute(
            "UPDATE memory_record SET status = 'active', updated_at = ? "
            "WHERE id = ? AND status = 'disputed'",
            (now_iso(), winner_record),
        )
        if loser_record != winner_record:
            connection.execute(
                "UPDATE memory_record SET status = 'disputed', updated_at = ? "
                "WHERE id = ? AND status = 'active'",
                (now_iso(), loser_record),
            )
    return {
        "id": contradiction_id,
        "status": "resolved",
        "resolution": resolution,
        "winner": winner,
    }


def stats(connection: sqlite3.Connection) -> dict[str, Any]:
    total = connection.execute(
        "SELECT COUNT(*) AS n FROM contradiction WHERE status = 'disputed'"
    ).fetchone()["n"]
    assertions = connection.execute("SELECT COUNT(*) AS n FROM assertion").fetchone()["n"]
    return {"open": int(total), "assertions": int(assertions)}
