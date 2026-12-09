"""Lexical search over SQLite FTS5 with BM25 ranking.

The ``doc`` table is the external content table; triggers keep the FTS index in
sync on insert, update and delete. A tombstoned record deletes its ``doc`` row,
so a lexical query can never return it again.

Queries are built from quoted alphanumeric tokens, never passed raw to MATCH,
so a query string cannot inject FTS syntax.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterable

_TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)
MIN_TOKEN = 2


def build_match_query(query: str) -> str:
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    tokens = [token for token in _TOKEN_RE.findall(query) if len(token) >= MIN_TOKEN]
    if not tokens:
        return ""
    seen: list[str] = []
    for token in tokens:
        if token not in seen:
            seen.append(token)
    return " OR ".join(f'"{token}"' for token in seen)


class LexicalIndex:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.con = connection

    def search(
        self,
        query: str,
        limit: int = 50,
        kinds: Iterable[str] | None = None,
    ) -> list[tuple[str, float]]:
        match = build_match_query(query)
        if not match:
            return []
        sql = (
            "SELECT d.record_id AS record_id, bm25(lexical) AS rank "
            "FROM lexical JOIN doc d ON d.rowid = lexical.rowid "
            "JOIN memory_record r ON r.id = d.record_id "
            "WHERE lexical MATCH ? AND r.status IN ('active','disputed') "
            "AND r.tombstoned = 0"
        )
        parameters: list[object] = [match]
        if kinds:
            kinds = tuple(kinds)
            sql += " AND r.kind IN ({})".format(",".join("?" * len(kinds)))
            parameters.extend(kinds)
        sql += " ORDER BY rank LIMIT ?"
        parameters.append(int(limit))
        rows = self.con.execute(sql, parameters).fetchall()
        # FTS5 bm25 is lower-is-better and negative; expose a positive score.
        return [(row["record_id"], -float(row["rank"])) for row in rows]

    def document_count(self) -> int:
        return int(self.con.execute("SELECT COUNT(*) AS n FROM doc").fetchone()["n"])

    def contains(self, record_id: str) -> bool:
        row = self.con.execute("SELECT 1 FROM doc WHERE record_id = ?", (record_id,)).fetchone()
        return row is not None
