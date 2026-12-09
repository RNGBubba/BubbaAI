"""A machine-maintained Obsidian vault that mirrors the memory store.

Layout
------
``00-Index/``      the map of content, embedding ``Memory.base``
``01-Memory/``     one note per memory record (editable, round-trips)
``02-Entities/``   one note per graph node, with wikilinks to neighbours
``03-Sessions/``   one note per session
``04-Passes/``     one note per consolidation pass
``05-Project/``    copies of the project's own documents
``06-Contradictions/`` disputed assertions and their resolution
``Memory.base``    a Bases view over every note type
``Knowledge.canvas`` a JSON Canvas of the graph

Only memory note bodies edit the store. The editable region is fenced by HTML
comments so the provenance callout, tags and related links are never imported as
memory text. Notes are written atomically and only when their bytes change, so a
pass with no new information rewrites nothing.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ...util import atomic_write_text, blake2b_hex, normalize_text, safe_filename, sha256_text
from .retrieval import defuse

CONTENT_START = "<!-- bubba:content:start -->"
CONTENT_END = "<!-- bubba:content:end -->"
MARKER_ESCAPE = "&lt;!-- bubba:"
_SAFE_LINK_TEXT = re.compile(r"[\[\]|#^]")

PROJECT_SOURCES: tuple[tuple[str, str], ...] = (
    ("README.md", "README"),
    ("MODEL_CARD.md", "Model Card"),
    ("BUBBA_CUSTOM_256K_BLUEPRINT.md", "Blueprint"),
    ("docs/ARCHITECTURE.md", "Architecture"),
    ("docs/MEMORY.md", "Memory System"),
    ("docs/TRAINING.md", "Training Runbook"),
    ("docs/GATES.md", "Gates"),
    ("docs/DECISIONS.md", "Decisions"),
    ("HANDOFF.md", "Handoff"),
)


def _yaml_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    text = str(value)
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", text):
        return text
    text = text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
    return f'"{text}"'


def _frontmatter(fields: dict[str, Any]) -> str:
    lines = ["---"]
    for key, value in fields.items():
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            if not value:
                lines.append(f"{key}: []")
                continue
            lines.append(f"{key}:")
            for item in value:
                lines.append(f"  - {_yaml_scalar(item)}")
        else:
            lines.append(f"{key}: {_yaml_scalar(value)}")
    lines.append("---")
    return "\n".join(lines)


def _parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    if not text.startswith("---"):
        return {}, text
    lines = text.splitlines()
    fields: dict[str, Any] = {}
    index = 1
    last_key: str | None = None
    while index < len(lines) and lines[index].strip() != "---":
        line = lines[index]
        if line.startswith("  - "):
            if last_key:
                fields.setdefault(last_key, [])
                if isinstance(fields[last_key], list):
                    fields[last_key].append(_unquote(line[4:].strip()))
        elif ":" in line:
            key, _, value = line.partition(":")
            key = key.strip()
            value = value.strip()
            if value:
                fields[key] = _unquote(value)
            else:
                fields[key] = []
            last_key = key
        index += 1
    body = "\n".join(lines[index + 1 :])
    return fields, body


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
        value = value.replace('\\"', '"').replace("\\\\", "\\")
    return value


def _clean_title(text: str, limit: int = 70) -> str:
    text = " ".join((text or "").split())
    text = _SAFE_LINK_TEXT.sub(" ", text).replace("::", " ")
    text = text.strip(" #-—")
    if len(text) > limit:
        text = text[:limit].rstrip(" .,;:-—") + "…"
    return text or "Memory record"


def _quote(text: str) -> str:
    text = text.replace(CONTENT_START, "&lt;!-- bubba:content:start --&gt;")
    text = text.replace(CONTENT_END, "&lt;!-- bubba:content:end --&gt;")
    return "\n".join(("> " + line) if line else ">" for line in text.splitlines())


def _unquote_block(text: str) -> str:
    lines = []
    for line in text.splitlines():
        if line.startswith("> "):
            lines.append(line[2:])
        elif line == ">":
            lines.append("")
        else:
            lines.append(line)
    return "\n".join(lines).strip()


def _link_text(text: str, limit: int = 60) -> str:
    return _clean_title(_SAFE_LINK_TEXT.sub(" ", text), limit=limit)


def _safe_tags(values: Iterable[str]) -> list[str]:
    tags = []
    for value in values:
        cleaned = re.sub(r"[^A-Za-z0-9/_-]+", "-", str(value)).strip("-/")
        if cleaned:
            tags.append(cleaned)
    return list(dict.fromkeys(tags))


class VaultMirror:
    def __init__(self, fabric) -> None:
        self.fabric = fabric
        self.vault = Path(fabric.config.vault)
        self.con = fabric.con
        self.last_stats: dict[str, Any] = {}

    # -- public -------------------------------------------------------------

    def sync(self, pass_sequence: int | None = None) -> dict[str, Any]:
        self._ensure_layout()
        imported = self.import_edits()
        changed = 0
        changed += self._export_memories()
        changed += self._export_entities()
        changed += self._export_sessions()
        changed += self._export_contradictions()
        changed += self._export_project_notes()
        changed += self._write_bases()
        changed += self._write_canvas()
        changed += self._write_index()
        self._remove_stale_notes()
        stats = {
            "changed": changed,
            "imported": imported,
            "notes": self.note_count(),
            "pass": pass_sequence,
            "path": str(self.vault),
        }
        self.last_stats = stats
        return stats

    def write_pass_note(self, sequence: int) -> bool:
        """Write one pass note after its ``pass_run`` row holds final statistics."""

        return bool(self._write_pass_note(sequence))

    def note_count(self) -> int:
        """Memory notes only; project-document copies are counted apart (ML-27)."""

        return sum(1 for _ in (self.vault / "01-Memory").rglob("*.md"))

    def project_document_count(self) -> int:
        return sum(1 for _ in (self.vault / "05-Project").rglob("*.md"))

    # -- layout and config --------------------------------------------------

    def _ensure_layout(self) -> None:
        for directory in (
            "00-Index",
            "01-Memory",
            "02-Entities",
            "03-Sessions",
            "04-Passes",
            "05-Project",
            "06-Contradictions",
        ):
            (self.vault / directory).mkdir(parents=True, exist_ok=True)
        obsidian = self.vault / ".obsidian"
        obsidian.mkdir(parents=True, exist_ok=True)
        self._write_json_if_changed(
            obsidian / "app.json",
            {
                "alwaysUpdateLinks": True,
                "newLinkFormat": "shortest",
                "useMarkdownLinks": False,
                "showUnsupportedFiles": False,
            },
        )
        self._write_json_if_changed(
            obsidian / "core-plugins.json",
            {
                "file-explorer": True,
                "global-search": True,
                "switcher": True,
                "graph": True,
                "backlink": True,
                "outgoing-link": True,
                "tag-pane": True,
                "properties": True,
                "outline": True,
                "canvas": True,
                "bases": True,
                "file-recovery": True,
            },
        )

    def _write_json_if_changed(self, path: Path, payload: Any) -> bool:
        return self._write(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def _write(self, path: Path, text: str) -> bool:
        if path.exists():
            try:
                if path.read_text(encoding="utf-8") == text:
                    return False
            except UnicodeDecodeError:
                pass
        atomic_write_text(path, text)
        return True

    # -- import -------------------------------------------------------------

    def import_edits(self) -> int:
        imported = 0
        for path in sorted((self.vault / "01-Memory").glob("*.md")):
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            fields, _body = _parse_frontmatter(text)
            record_id = str(fields.get("bubba_id") or "")
            if not record_id:
                continue
            start = text.find(CONTENT_START)
            end = text.find(CONTENT_END)
            if start < 0 or end < 0 or end <= start:
                continue
            extracted = _unquote_block(text[start + len(CONTENT_START) : end])
            if not extracted.strip():
                continue
            record = self.fabric.records.get(record_id)
            if record is None or record["tombstoned"]:
                continue
            # A renamed record leaves an old note behind. Importing it would
            # revert the record to the pre-rename body, so only the note whose
            # name matches the current stem is allowed to edit the store.
            if path.name != f"{self._memory_stem(record)}.md":
                continue
            # The note records the content hash it was written from. If the
            # record has moved on since, this note is a stale mirror and must
            # not be imported over the newer record.
            mirrored_hash = str(fields.get("bubba_content_hash") or "")
            if mirrored_hash and mirrored_hash != str(record["content_hash"]):
                continue
            if normalize_text(extracted) == normalize_text(record["content"]):
                continue
            # Go through the fabric's edit, not the record store's: the fabric
            # re-embeds the record, so the vector index is not left stale
            # (ML-08).
            self.fabric.edit(
                record_id,
                content=extracted,
                reason="vault edit",
                actor="human",
            )
            imported += 1
        return imported

    # -- memory notes -------------------------------------------------------

    def _memory_stem(self, record: dict[str, Any]) -> str:
        short = record["id"].split("_")[-1][:8]
        title = _clean_title(record.get("summary") or record["content"].splitlines()[0])
        return f"mem-{safe_filename(title.lower(), max_len=44)}-{short}"

    def _entity_stem(self, node: dict[str, Any]) -> str:
        short = node["id"].split("_")[-1][:8]
        return f"entity-{safe_filename(node['name'].lower(), max_len=44)}-{short}"

    def _memory_title(self, record: dict[str, Any]) -> str:
        return _clean_title(record.get("summary") or record["content"].splitlines()[0])

    def _entity_links_for(self, record_id: str) -> list[str]:
        rows = self.con.execute(
            "SELECT DISTINCT src, dst FROM graph_edge WHERE source_record = ?", (record_id,)
        ).fetchall()
        node_ids: list[str] = []
        for row in rows:
            for node_id in (row["src"], row["dst"]):
                if node_id not in node_ids:
                    node_ids.append(node_id)
        links = []
        for node_id in node_ids[:20]:
            node = self.fabric.graph.node(node_id)
            if node is None:
                continue
            links.append(f"[[{self._entity_stem(node)}|{_link_text(node['name'])}]]")
        return links

    def _export_memories(self) -> int:
        changed = 0
        records = self.fabric.records.list_records(limit=100_000)
        for record in records:
            path = self.vault / "01-Memory" / f"{self._memory_stem(record)}.md"
            title = self._memory_title(record)
            related = self._entity_links_for(record["id"])
            sources = [source["raw_id"] for source in record.get("sources", [])]
            tags = ["bubba/memory", f"bubba/{record['kind']}"] + _safe_tags(
                record.get("tags") or []
            )
            front = _frontmatter(
                {
                    "title": title,
                    "tags": tags,
                    "aliases": [record["id"]],
                    "bubba_id": record["id"],
                    "kind": record["kind"],
                    "status": record["status"],
                    "confidence": round(float(record["confidence"]), 4),
                    "importance": round(float(record["importance"]), 4),
                    "created": record["created_at"],
                    "updated": record["updated_at"],
                    "revision": int(record["revision"]),
                    "source_count": len(sources),
                    "bubba_content_hash": sha256_text(normalize_text(record["content"])),
                    "bubba_note": True,
                }
            )
            body = [
                "",
                f"# {title}",
                "",
                CONTENT_START,
                _quote(record["content"]),
                CONTENT_END,
                "",
                "> [!info] Provenance",
                f"> Record `{record['id']}` · kind `{record['kind']}` · revision {record['revision']}",
                f"> Updated {record['updated_at']} · confidence {float(record['confidence']):.2f} "
                f"· importance {float(record['importance']):.2f}",
            ]
            if sources:
                body.append("> Sources: " + ", ".join(f"`{source[:12]}…`" for source in sources))
            else:
                body.append("> No raw source recorded (violates provenance).")
            if related:
                body.extend(["", "## Related entities", ""])
                body.extend(f"- {link}" for link in related)
            if record.get("summary") and record["summary"] not in record["content"]:
                summary, _ = defuse(record["summary"])
                body.extend(["", "## Summary", "", summary])
            body.extend(["", "## Tags", ""])
            body.append(" ".join(f"#{tag}" for tag in tags))
            body.append("")
            changed += 1 if self._write(path, front + "\n".join(body)) else 0
        return changed

    # -- entities -----------------------------------------------------------

    def _export_entities(self) -> int:
        changed = 0
        edges_by_node: dict[str, list[dict[str, Any]]] = {}
        for edge in self.fabric.graph.edges(limit=100_000):
            edges_by_node.setdefault(edge["src"], []).append(edge)
            edges_by_node.setdefault(edge["dst"], []).append(edge)
        nodes = self.fabric.graph.nodes(limit=100_000)
        for node in nodes:
            path = self.vault / "02-Entities" / f"{self._entity_stem(node)}.md"
            relations = []
            mentions: dict[str, str] = {}
            for edge in edges_by_node.get(node["id"], [])[:60]:
                other_id = edge["dst"] if edge["src"] == node["id"] else edge["src"]
                other = self.fabric.graph.node(other_id)
                if other is None:
                    continue
                other_link = f"[[{self._entity_stem(other)}|{_link_text(other['name'])}]]"
                if edge["src"] == node["id"]:
                    relations.append(f"- → `{edge['relation']}` {other_link}")
                else:
                    relations.append(f"- ← `{edge['relation']}` {other_link}")
                if edge.get("source_record"):
                    mentions[edge["source_record"]] = edge["source_record"]
            attributes = node.get("attributes") or {}
            tags = [
                "bubba/entity",
                f"bubba/entity/{_safe_tags([node['type']])[0] if _safe_tags([node['type']]) else 'thing'}",
            ]
            front = _frontmatter(
                {
                    "title": node["name"],
                    "tags": tags,
                    "aliases": list(node.get("aliases") or []),
                    "bubba_id": node["id"],
                    "bubba_node": True,
                    "type": node["type"],
                    "confidence": round(float(node["confidence"]), 4),
                    "degree": self.fabric.graph.degree(node["id"]),
                    "mentions": len(mentions),
                    "updated": node["updated_at"],
                }
            )
            body = [
                "",
                f"# {node['name']}",
                "",
                f"> [!abstract] {node['type'].title()} entity",
                f"> Confidence {float(node['confidence']):.2f} · "
                f"{self.fabric.graph.degree(node['id'])} relations",
            ]
            if attributes:
                body.extend(["", "## Attributes", "", "| Attribute | Value |", "|---|---|"])
                for key, value in list(attributes.items())[:40]:
                    rendered = (
                        value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
                    )
                    body.append(f"| {_link_text(str(key), 40)} | {rendered.replace('|', '/')} |")
            if relations:
                body.extend(["", "## Relations", ""])
                body.extend(relations)
            if mentions:
                body.extend(["", "## Mentioned by", ""])
                for record_id in list(mentions)[:40]:
                    record = self.fabric.records.get(record_id)
                    if record is None or record["tombstoned"]:
                        continue
                    stem = self._memory_stem(record)
                    body.append(f"- [[{stem}|{_link_text(self._memory_title(record))}]]")
            body.extend(["", "## Tags", ""])
            body.append(" ".join(f"#{tag}" for tag in tags))
            body.append("")
            changed += 1 if self._write(path, front + "\n".join(body)) else 0
        return changed

    # -- sessions -----------------------------------------------------------

    def _export_sessions(self) -> int:
        changed = 0
        for session in self.fabric.records.sessions():
            short = session["id"].split("_")[-1][:8]
            label = session.get("label") or f"Session {short}"
            path = self.vault / "03-Sessions" / f"ses-{safe_filename(label.lower(), 40)}-{short}.md"
            rows = self.fabric.records.list_records(limit=500, session_id=session["id"])
            front = _frontmatter(
                {
                    "title": label,
                    "tags": ["bubba/session"],
                    "bubba_id": session["id"],
                    "bubba_session": True,
                    "status": session["status"],
                    "started": session["started_at"],
                    "ended": session.get("ended_at"),
                    "records": len(rows),
                }
            )
            body = ["", f"# {label}", ""]
            body.append(f"> [!note] Session `{session['id']}`")
            body.append(f"> Status **{session['status']}** · started {session['started_at']}")
            if session.get("ended_at"):
                body.append(f"> Ended {session['ended_at']}")
            if rows:
                body.extend(["", "## Records", ""])
                for record in rows[:200]:
                    body.append(
                        f"- [[{self._memory_stem(record)}|{_link_text(self._memory_title(record))}]] "
                        f"`{record['kind']}`"
                    )
            body.append("")
            changed += 1 if self._write(path, front + "\n".join(body)) else 0
        return changed

    # -- contradictions -----------------------------------------------------

    def _export_contradictions(self) -> int:
        changed = 0
        rows = self.con.execute("SELECT * FROM contradiction ORDER BY created_at").fetchall()
        for row in rows:
            row = dict(row)
            short = row["id"].split("_")[-1][:8]
            path = self.vault / "06-Contradictions" / f"contradiction-{short}.md"
            assertions = []
            for assertion_id in (row["assertion_a"], row["assertion_b"]):
                assertion = self.con.execute(
                    "SELECT * FROM assertion WHERE id = ?", (assertion_id,)
                ).fetchone()
                if assertion is not None:
                    assertions.append(dict(assertion))
            front = _frontmatter(
                {
                    "title": f"{row['subject']} — {row['predicate']}",
                    "tags": ["bubba/contradiction"],
                    "bubba_id": row["id"],
                    "status": row["status"],
                    "subject": row["subject"],
                    "predicate": row["predicate"],
                    "created": row["created_at"],
                    "resolution": row.get("resolution"),
                }
            )
            body = ["", f"# Contradiction: {row['subject']}", ""]
            if row["status"] == "disputed":
                body.append("> [!warning] Disputed")
            else:
                body.append("> [!success] Resolved")
            body.append(f"> {row['subject']} · `{row['predicate']}` · **{row['status']}**")
            body.extend(["", "| Side | Value | Polarity | Record |", "|---|---|---|---|"])
            for assertion in assertions:
                record = self.fabric.records.get(assertion["record_id"])
                link = (
                    f"[[{self._memory_stem(record)}|{_link_text(self._memory_title(record))}]]"
                    if record is not None and not record["tombstoned"]
                    else "(record forgotten)"
                )
                polarity = "asserts" if int(assertion["polarity"]) > 0 else "denies"
                body.append(
                    f"| {polarity} | {assertion['object']} | {int(assertion['polarity']):+d} | {link} |"
                )
            if row.get("resolution"):
                body.extend(["", "## Resolution", "", row["resolution"]])
            body.extend(["", "## Tags", "", "#bubba/contradiction", ""])
            changed += 1 if self._write(path, front + "\n".join(body)) else 0
        return changed

    # -- project notes ------------------------------------------------------

    def _export_project_notes(self) -> int:
        changed = 0
        for relative, title in PROJECT_SOURCES:
            source = Path(self.fabric.config.root) / relative
            if not source.exists():
                continue
            raw = source.read_text(encoding="utf-8", errors="replace")
            _fields, body = _parse_frontmatter(raw)
            if not body.strip():
                body = raw
            path = self.vault / "05-Project" / f"{safe_filename(title.lower(), 60)}.md"
            front = _frontmatter(
                {
                    "title": title,
                    "tags": ["bubba/project"],
                    "bubba_project_note": True,
                    "source_path": relative,
                    "source_hash": sha256_text(raw),
                }
            )
            changed += 1 if self._write(path, front + "\n" + body.strip() + "\n") else 0
        return changed

    # -- bases, canvas, index ----------------------------------------------

    def _write_bases(self) -> int:
        base = """filters:
  or:
    - file.hasTag("bubba/memory")
    - file.hasTag("bubba/entity")
    - file.hasTag("bubba/session")
    - file.hasTag("bubba/contradiction")
    - file.hasTag("bubba/pass")
properties:
  note.kind:
    displayName: Kind
  note.status:
    displayName: Status
  note.confidence:
    displayName: Confidence
  note.importance:
    displayName: Importance
  note.updated:
    displayName: Updated
  note.records:
    displayName: Records
views:
  - type: table
    name: Memories
    filters:
      and:
        - file.hasTag("bubba/memory")
    order:
      - file.name
      - kind
      - status
      - confidence
      - importance
      - updated
    sort:
      - property: importance
        direction: DESC
  - type: table
    name: Disputed
    filters: 'status == "disputed"'
    order:
      - file.name
      - kind
      - confidence
      - updated
    sort:
      - property: updated
        direction: DESC
  - type: table
    name: Entities
    filters:
      and:
        - file.hasTag("bubba/entity")
    order:
      - file.name
      - type
      - degree
      - confidence
    sort:
      - property: degree
        direction: DESC
  - type: table
    name: Sessions
    filters:
      and:
        - file.hasTag("bubba/session")
    order:
      - file.name
      - status
      - records
      - started
    sort:
      - property: started
        direction: DESC
  - type: table
    name: Passes
    filters:
      and:
        - file.hasTag("bubba/pass")
    order:
      - file.name
      - status
      - records
      - started
    sort:
      - property: file.name
        direction: DESC
"""
        return 1 if self._write(self.vault / "Memory.base", base) else 0

    def _write_canvas(self) -> int:
        nodes_raw = self.fabric.graph.nodes(limit=200)
        degree = {node["id"]: self.fabric.graph.degree(node["id"]) for node in nodes_raw}
        top = sorted(nodes_raw, key=lambda node: degree[node["id"]], reverse=True)[:40]
        included = {node["id"] for node in top}
        node_ids: dict[str, str] = {}
        canvas_nodes = []
        for index, node in enumerate(top):
            node_ids[node["id"]] = blake2b_hex(f"canvas-node:{node['id']}".encode(), 8)
            canvas_nodes.append(
                {
                    "id": node_ids[node["id"]],
                    "type": "file",
                    "file": f"02-Entities/{self._entity_stem(node)}.md",
                    "x": (index % 5) * 340,
                    "y": 40 + (index // 5) * 220,
                    "width": 280,
                    "height": 120,
                    "color": "4",
                }
            )
        canvas_edges = []
        seen: set[str] = set()
        for edge in self.fabric.graph.edges(limit=2000):
            if edge["src"] not in included or edge["dst"] not in included:
                continue
            if edge["id"] in seen:
                continue
            seen.add(edge["id"])
            canvas_edges.append(
                {
                    "id": blake2b_hex(f"canvas-edge:{edge['id']}".encode(), 8),
                    "fromNode": node_ids[edge["src"]],
                    "fromSide": "right",
                    "toNode": node_ids[edge["dst"]],
                    "toSide": "left",
                    "label": edge["relation"],
                }
            )
        if not canvas_nodes:
            payload = {
                "nodes": [
                    {
                        "id": blake2b_hex(b"canvas-empty", 8),
                        "type": "text",
                        "text": "No entities yet. Run `bubba memory pass` after observing facts.",
                        "x": 0,
                        "y": 0,
                        "width": 420,
                        "height": 90,
                    }
                ],
                "edges": [],
            }
        else:
            payload = {"nodes": canvas_nodes, "edges": canvas_edges[:200]}
        return self._write_json_if_changed(self.vault / "Knowledge.canvas", payload)

    def _write_index(self) -> int:
        stats = self.fabric.records.stats()
        graph_stats = self.fabric.graph.stats()
        raw_stats = self.fabric.raw.stats()
        counts = {
            row["kind"]: int(row["n"])
            for row in self.con.execute(
                "SELECT kind, COUNT(*) AS n FROM memory_record WHERE tombstoned = 0 GROUP BY kind"
            ).fetchall()
        }
        passes = self.con.execute(
            "SELECT id, status, started_at, finished_at, stats FROM pass_run ORDER BY id DESC LIMIT 10"
        ).fetchall()
        sessions = self.fabric.records.sessions()[:8]
        project_notes = [
            (title, safe_filename(title.lower(), 60))
            for relative, title in PROJECT_SOURCES
            if (Path(self.fabric.config.root) / relative).exists()
        ]
        lines = [
            "---",
            'title: "Project Index"',
            "tags:",
            "  - bubba/index",
            "bubba_index: true",
            "---",
            "",
            "# Bubba AI — Project Index",
            "",
            "> [!abstract] Machine-maintained",
            "> This vault is regenerated by `bubba memory pass`. Statistics, memory, entity and pass",
            "> notes are written from the store. A memory note's fenced body is imported back into",
            "> the store on the next pass; everything outside the fence is generated.",
            "",
            "## Status",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Memory records | {stats['records']} |",
            f"| Disputed | {stats['disputed']} |",
            f"| Sessions | {stats['sessions']} |",
            f"| Procedures | {stats['procedures']} |",
            f"| Graph nodes | {graph_stats['nodes']} |",
            f"| Graph edges | {graph_stats['edges']} |",
            f"| Raw blobs | {raw_stats['blobs']} ({raw_stats['human']}) |",
            f"| Notes | {self.note_count()} |",
            "",
            "### Records by kind",
            "",
            "| Kind | Records |",
            "|---|---:|",
        ]
        for kind, count in sorted(counts.items()):
            lines.append(f"| {kind} | {count} |")
        lines.extend(["", "## Memory views", "", "![[Memory.base]]", ""])
        lines.extend(["## Knowledge graph", "", "- [[Knowledge.canvas]]", ""])
        lines.extend(["## Project documents", ""])
        for title, stem in project_notes:
            lines.append(f"- [[{stem}|{title}]]")
        lines.extend(["", "## Recent passes", ""])
        if passes:
            for row in passes:
                lines.append(
                    f"- [[pass-{int(row['id']):06d}]] — **{row['status']}** · {row['started_at']}"
                )
        else:
            lines.append("- No pass has run yet.")
        lines.extend(["", "## Sessions", ""])
        if sessions:
            for session in sessions:
                label = session.get("label") or session["id"]
                short = session["id"].split("_")[-1][:8]
                stem = f"ses-{safe_filename(label.lower(), 40)}-{short}"
                lines.append(f"- [[{stem}|{label}]] · {session['status']}")
        else:
            lines.append("- No sessions yet.")
        lines.extend(
            [
                "",
                "## How to edit",
                "",
                "1. Open a note under `01-Memory/`.",
                "2. Edit only the text between the `bubba:content` comments.",
                "3. Run `bubba memory pass` (or wait for the daemon). The edit becomes a new revision",
                "   with actor `human`, and the note is regenerated with fresh provenance.",
                "",
                "Entity, session, contradiction and pass notes are read-only mirrors.",
                "",
            ]
        )
        return self._write(self.vault / "00-Index" / "Project Index.md", "\n".join(lines))

    # -- passes -------------------------------------------------------------

    def _write_pass_note(self, sequence: int) -> int:
        row = self.con.execute("SELECT * FROM pass_run WHERE id = ?", (sequence,)).fetchone()
        if row is None:
            return 0
        stats = json.loads(row["stats"] or "{}")
        path = self.vault / "04-Passes" / f"pass-{sequence:06d}.md"
        front = _frontmatter(
            {
                "title": f"Memory pass {sequence}",
                "tags": ["bubba/pass"],
                "bubba_pass": True,
                "sequence": sequence,
                "status": row["status"],
                "started": row["started_at"],
                "finished": row["finished_at"],
                "records": int(stats.get("ingested", 0)),
            }
        )
        body = ["", f"# Memory pass {sequence}", ""]
        body.append(
            f"> [!{'success' if row['status'] == 'ok' else 'warning'}] Pass {row['status']}"
        )
        body.append(f"> {row['started_at']} → {row['finished_at']}")
        body.append(f"> Report: `{row['report_path']}`")
        body.extend(["", "| Step | Count |", "|---|---:|"])
        for key in (
            "ingested",
            "duplicates_skipped",
            "working_promoted",
            "sessions_summarized",
            "merged",
            "contradictions",
            "embeddings_refreshed",
            "assertions_synced",
            "importance_updated",
        ):
            body.append(f"| {key.replace('_', ' ')} | {stats.get(key, 0)} |")
        body.extend(["", f"Vault changes: {stats.get('vault', {}).get('changed', 0)} notes.", ""])
        body.append("[[Project Index]]")
        body.append("")
        return self._write(path, front + "\n".join(body))

    # -- stale cleanup ------------------------------------------------------

    def _remove_stale_notes(self) -> None:
        for path in (self.vault / "01-Memory").glob("*.md"):
            fields, _ = _parse_frontmatter(path.read_text(encoding="utf-8", errors="replace"))
            record_id = str(fields.get("bubba_id") or "")
            if not record_id:
                continue
            record = self.fabric.records.get(record_id)
            if record is None or record["tombstoned"]:
                path.unlink(missing_ok=True)
                continue
            if path.name != f"{self._memory_stem(record)}.md":
                path.unlink(missing_ok=True)
        for path in (self.vault / "02-Entities").glob("*.md"):
            fields, _ = _parse_frontmatter(path.read_text(encoding="utf-8", errors="replace"))
            node_id = str(fields.get("bubba_id") or "")
            if node_id and self.fabric.graph.node(node_id) is None:
                path.unlink(missing_ok=True)
