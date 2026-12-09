"""The typed workspace: one serializable blackboard per cognitive task.

Every slot value carries its own source, timestamp and confidence, so a later
reader can tell a model guess from a cited memory. Subsystems write through
``add``/``add_trace`` rather than reaching into each other's globals. The object
contains no tensors and imports no torch: it can be logged, replayed or handed
to another process as JSON.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from ..util import now_iso

SLOT_NAMES: tuple[str, ...] = (
    "active_concepts",
    "active_memories",
    "subgraph",
    "evidence",
    "jspace_handles",
    "predictions",
    "open_questions",
)

# Filled only by subsystems that are not on the request path yet: a J-space
# capture and a predictor. A reader must treat these as advisory, not as
# evidence (XL-13).
ADVISORY_SLOTS: tuple[str, ...] = ("jspace_handles", "predictions")


def _check_confidence(value: float) -> float:
    confidence = float(value)
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be in [0, 1]")
    return confidence


@dataclass(frozen=True)
class SlotEntry:
    value: Any
    source: str
    timestamp: str = field(default_factory=now_iso)
    confidence: float = 0.5

    def __post_init__(self) -> None:
        if not str(self.source).strip():
            raise ValueError("a slot entry needs a source")
        object.__setattr__(self, "source", str(self.source).strip())
        object.__setattr__(self, "confidence", _check_confidence(self.confidence))

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "source": self.source,
            "timestamp": self.timestamp,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SlotEntry:
        return cls(
            value=data["value"],
            source=data["source"],
            timestamp=data.get("timestamp") or now_iso(),
            confidence=data.get("confidence", 0.5),
        )


@dataclass
class Workspace:
    task: str
    session_id: str | None = None
    plan: dict[str, Any] = field(default_factory=dict)
    budget: int = 0
    active_concepts: list[SlotEntry] = field(default_factory=list)
    active_memories: list[SlotEntry] = field(default_factory=list)
    subgraph: list[SlotEntry] = field(default_factory=list)
    evidence: list[SlotEntry] = field(default_factory=list)
    jspace_handles: list[SlotEntry] = field(default_factory=list)
    predictions: list[SlotEntry] = field(default_factory=list)
    open_questions: list[SlotEntry] = field(default_factory=list)
    confidence: float = 0.5
    trace: list[dict[str, Any]] = field(default_factory=list)
    created_at: str = field(default_factory=now_iso)
    updated_at: str = field(default_factory=now_iso)

    def __post_init__(self) -> None:
        if not str(self.task).strip():
            raise ValueError("workspace task must not be empty")
        self.task = str(self.task).strip()
        if int(self.budget) < 0:
            raise ValueError("budget must be non-negative")
        self.budget = int(self.budget)
        self.confidence = _check_confidence(self.confidence)

    # -- slots --------------------------------------------------------------
    def add(
        self,
        slot: str,
        value: Any,
        *,
        source: str,
        confidence: float = 0.5,
    ) -> SlotEntry:
        if slot not in SLOT_NAMES:
            raise ValueError(f"unknown workspace slot {slot!r}; choose from {SLOT_NAMES}")
        entry = SlotEntry(value=value, source=source, confidence=confidence, timestamp=now_iso())
        getattr(self, slot).append(entry)
        self.updated_at = now_iso()
        return entry

    def values(self, slot: str) -> list[Any]:
        if slot not in SLOT_NAMES:
            raise ValueError(f"unknown workspace slot {slot!r}; choose from {SLOT_NAMES}")
        return [entry.value for entry in getattr(self, slot)]

    def add_evidence_pack(self, pack: Any, *, source: str = "memory") -> int:
        """Mirror an evidence pack's cited items into the workspace."""

        count = 0
        for item in getattr(pack, "items", ()):
            payload = item.to_dict() if hasattr(item, "to_dict") else dict(item)
            confidence = float(payload.get("confidence", 0.5))
            self.add("evidence", payload, source=source, confidence=confidence)
            count += 1
        if count:
            self.add_trace("evidence_pack", source=source, items=count)
        return count

    # -- rendering ----------------------------------------------------------
    def render(self, max_evidence: int = 5) -> str:
        """Render the workspace as a short block a prompt or a UI can show.

        This is the reader the workspace was missing (XL-05, XL-13): the plan,
        the concepts and the cited evidence, each with its source.
        """

        lines = [f"task: {self.task}", f"budget: {self.budget}"]
        if self.plan:
            plan = ", ".join(f"{key}={value}" for key, value in sorted(self.plan.items()))
            lines.append(f"plan: {plan}")
        if self.active_concepts:
            concepts = ", ".join(str(entry.value) for entry in self.active_concepts[:10])
            lines.append(f"concepts: {concepts}")
        for entry in self.evidence[: max(0, int(max_evidence))]:
            payload = entry.value if isinstance(entry.value, dict) else {}
            quote = str(payload.get("quote") or payload.get("summary") or "").strip()
            record_id = payload.get("record_id") or "?"
            if quote:
                lines.append(f"- [{record_id}] {quote[:200]} (confidence {entry.confidence:.2f})")
        if self.open_questions:
            lines.append(
                "open questions: "
                + "; ".join(str(entry.value) for entry in self.open_questions[:5])
            )
        return "\n".join(lines)

    # -- trace --------------------------------------------------------------
    def add_trace(self, event: str, *, source: str, **fields: Any) -> dict[str, Any]:
        if not str(event).strip():
            raise ValueError("trace event must not be empty")
        if not str(source).strip():
            raise ValueError("trace source must not be empty")
        record = {
            "event": str(event).strip(),
            "source": str(source).strip(),
            "timestamp": now_iso(),
            **fields,
        }
        self.trace.append(record)
        self.updated_at = record["timestamp"]
        return record

    # -- serialization ------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        payload = {
            "task": self.task,
            "session_id": self.session_id,
            "plan": self.plan,
            "budget": self.budget,
            "active_concepts": [entry.to_dict() for entry in self.active_concepts],
            "active_memories": [entry.to_dict() for entry in self.active_memories],
            "subgraph": [entry.to_dict() for entry in self.subgraph],
            "evidence": [entry.to_dict() for entry in self.evidence],
            "jspace_handles": [entry.to_dict() for entry in self.jspace_handles],
            "predictions": [entry.to_dict() for entry in self.predictions],
            "open_questions": [entry.to_dict() for entry in self.open_questions],
            "confidence": self.confidence,
            "trace": list(self.trace),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }
        # Validate before handing the payload to another subsystem.
        json.dumps(payload)
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Workspace:
        workspace = cls(
            task=data["task"],
            session_id=data.get("session_id"),
            plan=dict(data.get("plan") or {}),
            budget=int(data.get("budget") or 0),
            confidence=data.get("confidence", 0.5),
            trace=list(data.get("trace") or []),
            created_at=data.get("created_at") or now_iso(),
            updated_at=data.get("updated_at") or now_iso(),
        )
        for slot in SLOT_NAMES:
            setattr(
                workspace,
                slot,
                [SlotEntry.from_dict(entry) for entry in data.get(slot, [])],
            )
        return workspace

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> Workspace:
        return cls.from_dict(json.loads(text))

    def summary(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "session_id": self.session_id,
            "plan": self.plan,
            "budget": self.budget,
            "slot_counts": {slot: len(getattr(self, slot)) for slot in SLOT_NAMES},
            "confidence": self.confidence,
            "advisory_slots": list(ADVISORY_SLOTS),
            "trace_events": len(self.trace),
            "updated_at": self.updated_at,
        }


__all__ = ["ADVISORY_SLOTS", "SLOT_NAMES", "SlotEntry", "Workspace"]
