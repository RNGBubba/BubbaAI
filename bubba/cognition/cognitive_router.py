"""The rule-based cognitive router from blueprint section 7.11.

It extends the sequence-level 864-plan policy with the cognitive flags
(``use_memory``, ``use_graph``, ``use_jspace`` and friends) and the three
evidence budgets. This first implementation is deliberately rule-based: a
learned policy is only justified after an oracle set exists and this baseline
has been measured. Every decision is kept in memory (the last ``trace_limit``)
and, when ``trace_path`` is set, appended to a JSONL file with its reason and
cost.

The module does not import torch at import time. The plan type and feasibility
check live in the model package, so they are imported lazily inside ``route``;
the returned decision is plain JSON-compatible data.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from ..budgets import BUDGET_TOKENS
from ..util import append_jsonl, now_iso

RETRIEVAL_TASKS = frozenset({"research", "analysis", "coding", "long_context", "multi_hop"})
REASONING_TASKS = frozenset({"reasoning", "math", "planning", "coding"})
DEFAULT_CAPABILITIES = frozenset({"memory", "graph", "jspace"})

# A rule table, not a learned classifier: there is no trained base to learn
# from, so the honest implementation is an ordered list of keyword rules. The
# first matching rule wins; a query that matches nothing is a plain chat turn.
TASK_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "long_context",
        (
            "whole document",
            "entire document",
            "full text",
            "all of the",
            "dossier",
            "256k",
            "262k",
            "whole file",
        ),
    ),
    (
        "math",
        (
            "calculate",
            "solve",
            "equation",
            "integral",
            "derivative",
            "percent",
            "arithmetic",
        ),
    ),
    (
        "coding",
        (
            "code",
            "function",
            "bug",
            "traceback",
            "python",
            "compile",
            "refactor",
            "unit test",
        ),
    ),
    ("planning", ("plan", "roadmap", "milestone", "schedule", "next steps")),
    (
        "multi_hop",
        ("compare", "relationship", "connect", "between", "both of"),
    ),
    (
        "research",
        ("find", "search", "look up", "source", "cite", "evidence", "records"),
    ),
    ("analysis", ("analyse", "analyze", "review", "assess", "evaluate", "why")),
    ("reasoning", ("reason", "therefore", "infer", "deduce", "prove")),
)


def classify_task(query: str) -> str:
    """Classify a query with the rule table; ``chat`` when no rule matches.

    This is deliberately a keyword table. A learned router would be a claim
    with no evidence until a trained base and an oracle set exist.
    """

    text = str(query or "").casefold()
    if not text.strip():
        raise ValueError("query must not be empty")
    for task, keywords in TASK_RULES:
        if any(keyword in text for keyword in keywords):
            return task
    return "chat"


@dataclass(frozen=True)
class CognitiveFlags:
    use_memory: bool = False
    use_graph: bool = False
    use_jspace: bool = False

    def to_dict(self) -> dict[str, bool]:
        return asdict(self)


@dataclass(frozen=True)
class CognitiveDecision:
    plan: dict[str, Any]
    budget: str
    budget_tokens: int
    flags: CognitiveFlags
    reason: str
    estimated_cost: float
    confidence: float
    # `applied` is only True after `apply_to()` hands the plan to a target that
    # applies it (N-AI-02). A routed decision has not configured anything.
    applied: bool = False
    applied_by: str = ""
    advisory_fields: tuple[str, ...] = ()
    advisory_reason: str = ""
    created_at: str = field(default_factory=now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan": self.plan,
            "budget": self.budget,
            "budget_tokens": self.budget_tokens,
            "flags": self.flags.to_dict(),
            "reason": self.reason,
            "estimated_cost": self.estimated_cost,
            "confidence": self.confidence,
            "applied": self.applied,
            "applied_by": self.applied_by,
            "advisory_fields": list(self.advisory_fields),
            "advisory_reason": self.advisory_reason,
            "created_at": self.created_at,
        }

    def apply_to(self, target: Any, *, caller: str = "") -> CognitiveDecision:
        """Hand the plan to ``target`` and return a decision that is applied.

        The target must expose ``apply_plan(plan)``. That call is the only thing
        that makes ``applied`` true, so a caller can trust it (N-AI-02). The
        routed decision is frozen, so this returns a new object.
        """

        hook = getattr(target, "apply_plan", None)
        if not callable(hook):
            raise TypeError(
                f"{type(target).__name__} cannot apply a plan: it has no callable 'apply_plan'"
            )
        hook(dict(self.plan))
        name = caller or type(target).__name__
        return replace(
            self,
            applied=True,
            applied_by=name,
            advisory_reason=f"applied by {name}",
        )


class CognitiveRouter:
    """Choose a feasible plan, a budget and the cognitive subsystems to use."""

    def __init__(
        self,
        trace_limit: int = 256,
        capabilities: Iterable[str] = DEFAULT_CAPABILITIES,
        trace_path: str | Path | None = None,
    ) -> None:
        if trace_limit < 1:
            raise ValueError("trace_limit must be positive")
        self.trace_limit = int(trace_limit)
        self.capabilities = frozenset(str(name) for name in capabilities)
        self.trace: list[dict[str, Any]] = []
        self.trace_path = Path(trace_path) if trace_path is not None else None

    def route(
        self,
        query: str,
        *,
        prompt_tokens: int = 0,
        task: str | None = None,
        needs_retrieval: bool = False,
        deep_reason: str | None = None,
        cross_session: bool = False,
        jspace: bool = False,
        sparse: bool = False,
        supports_sparse: bool = True,
        streaming: bool = False,
        available_kernels: Iterable[str] = (),
        has_engram: bool = False,
        has_moe: bool = False,
        has_byte_frontend: bool = False,
        max_loop_depth: int = 1,
        confidence: float = 0.6,
    ) -> CognitiveDecision:
        if not str(query).strip():
            raise ValueError("query must not be empty")
        if int(prompt_tokens) < 0:
            raise ValueError("prompt_tokens must be non-negative")
        if int(max_loop_depth) < 1:
            raise ValueError("max_loop_depth must be at least 1")
        if not 0.0 <= float(confidence) <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        if task is None or str(task).strip().lower() in {"", "auto"}:
            task = classify_task(query)
        else:
            task = str(task).strip().lower()

        if prompt_tokens > 32_768 and not deep_reason:
            raise ValueError(
                "a prompt above 32,768 tokens needs a deep budget and an explicit reason"
            )
        if deep_reason is not None and not str(deep_reason).strip():
            raise ValueError("deep_reason must not be blank")
        if prompt_tokens > 32_768 or deep_reason is not None:
            budget = "deep"
        elif needs_retrieval or prompt_tokens > 2048 or task in RETRIEVAL_TASKS:
            budget = "standard"
        else:
            budget = "cheap"

        memory_available = "memory" in self.capabilities
        graph_available = "graph" in self.capabilities
        jspace_available = "jspace" in self.capabilities
        use_memory = bool(
            memory_available and (needs_retrieval or cross_session or budget != "cheap")
        )
        use_graph = bool(
            graph_available
            and use_memory
            and (task in {"research", "analysis", "multi_hop"} or budget == "deep" or cross_session)
        )
        flags = CognitiveFlags(
            use_memory=use_memory,
            use_graph=use_graph,
            use_jspace=bool(jspace_available and jspace),
        )

        # Imported lazily so the cognition package stays usable without torch.
        from ..modeling.router import Plan, feasible_plans

        kernels = [
            str(name)
            for name in available_kernels
            if str(name) in {"gdn", "mamba3", "rwkv7", "retnet", "lstm"}
        ]
        kernel = kernels[0] if streaming and kernels else "none"
        loop_depth = (
            2 if task in REASONING_TASKS and budget != "cheap" and max_loop_depth >= 2 else 1
        )
        loop_depth = min(loop_depth, int(max_loop_depth))
        sparse = bool(sparse and supports_sparse)
        candidate = Plan(
            kernel=kernel,
            loop_depth=loop_depth,
            engram=bool(has_engram and budget != "cheap"),
            moe=bool(has_moe and budget != "cheap"),
            attention_mode="sparse" if sparse else "causal",
            byte_frontend=bool(has_byte_frontend and task in {"noisy", "multilingual"}),
            budget=budget,
        )
        feasible = feasible_plans(
            available_kernels=kernels,
            has_engram=has_engram,
            has_moe=has_moe,
            has_byte_frontend=has_byte_frontend,
            supports_sparse=supports_sparse,
            max_loop_depth=max_loop_depth,
        )
        reason_parts = [
            f"task={task}",
            f"prompt_tokens={int(prompt_tokens)}",
            f"budget={budget}",
        ]
        if candidate not in feasible:
            # A checkpoint that lacks a requested family gets the feasible core
            # plan rather than a plan it cannot execute.
            candidate = Plan(
                kernel="none",
                loop_depth=1,
                engram=False,
                moe=False,
                attention_mode="causal",
                byte_frontend=False,
                budget=budget,
            )
            reason_parts.append("fell back to the feasible core plan")
        if sparse and not supports_sparse:
            reason_parts.append("sparse attention unsupported; using causal attention")
        if needs_retrieval:
            reason_parts.append("retrieval requested")
        if cross_session:
            reason_parts.append("cross-session")
        if deep_reason:
            reason_parts.append(f"deep reason: {str(deep_reason).strip()}")
        advisory_fields = [
            name
            for name, value, default in (
                ("kernel", candidate.kernel, "none"),
                ("loop_depth", candidate.loop_depth, 1),
                ("engram", candidate.engram, False),
                ("moe", candidate.moe, False),
                ("attention_mode", candidate.attention_mode, "causal"),
                ("byte_frontend", candidate.byte_frontend, False),
            )
            if value != default
        ]
        # Routing chooses a plan; it does not configure a model. `applied` stays
        # false until someone calls `apply_to` on a target that can take it
        # (N-AI-02).
        not_applied_reason = "not applied: no model was configured; call apply_to(model)"
        if advisory_fields:
            not_applied_reason += "; advisory fields: " + ", ".join(advisory_fields)
        decision = CognitiveDecision(
            plan=asdict(candidate),
            budget=budget,
            budget_tokens=BUDGET_TOKENS[budget],
            flags=flags,
            reason="; ".join(reason_parts),
            estimated_cost=float(BUDGET_TOKENS[budget]),
            confidence=float(confidence),
            applied=False,
            applied_by="",
            advisory_fields=tuple(advisory_fields),
            advisory_reason=not_applied_reason,
        )
        self.trace.append(decision.to_dict())
        if len(self.trace) > self.trace_limit:
            del self.trace[: len(self.trace) - self.trace_limit]
        if self.trace_path is not None:
            append_jsonl(self.trace_path, decision.to_dict())
        return decision

    def workspace(self, task: str, decision: CognitiveDecision, *, session_id: str | None = None):
        from .workspace import Workspace

        workspace = Workspace(
            task=task,
            session_id=session_id,
            plan=dict(decision.plan),
            budget=decision.budget_tokens,
            confidence=decision.confidence,
        )
        workspace.add_trace(
            "route",
            source="cognitive_router",
            budget=decision.budget,
            reason=decision.reason,
            flags=decision.flags.to_dict(),
            estimated_cost=decision.estimated_cost,
        )
        return workspace


__all__ = [
    "BUDGET_TOKENS",
    "CognitiveDecision",
    "CognitiveFlags",
    "CognitiveRouter",
    "DEFAULT_CAPABILITIES",
    "TASK_RULES",
    "classify_task",
]
