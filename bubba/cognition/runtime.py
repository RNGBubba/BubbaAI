"""Cognition runtime: the executable request path across the cognitive layer.

request -> cognitive router -> typed workspace -> memory/GraphRAG evidence ->
optional J-space handle. Every subsystem remains optional; a runtime with no
memory fabric still routes and builds a workspace, and J-space is read-only
unless an intervention is requested separately.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..util import sha256_text, write_json
from .cognitive_router import CognitiveDecision, CognitiveRouter
from .workspace import Workspace

if TYPE_CHECKING:  # the hooks module pulls torch, so keep it out of import time
    from .jspace.hooks import ActivationMonitor

LOG = logging.getLogger(__name__)

DEFAULT_JSPACE_REPORT_DIR = Path("reports") / "jspace"


class CognitionRuntime:
    def __init__(
        self,
        *,
        fabric: Any | None = None,
        router: CognitiveRouter | None = None,
        monitor: ActivationMonitor | None = None,
        model: Any | None = None,
        jspace_report_dir: str | Path | None = None,
    ) -> None:
        if monitor is not None and not callable(getattr(monitor, "capture", None)):
            raise TypeError(
                "monitor must be an ActivationMonitor (an object with a callable "
                f".capture); got {type(monitor).__name__}"
            )
        self.fabric = fabric
        self.router = router or CognitiveRouter()
        self.monitor = monitor
        self.model = model
        self.jspace_report_dir = (
            Path(jspace_report_dir) if jspace_report_dir is not None else DEFAULT_JSPACE_REPORT_DIR
        )
        # XL-05: the workspace built for the last request, so the serving layer
        # can render it into the prompt after the evidence block.
        self.last_workspace: Workspace | None = None

    def plan(
        self,
        query: str,
        *,
        session_id: str | None = None,
        **route_kwargs: Any,
    ) -> tuple[CognitiveDecision, Workspace]:
        decision = self.router.route(query, **route_kwargs)
        workspace = self.router.workspace(query, decision, session_id=session_id)
        return decision, workspace

    def _evidence(
        self,
        query: str,
        decision: CognitiveDecision,
        workspace: Workspace,
        *,
        force: bool,
        persist: bool,
    ) -> tuple[Any | None, str]:
        """Return ``(pack, reason)``; reason tells a caller why a pack is absent."""

        if self.fabric is None:
            return None, "no_fabric"
        if not decision.flags.use_memory and not force:
            return None, "router_skipped"
        graphrag = self.fabric.graphrag
        pack = (
            graphrag.retrieve(
                query, budget=decision.budget, reason=decision.reason, persist=persist
            )
            if decision.flags.use_graph
            else graphrag.vector_only(
                query, budget=decision.budget, reason=decision.reason, persist=persist
            )
        )
        workspace.add_evidence_pack(pack)
        for item in pack.items:
            payload = {
                "record_id": item.record_id,
                "kind": item.kind,
                "quote": item.quote,
                # The pack already resolved these; the workspace keeps them so a
                # later hop does not have to re-resolve the citation (XL-11).
                "source_ids": list(getattr(item, "source_ids", ()) or ()),
            }
            if item.kind == "graph":
                workspace.add("subgraph", payload, source="graphrag", confidence=item.confidence)
                # The same id in both slots, so the two vocabularies join (XL-09).
                workspace.add(
                    "active_concepts",
                    {**payload, "concept_id": item.record_id},
                    source="graphrag",
                    confidence=item.confidence,
                )
            elif item.kind in {"episodic", "semantic", "procedural", "associative", "raw"}:
                workspace.add(
                    "active_memories", payload, source="memory", confidence=item.confidence
                )
        return pack, ("ok" if pack.items else "no_items")

    def evidence(
        self,
        query: str,
        decision: CognitiveDecision,
        workspace: Workspace,
        *,
        force: bool = False,
        persist: bool = True,
    ) -> Any | None:
        """Return the evidence pack, or ``None``.

        ``None`` is ambiguous on purpose for old callers; use
        :meth:`evidence_with_reason` when the difference matters (XL-14).
        """

        pack, _reason = self._evidence(query, decision, workspace, force=force, persist=persist)
        return pack

    def evidence_with_reason(
        self,
        query: str,
        decision: CognitiveDecision,
        workspace: Workspace,
        *,
        force: bool = False,
        persist: bool = True,
    ) -> tuple[Any | None, str]:
        """Return ``(pack, reason)``.

        ``reason`` is one of ``ok``, ``no_items``, ``no_fabric`` or
        ``router_skipped``, so a caller can tell "nothing found" from "not tried".
        """

        return self._evidence(query, decision, workspace, force=force, persist=persist)

    def evidence_pack(
        self,
        query: str,
        *,
        session_id: str | None = None,
        force: bool = True,
        persist: bool = True,
        **route_kwargs: Any,
    ) -> Any | None:
        """Plan, retrieve and return the evidence pack for one query.

        This is the product entry point for memory-backed inference: the
        serving layer calls it, so the router, the workspace and the GraphRAG
        path run on a real request instead of only in tests. ``force`` keeps
        retrieval on when the caller explicitly asked for memory, even if the
        router would treat a short query as cheap.
        """

        decision, workspace = self.plan(query, session_id=session_id, **route_kwargs)
        pack = self.evidence(query, decision, workspace, force=force, persist=persist)
        self.last_workspace = workspace
        return pack

    def remember_turn(
        self,
        text: str,
        *,
        session_id: str | None = None,
        tags: Sequence[str] = ("chat",),
    ) -> dict[str, Any] | None:
        """Write one finished turn back to memory, or return None without a fabric."""

        if self.fabric is None:
            return None
        return self.fabric.observe(text, kind="episodic", tags=list(tags), session_id=session_id)

    def capture_jspace(
        self,
        prompt: str,
        *,
        model: Any | None = None,
        tokenizer: Any | None = None,
        input_ids: Any | None = None,
        positions: Sequence[int] | int | None = None,
        report_dir: str | Path | None = None,
    ) -> dict[str, Any] | None:
        """Capture J-space activations for one prompt and save the summary.

        This is the product entry point for J-space: the serving layer calls it
        when a request asks for a capture, so the monitor runs on a real request
        instead of only in tests. With a memory fabric the summary is also stored
        as an episodic record, so the capture can be retrieved and cited (XL-06).
        It returns ``None`` with a logged reason when no model, no tokenizer and
        no ``input_ids`` are available; it never raises for a missing optional
        subsystem.
        """

        model = model if model is not None else self.model
        monitor = self.monitor
        if monitor is None:
            if model is None:
                LOG.info("jspace capture skipped: no model is attached to the runtime")
                return None
            from .jspace.hooks import ActivationMonitor

            monitor = ActivationMonitor(model, max_layers=4)
        if input_ids is None:
            if tokenizer is None:
                LOG.info("jspace capture skipped: no tokenizer and no input_ids")
                return None
            import torch

            ids = tokenizer.encode(prompt, add_special_tokens=True)
            input_ids = torch.tensor([list(ids)])
        elif not hasattr(input_ids, "dim"):
            import torch

            input_ids = torch.tensor([list(input_ids)])

        capture = monitor.capture(input_ids, positions=positions)
        payload = capture.to_dict(include_states=False)
        payload["prompt_sha256"] = sha256_text(prompt)
        directory = Path(report_dir) if report_dir is not None else self.jspace_report_dir
        path = directory / f"{capture.input_sha256[:16]}.json"
        write_json(path, payload)
        summary: dict[str, Any] = {
            # The handle is the saved capture file, so a caller can reopen it
            # instead of receiving a shape record (JS-14).
            "handle": str(path),
            "path": str(path),
            "layers": list(payload["layer_indices"]),
            "positions": list(payload["positions"]),
            "input_sha256": payload["input_sha256"],
            "prompt_sha256": payload["prompt_sha256"],
        }
        if self.fabric is not None:
            # A capture that is never stored is invisible to retrieval (XL-06).
            model_name = str(getattr(model, "model_id", "") or type(model).__name__ or "monitor")
            outcome = self.fabric.observe(
                "jspace capture "
                f"{payload['prompt_sha256'][:16]}: {len(summary['layers'])} layer(s), "
                f"{len(summary['positions'])} position(s), handle {path.name}",
                kind="episodic",
                tags=["jspace", model_name, payload["prompt_sha256"][:16]],
            )
            if isinstance(outcome, dict):
                summary["record_id"] = outcome.get("record_id")
        return summary

    def unbounded_context(
        self,
        query: str,
        *,
        budgets: tuple[str, ...] = ("cheap", "standard", "deep"),
    ) -> dict[str, Any]:
        """Bounded-window loop over unbounded history (blueprint 7.13).

        It never loads all history into attention. It widens the cited evidence
        pack until the query terms are covered or the 256K budget is exhausted;
        at that point it reports the missing terms and the loaded raw ids.
        """

        if self.fabric is None:
            raise ValueError("unbounded context needs a memory fabric")
        if not str(query).strip():
            raise ValueError("query must not be empty")
        terms = {
            word.casefold() for word in str(query).split() if len(word.strip(".,;:!?()[]{}")) >= 3
        }
        tried: list[dict[str, Any]] = []
        pack = None
        missing: tuple[str, ...] = tuple(sorted(terms))
        for budget in budgets:
            graphrag = self.fabric.graphrag
            pack = graphrag.retrieve(
                query,
                budget=budget,
                reason="infinite-context loop: explicit widening beyond the default window",
            )
            # Only the retrieved text counts. The rendered header repeats the
            # query, so scanning it made every query look "answered" (GR-07).
            visible: set[str] = set()
            for item in pack.items:
                body = f"{item.quote} {item.summary or ''}"
                visible.update(word.casefold().strip(".,;:!?()[]{}\"'") for word in body.split())
            missing = tuple(sorted(term for term in terms if term not in visible))
            tried.append(
                {
                    "budget": budget,
                    "tokens": pack.tokens,
                    "items": len(pack.items),
                    "missing_terms": list(missing),
                }
            )
            if not missing:
                break
        status = "answered" if not missing else "insufficient"
        loaded_ids = [item.record_id for item in pack.items] if pack else []
        return {
            "status": status,
            "query": query,
            "budgets_tried": tried,
            "missing_terms": list(missing),
            "loaded_ids": loaded_ids,
            "pack": pack,
            "note": (
                "bounded active window; the missing evidence was not loaded"
                if status == "insufficient"
                else "evidence covers the query terms within the selected budget"
            ),
        }

    def run(
        self,
        query: str,
        *,
        session_id: str | None = None,
        input_ids: Any | None = None,
        **route_kwargs: Any,
    ) -> dict[str, Any]:
        decision, workspace = self.plan(query, session_id=session_id, **route_kwargs)
        pack = self.evidence(query, decision, workspace)
        if decision.flags.use_jspace and input_ids is not None:
            summary = self.capture_jspace(query, input_ids=input_ids)
            if summary is not None:
                workspace.add(
                    "jspace_handles",
                    summary,
                    source="jspace",
                    confidence=decision.confidence,
                )
        return {
            "decision": decision.to_dict(),
            "workspace": workspace,
            "pack": pack,
        }


__all__ = ["CognitionRuntime"]
