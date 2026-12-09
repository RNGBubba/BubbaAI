"""The ``bubba`` command line. The memory commands work without torch/CUDA."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from .cognition.memory import daemon as daemon_module
from .cognition.memory.api import VERSION, open_memory
from .cognition.memory.bench import run_benchmark
from .cognition.memory.mcp_server import serve
from .log import configure, get_logger

LOG = get_logger("cli")


def _read_text(args: argparse.Namespace) -> str:
    if getattr(args, "text", None):
        return args.text
    if getattr(args, "file", None):
        return Path(args.file).read_text(encoding="utf-8")
    raise SystemExit("provide TEXT or --file PATH")


def _load_list(path: str | None) -> list[dict[str, Any]]:
    if not path:
        return []
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise SystemExit(f"{path} must contain a JSON list")
    return payload


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))


def _cmd_observe(args: argparse.Namespace) -> int:
    fabric = open_memory(args.root)
    try:
        result = fabric.observe(
            _read_text(args),
            kind=args.kind,
            tags=args.tag or (),
            facts=_load_list(args.facts),
            entities=_load_list(args.entities),
            relations=_load_list(args.relations),
            session_id=args.session,
            confidence=args.confidence,
            summary=args.summary,
            extract=args.extract,
        )
    finally:
        fabric.close()
    if args.json:
        _print_json(result)
    else:
        state = "created" if result["created"] else "duplicate"
        print(f"{state} {result['record_id']} raw={result['raw_id'][:12]}…")
        print(
            f"assertions={len(result['assertions'])} nodes={len(result['nodes'])} "
            f"edges={len(result['edges'])} session={result['session_id']}"
        )
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    fabric = open_memory(args.root)
    try:
        hits = fabric.search(args.query, limit=args.limit, kinds=args.kind)
    finally:
        fabric.close()
    if args.json:
        _print_json(hits)
    else:
        if not hits:
            print("no hits")
        for hit in hits:
            summary = (hit["summary"] or hit["content"]).replace("\n", " ")[:100]
            print(
                f"{hit['score']:.5f}  {hit['kind']:<10} {hit['record_id']}  "
                f"[{','.join(hit['channels'])}]  {summary}"
            )
    return 0


def _cmd_evidence(args: argparse.Namespace) -> int:
    fabric = open_memory(args.root)
    try:
        payload = fabric.evidence(
            args.query,
            budget=args.budget,
            reason=args.reason,
            max_tokens=args.max_tokens,
            include_graph=not args.no_graph,
        )
    finally:
        fabric.close()
    if args.json:
        _print_json(payload)
    else:
        print(payload["rendered"])
        print(
            f"\n# {len(payload['items'])} items, {payload['tokens']} tokens, "
            f"confidence {payload['confidence']:.2f}",
            file=sys.stderr,
        )
    return 0


def _cmd_pass(args: argparse.Namespace) -> int:
    fabric = open_memory(args.root)
    try:
        report = fabric.pass_(reason=args.reason)
    finally:
        fabric.close()
    if args.json:
        _print_json(report)
    else:
        stats = report["stats"]
        print(
            f"pass {report['pass']}: {report['status']} "
            f"({report['started_at']} -> {report['finished_at']})"
        )
        for key in (
            "ingested",
            "merged",
            "contradictions",
            "embeddings_refreshed",
            "sessions_summarized",
            "working_promoted",
        ):
            print(f"  {key}: {stats.get(key)}")
        vault = stats.get("vault") or {}
        print(
            f"  vault: {vault.get('changed')} notes changed, {vault.get('imported')} edits imported"
        )
        print(f"  report: {stats.get('report')}")
        print(f"  integrity: {'PASS' if stats.get('integrity_ok') else 'FAIL'}")
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    fabric = open_memory(args.root)
    try:
        payload = fabric.stats()
    finally:
        fabric.close()
    _print_json(payload)
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    fabric = open_memory(args.root)
    try:
        payload = fabric.audit()
    finally:
        fabric.close()
    _print_json(payload)
    return 0 if payload["ok"] else 1


def _cmd_forget(args: argparse.Namespace) -> int:
    fabric = open_memory(args.root)
    try:
        payload = fabric.forget(args.record_id, reason=args.reason, purge_raw=not args.keep_raw)
    finally:
        fabric.close()
    _print_json(payload)
    return 0 if payload["audit"]["ok"] else 1


def _cmd_edit(args: argparse.Namespace) -> int:
    fabric = open_memory(args.root)
    try:
        content = _read_text(args) if (args.text or args.file) else None
        payload = fabric.edit(
            args.record_id,
            content=content,
            summary=args.summary,
            reason=args.reason,
        )
    finally:
        fabric.close()
    _print_json(payload)
    return 0


def _cmd_session(args: argparse.Namespace) -> int:
    fabric = open_memory(args.root)
    try:
        if args.session_command == "start":
            session_id = fabric.start_session(label=args.label or "cli")
            print(session_id)
        else:
            fabric.end_session(args.session_id)
            print(f"ended {args.session_id}")
    finally:
        fabric.close()
    return 0


def _cmd_vault(args: argparse.Namespace) -> int:
    fabric = open_memory(args.root)
    try:
        payload = fabric.export_vault()
    finally:
        fabric.close()
    _print_json(payload)
    return 0


def _cmd_inbox(args: argparse.Namespace) -> int:
    fabric = open_memory(args.root)
    try:
        payload = fabric.ingest_inbox()
    finally:
        fabric.close()
    _print_json(payload)
    return 0 if not payload["errors"] else 1


def _cmd_mcp(args: argparse.Namespace) -> int:
    fabric = open_memory(args.root)
    try:
        serve(fabric)
    finally:
        fabric.close()
    return 0


def _cmd_daemon(args: argparse.Namespace) -> int:
    payload = daemon_module.run(interval=args.interval, once=args.once)
    _print_json(payload)
    return 0 if payload.get("status") in ("ok", "stopped") else 1


def _cmd_bench(args: argparse.Namespace) -> int:
    payload = run_benchmark(keep=args.keep)
    if args.json:
        _print_json(payload)
    else:
        print(f"memory benchmark: {'PASS' if payload['ok'] else 'FAIL'}")
        for name, passed in payload["checks"].items():
            print(f"  {'PASS' if passed else 'FAIL'}  {name}")
        metrics = payload["metrics"]
        print(
            f"  records={metrics['records']} notes={metrics['vault_notes']} "
            f"search p50={metrics['search_p50_ms']:.2f}ms p95={metrics['search_p95_ms']:.2f}ms "
            f"elapsed={metrics['elapsed_seconds']:.2f}s"
        )
        print(f"  report: {payload['report']}")
    return 0 if payload["ok"] else 1


def _cmd_version(args: argparse.Namespace) -> int:
    print(f"bubba {VERSION}")
    return 0


def _open_fabric_for(store_dir: str | None):
    """Open the fabric for ``--memory-store`` or the default checkout store."""

    if not store_dir:
        return open_memory()
    from .cognition.memory import MemoryConfig, MemoryFabric

    store = Path(store_dir).resolve()
    root = store.parent
    return MemoryFabric(
        MemoryConfig(
            root=root,
            store=store,
            vault=root / "vault",
            inbox=root / "inbox",
            reports=root / "reports",
            db_path=store / "memory.sqlite3",
        )
    )


def _cmd_ask(args: argparse.Namespace) -> int:
    """Retrieve cited evidence for a question, and answer it when a model is given."""

    from .cognition.runtime import CognitionRuntime

    fabric = _open_fabric_for(args.memory_store)
    try:
        # A query verb must not write: no evidence-pack row, no access bump.
        pack = CognitionRuntime(fabric=fabric).evidence_pack(
            args.question, force=True, persist=False
        )
        items = list(getattr(pack, "items", []) or [])
        payload: dict[str, Any] = {
            "question": args.question,
            "pack_id": getattr(pack, "id", None),
            "items": len(items),
            "tokens": getattr(pack, "tokens", 0),
            "citations": [item.record_id for item in items],
            "prompt_block": pack.prompt_block() if pack is not None else None,
            "answer": None,
        }
        if args.model:
            from .serving.backend import TransformersBackend

            backend = TransformersBackend(args.model, device=args.device)
            result = backend.generate(
                payload["prompt_block"] or args.question, max_tokens=args.max_tokens
            )
            payload["answer"] = result.text
    finally:
        fabric.close()
    if args.json:
        _print_json(payload)
        return 0
    if payload["answer"] is not None:
        print(payload["answer"])
    elif payload["prompt_block"]:
        print(payload["prompt_block"])
    print(
        f"# {payload['items']} items, {payload['tokens']} tokens; "
        f"citations: {', '.join(payload['citations']) or 'none'}",
        file=sys.stderr,
    )
    if payload["answer"] is None:
        print("# no --model given: evidence only, no generation", file=sys.stderr)
    return 0


def _cmd_route(args: argparse.Namespace) -> int:
    from .cognition.cognitive_router import CognitiveRouter

    decision = CognitiveRouter().route(args.query, task=args.task, needs_retrieval=args.retrieval)
    _print_json(decision.to_dict())
    return 0


def _cmd_jspace(args: argparse.Namespace) -> int:
    from .cognition.runtime import CognitionRuntime

    capture = getattr(CognitionRuntime(), "capture_jspace", None)
    if capture is None:
        print(
            "jspace capture is not available in this build: CognitionRuntime has no "
            "capture_jspace(); the lens and hooks are reachable only from Python",
            file=sys.stderr,
        )
        return 2
    try:
        payload = capture(args.prompt)
    except Exception as exc:  # noqa: BLE001
        LOG.exception("jspace capture failed")
        print(f"jspace capture failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if payload is None:
        print(
            "jspace capture returned nothing: the runtime has no model attached "
            "(pass a model-backed runtime from Python)",
            file=sys.stderr,
        )
        return 2
    _print_json(payload if isinstance(payload, dict) else {"capture": str(payload)})
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bubba", description="Bubba AI memory and model tools")
    parser.add_argument("--root", default=None, help="project root (default: this checkout)")
    # The scheduler calls `bubba <verb> --json`; accept it before the verb too
    # (audit R-10: .vault-sync.json recorded `unrecognized arguments: --json`).
    parser.add_argument(
        "--json",
        dest="json_global",
        action="store_true",
        help="print JSON for any subcommand that supports it",
    )
    parser.add_argument("--version", action="version", version=f"bubba {VERSION}")
    sub = parser.add_subparsers(dest="command", required=True)

    memory = sub.add_parser("memory", help="the persistent machine memory")
    mem = memory.add_subparsers(dest="memory_command", required=True)

    observe = mem.add_parser("observe", help="store an observation with provenance")
    observe.add_argument("text", nargs="?", help="observation text")
    observe.add_argument("--file")
    observe.add_argument("--kind", default="episodic")
    observe.add_argument("--tag", action="append")
    observe.add_argument("--facts", help="JSON file: list of facts")
    observe.add_argument("--entities", help="JSON file: list of entities")
    observe.add_argument("--relations", help="JSON file: list of relations")
    observe.add_argument("--session")
    observe.add_argument("--confidence", type=float, default=0.5)
    observe.add_argument("--summary")
    observe.add_argument(
        "--extract", action="store_true", help="also extract simple is/is-not facts"
    )
    observe.add_argument("--json", action="store_true")
    observe.set_defaults(handler=_cmd_observe)

    search = mem.add_parser("search", help="hybrid lexical + vector search")
    search.add_argument("query")
    search.add_argument("--limit", type=int, default=20)
    search.add_argument("--kind", action="append")
    search.add_argument("--json", action="store_true")
    search.set_defaults(handler=_cmd_search)

    evidence = mem.add_parser("evidence", help="build a cited evidence pack")
    evidence.add_argument("query")
    evidence.add_argument("--budget", choices=["cheap", "standard", "deep"], default="standard")
    evidence.add_argument("--reason")
    evidence.add_argument("--max-tokens", type=int)
    evidence.add_argument("--no-graph", action="store_true")
    evidence.add_argument("--json", action="store_true")
    evidence.set_defaults(handler=_cmd_evidence)

    pass_parser = mem.add_parser("pass", help="run a consolidation pass")
    pass_parser.add_argument("--reason", default="manual")
    pass_parser.add_argument("--json", action="store_true")
    pass_parser.set_defaults(handler=_cmd_pass)

    stats = mem.add_parser("stats", help="store statistics")
    stats.set_defaults(handler=_cmd_stats)

    audit = mem.add_parser("audit", help="run integrity checks")
    audit.set_defaults(handler=_cmd_audit)

    forget = mem.add_parser("forget", help="tombstone a record and purge its raw bytes")
    forget.add_argument("record_id")
    forget.add_argument("--reason", default="forget")
    forget.add_argument("--keep-raw", action="store_true")
    forget.set_defaults(handler=_cmd_forget)

    edit = mem.add_parser("edit", help="create a new revision")
    edit.add_argument("record_id")
    edit.add_argument("--text")
    edit.add_argument("--file")
    edit.add_argument("--summary")
    edit.add_argument("--reason", default="edit")
    edit.set_defaults(handler=_cmd_edit)

    session = mem.add_parser("session", help="start or end a session")
    session_sub = session.add_subparsers(dest="session_command", required=True)
    session_start = session_sub.add_parser("start")
    session_start.add_argument("--label")
    session_start.set_defaults(handler=_cmd_session)
    session_end = session_sub.add_parser("end")
    session_end.add_argument("session_id")
    session_end.set_defaults(handler=_cmd_session)

    vault = mem.add_parser("vault", help="mirror the store to the Obsidian vault")
    vault_sub = vault.add_subparsers(dest="vault_command", required=True)
    vault_sync = vault_sub.add_parser("sync")
    vault_sync.set_defaults(handler=_cmd_vault)

    inbox = mem.add_parser("inbox", help="ingest files from the inbox")
    inbox.set_defaults(handler=_cmd_inbox)

    mcp = mem.add_parser("mcp", help="serve the memory as MCP tools over stdio")
    mcp.set_defaults(handler=_cmd_mcp)

    daemon = mem.add_parser("daemon", help="run a consolidation pass on an interval")
    daemon.add_argument("--interval", type=float, default=900.0)
    daemon.add_argument("--once", action="store_true")
    daemon.set_defaults(handler=_cmd_daemon)

    bench = mem.add_parser("bench", help="run the measured end-to-end memory benchmark")
    bench.add_argument("--keep", action="store_true")
    bench.add_argument("--json", action="store_true")
    bench.set_defaults(handler=_cmd_bench)

    version = mem.add_parser("version", help="print the memory version")
    version.set_defaults(handler=_cmd_version)

    ask = sub.add_parser(
        "ask", help="retrieve cited evidence for a question (answer it with --model)"
    )
    ask.add_argument("question")
    ask.add_argument("--memory-store", default=None, help="store directory with memory.sqlite3")
    ask.add_argument("--model", default=None, help="export folder; enables generation")
    ask.add_argument("--device", default=None)
    ask.add_argument("--max-tokens", type=int, default=256)
    ask.add_argument("--json", action="store_true")
    ask.set_defaults(handler=_cmd_ask)

    route = sub.add_parser("route", help="print the cognitive router plan for a query")
    route.add_argument("query")
    route.add_argument("--task", default="chat")
    route.add_argument("--retrieval", action="store_true")
    route.set_defaults(handler=_cmd_route)

    jspace = sub.add_parser("jspace", help="capture a J-space readout for a prompt")
    jspace.add_argument("prompt")
    jspace.set_defaults(handler=_cmd_jspace)
    return parser


def _apply_global_flags(args: argparse.Namespace) -> argparse.Namespace:
    """Let a top-level ``--json`` reach a subcommand that also defines it."""

    if getattr(args, "json_global", False):
        args.json = True
    return args


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    configure(
        level=os.environ.get("BUBBA_LOG_LEVEL", "INFO"),
        path=os.environ.get("BUBBA_LOG_FILE") or None,
    )
    parser = build_parser()
    args = _apply_global_flags(parser.parse_args(argv))
    LOG.debug("command=%s", args.command)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
