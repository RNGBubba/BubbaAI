"""Entry point for the ``bubba-memory`` console script (audit FS-07).

``bubba-memory`` is the memory-only front end. It prefixes the ``memory``
subcommand, so ``bubba-memory search "sqlite"`` is the same as
``bubba memory search "sqlite"``. The three top-level verbs that are not memory
commands (``ask``, ``route``, ``jspace``) are passed through unchanged.
"""

from __future__ import annotations

import sys

from ...cli import main as _bubba_main

# Verbs that live directly under ``bubba``, not under ``bubba memory``.
_TOP_LEVEL_VERBS = frozenset({"ask", "route", "jspace"})


def main(argv: list[str] | None = None) -> int:
    """Run the memory CLI. ``argv`` defaults to ``sys.argv[1:]``."""

    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        return _bubba_main(["memory", "--help"])
    if args[0] in {"-h", "--help"}:
        return _bubba_main(["memory", "--help"])
    if args[0] in {"-V", "--version"}:
        return _bubba_main(["memory", "version"])
    if args[0] == "--root":
        # ``--root`` belongs to the top-level parser, before the subcommand.
        if len(args) < 2:
            return _bubba_main(["memory", "--help"])
        return _bubba_main(["--root", args[1], "memory", *args[2:]])
    if args[0] in _TOP_LEVEL_VERBS:
        return _bubba_main(args)
    return _bubba_main(["memory", *args])


if __name__ == "__main__":
    raise SystemExit(main())
