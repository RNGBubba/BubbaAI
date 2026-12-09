"""Shared evidence budgets for the plan and cognitive routers.

Keeping the token limits in a torch-free module gives the 864-plan router and the
cognitive router one owner for the numbers; the cognition package can import
them without importing the model stack.

The evidence budget is always smaller than the model window: the completion
needs room to answer. ``MAX_CONTEXT_TOKENS`` is the window, and ``deep`` is the
window minus ``COMPLETION_RESERVE_TOKENS``. A budget that filled the whole
window would leave no space for the reply.
"""

from __future__ import annotations

MAX_CONTEXT_TOKENS: int = 262_144
COMPLETION_RESERVE_TOKENS: int = 8_192

BUDGET_TOKENS: dict[str, int] = {
    "cheap": 2048,
    "standard": 8192,
    "deep": MAX_CONTEXT_TOKENS - COMPLETION_RESERVE_TOKENS,
}
BUDGETS: tuple[str, ...] = tuple(BUDGET_TOKENS)


def check_budgets(max_context: int = MAX_CONTEXT_TOKENS) -> None:
    """Raise when an evidence budget leaves no room for the completion."""

    limit = int(max_context) - COMPLETION_RESERVE_TOKENS
    for name, tokens in BUDGET_TOKENS.items():
        if tokens > limit:
            raise ValueError(
                f"budget {name!r} is {tokens} tokens, above the {limit}-token "
                f"evidence limit for a {max_context}-token window"
            )


check_budgets()

__all__ = [
    "BUDGETS",
    "BUDGET_TOKENS",
    "COMPLETION_RESERVE_TOKENS",
    "MAX_CONTEXT_TOKENS",
    "check_budgets",
]
