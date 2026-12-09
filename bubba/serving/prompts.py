"""Named prompt text for the serving layer (audit AI-21).

Prompt strings live here, not inline in a harness, so a caller can name a prompt
and get the same string every time. Nothing in this module calls a model.
"""

from __future__ import annotations

SYSTEM_PROMPTS: dict[str, str] = {
    "assistant": (
        "You are Bubba, a clean-room coding assistant. Answer with concrete steps "
        "and name the file you mean."
    ),
    "evidence": (
        "Answer only from the supplied evidence inside the <evidence> block. Cite "
        "the record ids you use. If the evidence does not cover the question, say "
        '"not in memory".'
    ),
    "brief": "Answer in one short paragraph. No preamble, no restatement.",
    # The completion smoke prompt. Kept here so no harness hard-codes prompt text.
    "smoke_completion": "The Bubba decoder is",
}


def get_prompt(name: str) -> str:
    """Return the named prompt, or raise with the known names."""

    try:
        return SYSTEM_PROMPTS[name]
    except KeyError:
        raise KeyError(f"unknown prompt {name!r}; known: {sorted(SYSTEM_PROMPTS)}") from None


__all__ = ["SYSTEM_PROMPTS", "get_prompt"]
