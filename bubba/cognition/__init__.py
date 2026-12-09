"""The cognitive layer: memory, graph, J-space, workspace and routing.

Importing this package must not import torch. The memory service is usable on a
machine with no CUDA installation; the J-space modules import torch lazily.
"""

__all__ = [
    "ActivationMonitor",
    "CognitiveDecision",
    "CognitiveFlags",
    "CognitiveRouter",
    "CognitionRuntime",
    "InterventionResult",
    "JacobianRow",
    "LensReport",
    "SlotEntry",
    "Workspace",
    "intervene",
    "jacobian_row",
    "logit_lens",
    "random_direction_control",
]


def __getattr__(name: str):
    if name == "CognitionRuntime":
        from .runtime import CognitionRuntime

        return CognitionRuntime
    if name in ("SlotEntry", "Workspace"):
        from .workspace import SlotEntry, Workspace

        return {"SlotEntry": SlotEntry, "Workspace": Workspace}[name]
    if name in ("CognitiveDecision", "CognitiveFlags", "CognitiveRouter"):
        from .cognitive_router import (
            CognitiveDecision,
            CognitiveFlags,
            CognitiveRouter,
        )

        return {
            "CognitiveDecision": CognitiveDecision,
            "CognitiveFlags": CognitiveFlags,
            "CognitiveRouter": CognitiveRouter,
        }[name]
    if name in (
        "ActivationMonitor",
        "InterventionResult",
        "JacobianRow",
        "LensReport",
        "intervene",
        "jacobian_row",
        "logit_lens",
        "random_direction_control",
    ):
        from . import jspace

        return getattr(jspace, name)
    raise AttributeError(name)
