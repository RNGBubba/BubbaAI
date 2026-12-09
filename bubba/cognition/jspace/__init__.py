"""J-space: read-only activation monitoring, lenses and opt-in interventions."""

from __future__ import annotations

__all__ = [
    "ActivationCapture",
    "ActivationMonitor",
    "InterventionResult",
    "JacobianRow",
    "LensLayer",
    "LensReport",
    "control_effect",
    "intervene",
    "patch_activation",
    "recorded_direction",
    "reproduce",
    "steer_concept",
    "jacobian_row",
    "logit_lens",
    "random_direction_control",
]


def __getattr__(name: str):
    if name in ("ActivationCapture", "ActivationMonitor"):
        from .hooks import ActivationCapture, ActivationMonitor

        return {
            "ActivationCapture": ActivationCapture,
            "ActivationMonitor": ActivationMonitor,
        }[name]
    if name in ("LensLayer", "LensReport", "logit_lens"):
        from .lens import LensLayer, LensReport, logit_lens

        return {
            "LensLayer": LensLayer,
            "LensReport": LensReport,
            "logit_lens": logit_lens,
        }[name]
    if name in ("JacobianRow", "jacobian_row"):
        from .jacobian import JacobianRow, jacobian_row

        return {"JacobianRow": JacobianRow, "jacobian_row": jacobian_row}[name]
    if name in (
        "InterventionResult",
        "control_effect",
        "intervene",
        "patch_activation",
        "random_direction_control",
        "recorded_direction",
        "reproduce",
        "steer_concept",
    ):
        from .interventions import (
            InterventionResult,
            control_effect,
            intervene,
            patch_activation,
            random_direction_control,
            recorded_direction,
            reproduce,
            steer_concept,
        )

        return {
            "InterventionResult": InterventionResult,
            "control_effect": control_effect,
            "intervene": intervene,
            "patch_activation": patch_activation,
            "random_direction_control": random_direction_control,
            "recorded_direction": recorded_direction,
            "reproduce": reproduce,
            "steer_concept": steer_concept,
        }[name]
    raise AttributeError(name)
