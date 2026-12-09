"""Narrow compatibility shims for the installed Transformers version."""

from __future__ import annotations


def patch_quantizer_parallel_plan() -> None:
    """Transformers 5.26 assumes ``model.tp_plan`` is a dict for every model.

    Custom ``trust_remote_code`` models leave it as ``None``; the 4-bit
    quantizer then crashes in ``update_parallel_plan`` before the model can
    load. Treat ``None`` as an empty plan. This touches only that method.
    """

    try:
        from transformers.quantizers.base import HfQuantizer
    except Exception:  # noqa: BLE001 - older/newer layout: nothing to patch
        return
    original = getattr(HfQuantizer, "update_parallel_plan", None)
    if original is None or getattr(original, "_bubba_none_plan", False):
        return

    def update_parallel_plan(self, model, plan):  # type: ignore[no-untyped-def]
        return original(self, model, plan or {})

    update_parallel_plan._bubba_none_plan = True  # type: ignore[attr-defined]
    HfQuantizer.update_parallel_plan = update_parallel_plan  # type: ignore[method-assign]
