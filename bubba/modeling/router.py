"""The 864-plan space and its feasibility filter.

``kernel(6) x loop(3) x engram(2) x moe(2) x attention(2) x bytes(2) x budget(3)``
= 864 syntactic plans. The cognitive router chooses only plans that the current
checkpoint can actually run; no untrained learned router is shipped.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable
from dataclasses import dataclass

from ..budgets import BUDGET_TOKENS, BUDGETS

KERNELS: tuple[str, ...] = ("none", "gdn", "mamba3", "rwkv7", "retnet", "lstm")
LOOP_DEPTHS: tuple[int, ...] = (1, 2, 3)
ATTENTION_MODES: tuple[str, ...] = ("causal", "sparse")


@dataclass(frozen=True)
class Plan:
    kernel: str = "none"
    loop_depth: int = 1
    engram: bool = False
    moe: bool = False
    attention_mode: str = "causal"
    byte_frontend: bool = False
    budget: str = "standard"

    def __post_init__(self) -> None:
        if self.kernel not in KERNELS:
            raise ValueError(f"unknown kernel {self.kernel!r}")
        if self.loop_depth not in LOOP_DEPTHS:
            raise ValueError(f"unknown loop depth {self.loop_depth!r}")
        if self.attention_mode not in ATTENTION_MODES:
            raise ValueError(f"unknown attention mode {self.attention_mode!r}")
        if self.budget not in BUDGETS:
            raise ValueError(f"unknown budget {self.budget!r}")

    def key(self) -> str:
        return "|".join(
            [
                self.kernel,
                str(self.loop_depth),
                "e1" if self.engram else "e0",
                "m1" if self.moe else "m0",
                self.attention_mode,
                "b1" if self.byte_frontend else "b0",
                self.budget,
            ]
        )

    @property
    def budget_tokens(self) -> int:
        return BUDGET_TOKENS[self.budget]


def all_plans() -> tuple[Plan, ...]:
    plans = []
    for kernel, loop_depth, engram, moe, mode, bytes_, budget in itertools.product(
        KERNELS,
        LOOP_DEPTHS,
        (False, True),
        (False, True),
        ATTENTION_MODES,
        (False, True),
        BUDGETS,
    ):
        plans.append(
            Plan(
                kernel=kernel,
                loop_depth=loop_depth,
                engram=engram,
                moe=moe,
                attention_mode=mode,
                byte_frontend=bytes_,
                budget=budget,
            )
        )
    return tuple(plans)


PLAN_SPACE: tuple[Plan, ...] = all_plans()

assert len(PLAN_SPACE) == 864, len(PLAN_SPACE)


def feasible_plans(
    available_kernels: Iterable[str] = (),
    has_engram: bool = False,
    has_moe: bool = False,
    has_byte_frontend: bool = False,
    supports_sparse: bool = True,
    max_loop_depth: int = 1,
) -> tuple[Plan, ...]:
    kernels = set(available_kernels) | {"none"}
    feasible = []
    for plan in PLAN_SPACE:
        if plan.kernel not in kernels:
            continue
        if plan.engram and not has_engram:
            continue
        if plan.moe and not has_moe:
            continue
        if plan.byte_frontend and not has_byte_frontend:
            continue
        if plan.attention_mode == "sparse" and not supports_sparse:
            continue
        if plan.loop_depth > max_loop_depth:
            continue
        feasible.append(plan)
    return tuple(feasible)
