"""The 19-family blueprint, accounted for in one place.

The bus manifest is the source of truth for sidecars. This registry also names
the families that are execution modes, layer layouts, front ends or auxiliaries,
so "all 19" is auditable without pretending every family is a sidecar.

Two ledgers live here and they are not the same list:

* ``FAMILIES`` — the 19 blueprint candidates, including modes and layouts that
  carry no weights.
* ``SIDECARS`` — the 11 modules the release manifest actually instantiates.
  ``hypernetwork`` and ``looped_depth`` are release sidecars with no blueprint
  family row, so they are listed here rather than being silently omitted.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Family:
    id: int
    name: str
    kind: str
    implementation: str
    training: str = "active"
    manifest_name: str | None = None
    note: str = ""


FAMILIES: tuple[Family, ...] = (
    Family(1, "dense_decoder", "core", "BubbaModel", "reference"),
    Family(
        2,
        "encoder_only",
        "mode",
        "BubbaForCausalLM.encode",
        "active",
        note="bidirectional attention; non-causal by design",
    ),
    Family(
        3,
        "encoder_decoder",
        "mode",
        "SourceEncoder + CrossAttentionBridge",
        "inactive",
        manifest_name="cross_attention",
        note="the shipped cross_attention bridge runs in self-attention mode: encoder_decoder is false in every config, so SourceEncoder is never built",
    ),
    Family(4, "sparse_attention", "mode", "BubbaAttention(mode=sparse)", "active"),
    Family(
        5,
        "moe",
        "sidecar",
        "MoE",
        "user_trained",
        "moe",
        "present; trained in the user's Unsloth run, not by this repo",
    ),
    Family(
        6,
        "latent_moe",
        "sidecar",
        "LatentMoE",
        "user_trained",
        "latent_moe",
        "present; trained in the user's Unsloth run, not by this repo",
    ),
    Family(7, "engram", "sidecar", "Engram", "active", "engram"),
    Family(8, "mamba3", "kernel", "Mamba3Core", "active", "recurrent"),
    Family(9, "rwkv7", "kernel", "RWKV7Core", "active", "recurrent"),
    Family(10, "retnet", "kernel", "RetNetCore", "active", "recurrent"),
    Family(11, "gated_deltanet", "kernel", "GatedDeltaNetCore", "active", "recurrent"),
    Family(12, "hybrid_layout", "layout", "BubbaModel(hybrid_layers)", "active"),
    Family(13, "lstm", "kernel", "LSTMCore", "control", "recurrent", "lower-bound control"),
    Family(14, "hnet", "frontend", "HNetFrontend", "active", note="optional byte front end"),
    Family(
        15,
        "looped_core",
        "execution",
        "BubbaModel(loop_layers)",
        "disabled",
        note="core layer-repeat mode; loop_layers is empty in every shipped config. The shipped looped_depth sidecar is a separate release sidecar, not this mode",
    ),
    Family(16, "diffusion", "sidecar", "DiffusionRefiner", "active", "diffusion"),
    Family(17, "concept", "sidecar", "ConceptHead", "active", "concept"),
    Family(18, "liquid", "sidecar", "LiquidFilter", "active", "liquid"),
    Family(19, "jepa", "sidecar", "JEPAHead", "active", "jepa"),
)


@dataclass(frozen=True)
class SidecarEntry:
    """One module the release manifest instantiates, and the family it belongs to."""

    name: str
    kind: str
    family: str | None
    note: str = ""


SIDECARS: tuple[SidecarEntry, ...] = (
    SidecarEntry("moe", "moe", "moe"),
    SidecarEntry("latent_moe", "latentmoe", "latent_moe"),
    SidecarEntry("engram", "engram", "engram"),
    SidecarEntry(
        "hypernetwork",
        "hypernetwork",
        None,
        "release sidecar; not one of the 19 blueprint families",
    ),
    SidecarEntry(
        "looped_depth",
        "looped",
        None,
        "release sidecar; distinct from the disabled looped_core mode",
    ),
    SidecarEntry(
        "cross_attention",
        "cross_attention",
        "encoder_decoder",
        "self-attention mode in every shipped config",
    ),
    SidecarEntry("concept", "concept", "concept"),
    SidecarEntry("diffusion", "diffusion", "diffusion"),
    SidecarEntry("jepa", "jepa", "jepa"),
    SidecarEntry("liquid", "liquid", "liquid"),
    SidecarEntry(
        "recurrent",
        "recurrent",
        "gated_deltanet",
        "one weight block shared by the five recurrent kernels; the exported kernel is gdn",
    ),
)


def sidecar_by_name(name: str) -> SidecarEntry:
    for sidecar in SIDECARS:
        if sidecar.name == name:
            return sidecar
    raise KeyError(f"unknown sidecar {name!r}")


def family_by_name(name: str) -> Family:
    for family in FAMILIES:
        if family.name == name:
            return family
    raise KeyError(f"unknown family {name!r}")


def family_status() -> dict[str, object]:
    return {
        "count": len(FAMILIES),
        "families": [
            {
                "id": family.id,
                "name": family.name,
                "kind": family.kind,
                "implementation": family.implementation,
                "training": family.training,
                "manifest_name": family.manifest_name,
                "note": family.note,
            }
            for family in FAMILIES
        ],
        "sidecar_count": len(SIDECARS),
        "sidecars": [
            {
                "name": sidecar.name,
                "kind": sidecar.kind,
                "family": sidecar.family,
                "note": sidecar.note,
            }
            for sidecar in SIDECARS
        ],
    }


def unmapped_sidecars(manifest_names: object | None = None) -> list[str]:
    """Manifest sidecars with no ``SIDECARS`` row. Empty means the ledger is complete.

    Pass the names from an export manifest. With no argument every ledger name is
    checked against itself, which is the completeness check of the ledger alone.
    """

    known = {sidecar.name for sidecar in SIDECARS}
    names = known if manifest_names is None else manifest_names
    return sorted(str(name) for name in names if str(name) not in known)


def sidecars_without_family() -> list[str]:
    """Shipped sidecars in ``SIDECARS`` that no ``FAMILIES`` row names."""

    mapped = {family.name for family in FAMILIES}
    return sorted(sidecar.name for sidecar in SIDECARS if sidecar.family not in mapped)


__all__ = [
    "FAMILIES",
    "SIDECARS",
    "Family",
    "SidecarEntry",
    "family_by_name",
    "family_status",
    "sidecar_by_name",
    "unmapped_sidecars",
]
