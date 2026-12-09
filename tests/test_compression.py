from __future__ import annotations

import pytest

from bubba.cognition.compression import VERSION, CompressedView, Compressor


class Raw:
    def __init__(self) -> None:
        self.items = {
            "raw_a": (
                "The decoder uses a latent bus. It attaches every family to the "
                "residual stream. Each gate starts closed, preserving the core "
                "exactly. Training opens the gates one family at a time."
            ),
            "raw_b": "GraphRAG expands a bounded subgraph. Every edge needs raw evidence.",
        }

    def get_text(self, raw_id: str) -> str:
        return self.items[raw_id]


@pytest.fixture()
def raw() -> Raw:
    return Raw()


def test_view_keeps_provenance_budget_and_version(raw: Raw) -> None:
    view = Compressor(raw).compress("raw_a", budget=20, query="gate")
    assert view.raw_ids == ("raw_a",)
    assert view.token_budget == 20
    assert view.token_count <= 20
    assert view.compressor_version == VERSION
    assert 0.0 <= view.info_loss <= 1.0
    assert "gate" in view.text.casefold()
    assert view.to_dict()["raw_ids"] == ["raw_a"]


def test_exact_reconstruction_from_raw(raw: Raw) -> None:
    compressor = Compressor(raw)
    view = compressor.compress("raw_a", budget=12)
    result = compressor.reconstruct(view)
    assert result.exact is True
    assert result.used_raw is True
    assert result.text == raw.items["raw_a"]
    assert result.missing_terms == ()


def test_recursive_hierarchy_tracks_parent_and_loss(raw: Raw) -> None:
    views = Compressor(raw).hierarchy("raw_a", [40, 24, 12])
    assert [view.level for view in views] == [0, 1, 2]
    assert views[1].parent_id == views[0].id
    assert views[2].parent_id == views[1].id
    assert views[-1].token_count <= 12
    assert views[-1].info_loss >= views[0].info_loss


def test_query_missing_terms_fetch_the_original(raw: Raw) -> None:
    compressor = Compressor(raw)
    view = compressor.compress("raw_a", budget=8, query="latent")
    result = compressor.materialize_for_query(view, "unchanged_term_not_in_summary")
    assert result.used_raw is True
    assert result.exact is True
    assert result.text == raw.items["raw_a"]
    assert "unchanged_term_not_in_summary" in result.missing_terms


def test_query_covered_by_view_does_not_fetch_raw(raw: Raw) -> None:
    compressor = Compressor(raw)
    view = compressor.compress("raw_a", budget=64, query="latent bus")
    result = compressor.materialize_for_query(view, "latent bus")
    assert result.used_raw is False
    assert result.exact is False
    assert result.text == view.text


def test_vq_is_a_labelled_hashed_surrogate(raw: Raw) -> None:
    view = Compressor(raw).compress("raw_a", budget=24, method="vq")
    assert view.method == "vq"
    assert view.text.startswith("codes ")
    assert view.info_loss > 0


def test_invalid_budget_and_empty_raw_are_rejected(raw: Raw) -> None:
    compressor = Compressor(raw)
    with pytest.raises(ValueError):
        compressor.compress("raw_a", budget=0)
    with pytest.raises((KeyError, ValueError)):
        compressor.compress("missing", budget=10)
    with pytest.raises(ValueError):
        compressor.compress("raw_a", budget=10, method="learned")
    with pytest.raises(ValueError):
        CompressedView(
            id="v",
            raw_ids=(),
            text="x",
            method="hierarchical",
            level=0,
            token_budget=1,
            token_count=1,
            info_loss=0.0,
            compressor_version=VERSION,
        )


def test_multiple_raw_ids_are_all_retained(raw: Raw) -> None:
    view = Compressor(raw).compress(["raw_a", "raw_b"], budget=32)
    assert view.raw_ids == ("raw_a", "raw_b")
    result = Compressor(raw).reconstruct(view)
    assert result.text == raw.items["raw_a"] + "\n" + raw.items["raw_b"]
