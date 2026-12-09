from scripts.hf_datasets import CATALOG, load


def test_catalog_is_valid_and_unique():
    payload = load()
    assert CATALOG.exists()
    entries = payload["datasets"]
    # No magic count: the invariant is that the catalog is non-empty and every
    # id is unique, so adding or removing a dataset does not break the test
    # (audit T-27).
    assert entries, "catalog is empty"
    # One dataset may appear in two categories (fineweb-edu is pretraining and
    # smoke), so the key is (id, category), not the id alone.
    keys = [(entry["id"], entry["category"]) for entry in entries]
    assert len(keys) == len(set(keys)), f"duplicate (id, category) in {keys}"
    for entry in entries:
        assert entry["id"].count("/") == 1
        assert entry["category"]
        assert entry["license"]
        assert entry["format"] in {"text", "messages", "preference"}
        assert entry["field"]


def test_stages_only_name_catalog_datasets():
    payload = load()
    ids = {entry["id"] for entry in payload["datasets"]}
    assert {"smoke", "pretrain_1.785b", "anneal", "sft", "preference"} <= set(payload["stages"])
    for entries in payload["stages"].values():
        for item in entries:
            assert item.split("#", 1)[0] in ids
