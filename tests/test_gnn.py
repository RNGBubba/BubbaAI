from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
import sys as _sys

if str(ROOT) not in _sys.path:
    _sys.path.insert(0, str(ROOT))

from bubba.cognition.gnn import (  # noqa: E402
    community_graph,
    edge_split,
    fit_message_passing,
    graph_store_to_data,
    mean_aggregate,
    normalized_adjacency,
    run_experiment,
)


def _graph_store():
    from bubba.cognition.memory.graph import GraphStore

    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    schema = (ROOT / "bubba" / "cognition" / "memory" / "schema.sql").read_text(encoding="utf-8")
    connection.executescript(schema)
    graph = GraphStore(connection)
    alice = graph.upsert_node("person", "Alice")
    bob = graph.upsert_node("person", "Bob")
    bubba = graph.upsert_node("project", "Bubba")
    graph.add_edge(alice, bob, "knows")
    graph.add_edge(bob, bubba, "works_on")
    return graph, connection


def test_community_graph_is_deterministic() -> None:
    first = community_graph(seed=7)
    second = community_graph(seed=7)
    assert first.num_nodes == second.num_nodes == 60
    assert (first.edges == second.edges).all()
    assert (first.features == second.features).all()


def test_message_passing_shapes_and_aggregation() -> None:
    data = community_graph(nodes=24, seed=3)
    adjacency = normalized_adjacency(data.edges, data.num_nodes)
    assert adjacency.shape == (24, 24)
    assert (adjacency == adjacency.T).all()
    assert (adjacency.diagonal() > 0).all()
    aggregated = mean_aggregate(data.edges, data.features)
    assert aggregated.shape == data.features.shape
    split = edge_split(data, seed=3)
    result = fit_message_passing(data, split, hidden=12, epochs=40, seed=3)
    assert result["node_embeddings"].shape == (24, 12)
    assert 0.0 <= result["edge_auc"] <= 1.0
    assert 0.0 <= result["node_accuracy"] <= 1.0
    assert 0.0 <= result["relation_accuracy"] <= 1.0
    assert result["relation_classes"] >= 2
    assert result["relation_samples"] > 0


def test_edge_split_is_deterministic_and_disjoint() -> None:
    data = community_graph(seed=11)
    first = edge_split(data, seed=11)
    second = edge_split(data, seed=11)
    for key in first:
        assert (first[key] == second[key]).all()
    train = {tuple(row) for row in first["train_pos"]} | {tuple(row) for row in first["train_neg"]}
    test = {tuple(row) for row in first["test_pos"]} | {tuple(row) for row in first["test_neg"]}
    assert not (train & test)
    existing = {tuple(row) for row in data.edges}
    assert all(tuple(row) in existing for row in first["train_pos"])
    assert all(tuple(row) in existing for row in first["test_pos"])
    assert all(tuple(row) not in existing for row in first["train_neg"])
    assert all(tuple(row) not in existing for row in first["test_neg"])


def test_gnn_and_control_are_measured() -> None:
    report = run_experiment(seed=0)
    metrics = report["metrics"]
    assert report["result"] in {"positive", "negative"}
    assert 0.0 <= metrics["gnn_edge_auc"] <= 1.0
    assert 0.0 <= metrics["control_edge_auc"] <= 1.0
    assert 0.0 <= metrics["gnn_node_accuracy"] <= 1.0
    assert 0.0 <= metrics["gnn_relation_accuracy"] <= 1.0
    assert report["samples"]["test_pos"] > 0
    assert report["samples"]["test_neg"] > 0
    assert report["control"]


def test_graph_store_export() -> None:
    graph, connection = _graph_store()
    try:
        data = graph_store_to_data(graph)
        assert data.num_nodes == 3
        assert data.edges.shape == (2, 2)
        assert data.labels is not None and len(data.labels) == 3
        assert data.features.shape[0] == 3
        assert graph.resolve("Alice") is not None
    finally:
        connection.close()


def test_graph_store_is_queryable_without_gnn_import() -> None:
    code = (
        "import sys\n"
        "from bubba.cognition.memory.graph import GraphStore\n"
        "assert 'bubba.cognition.gnn' not in sys.modules\n"
        "print('queryable-without-gnn')\n"
    )
    result = __import__("subprocess").run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "queryable-without-gnn" in result.stdout
