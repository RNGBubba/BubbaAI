"""Execute the blueprint 7.8 GNN experiment and write its report.

This touches only synthetic/GraphStore graph data. It does not load, train,
save or modify either 256K language-model export.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

from _bootstrap import ROOT  # noqa: E402

from bubba.cognition.gnn import graph_store_to_data, run_experiment  # noqa: E402
from bubba.cognition.memory.graph import GraphStore  # noqa: E402
from bubba.util import atomic_write_text, now_iso  # noqa: E402


def _actual_graph_export() -> dict:
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    connection.executescript(
        (ROOT / "bubba" / "cognition" / "memory" / "schema.sql").read_text(encoding="utf-8")
    )
    graph = GraphStore(connection)
    alice = graph.upsert_node("person", "Alice")
    bob = graph.upsert_node("person", "Bob")
    bubba = graph.upsert_node("project", "Bubba")
    graph.add_edge(alice, bob, "knows")
    graph.add_edge(bob, bubba, "works_on")
    data = graph_store_to_data(graph)
    payload = {
        "nodes": data.num_nodes,
        "edges": int(len(data.edges)),
        "node_types": int(data.labels.max()) + 1 if data.labels is not None else 0,
        "resolved_alice": graph.resolve("Alice") is not None,
        "queryable": graph.stats(),
    }
    connection.close()
    return payload


def main() -> int:
    report = run_experiment(seed=0)
    report.pop("_gnn", None)
    report.pop("_control", None)
    report.pop("_split", None)
    report.update(
        {
            "generated_at": now_iso(),
            "graph_store_export": _actual_graph_export(),
            "command": ".venv/Scripts/python.exe scripts/run_gnn_experiment.py",
            "device": "CPU/numpy",
            "training": "gnn_experiment_only_on_synthetic_edges",
            "llm_training": False,
            "optimizer": "numpy gradient descent for the synthetic GNN fit",
            "relation_label_provenance": "synthetic labels: (community_src + community_dst) % communities; not semantic relation extraction",
            "weight_writes": False,
            "limitations": report["limitations"]
            + [
                "The actual GraphStore export is a three-node smoke fixture, not an edge-prediction benchmark.",
            ],
        }
    )
    path = ROOT / "reports" / "gnn" / "experiment.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
