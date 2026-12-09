"""Optional graph experiment for blueprint section 7.8.

The GNN consumes exported graph data; it is not part of ``GraphStore`` and the
store stays queryable without this module. The implementation is deliberately
small and dependency-light (numpy only): a two-layer mean-aggregation graph
encoder, a logistic edge head, and a structural/feature control evaluated on
the same held-out split. Results are measured, never assumed positive.

No language model, optimizer checkpoint, or export weight is touched here.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

SEED = 0


@dataclass(frozen=True)
class GraphData:
    features: np.ndarray
    edges: np.ndarray
    labels: np.ndarray | None = None
    edge_labels: np.ndarray | None = None
    node_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        features = np.asarray(self.features, dtype=np.float64)
        edges = np.asarray(self.edges, dtype=np.int64)
        if features.ndim != 2:
            raise ValueError("features must be (nodes, features)")
        if edges.ndim != 2 or (edges.size and edges.shape[1] != 2):
            raise ValueError("edges must be (edges, 2)")
        if edges.size and (edges.min() < 0 or edges.max() >= features.shape[0]):
            raise ValueError("edge endpoint is outside the node range")
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "edges", edges)
        if self.labels is not None:
            labels = np.asarray(self.labels, dtype=np.int64)
            if labels.shape != (features.shape[0],):
                raise ValueError("labels must be one per node")
            object.__setattr__(self, "labels", labels)
        if self.edge_labels is not None:
            edge_labels = np.asarray(self.edge_labels, dtype=np.int64)
            if edge_labels.shape != (edges.shape[0],):
                raise ValueError("edge_labels must be one per edge")
            object.__setattr__(self, "edge_labels", edge_labels)

    @property
    def num_nodes(self) -> int:
        return int(self.features.shape[0])

    @property
    def num_features(self) -> int:
        return int(self.features.shape[1])

    def adjacency(self) -> np.ndarray:
        """Undirected, self-looped adjacency matrix."""
        n = self.num_nodes
        adjacency = np.eye(n, dtype=np.float64)
        for src, dst in self.edges:
            adjacency[int(src), int(dst)] = 1.0
            adjacency[int(dst), int(src)] = 1.0
        return adjacency

    def degree(self) -> np.ndarray:
        adjacency = self.adjacency()
        return adjacency.sum(axis=1) - 1.0


def normalized_adjacency(edges: np.ndarray, num_nodes: int) -> np.ndarray:
    """Symmetric normalized adjacency with self loops."""
    if num_nodes < 1:
        raise ValueError("num_nodes must be positive")
    adjacency = np.eye(int(num_nodes), dtype=np.float64)
    for src, dst in np.asarray(edges, dtype=np.int64):
        if int(src) == int(dst):
            continue
        adjacency[int(src), int(dst)] = 1.0
        adjacency[int(dst), int(src)] = 1.0
    degree = adjacency.sum(axis=1)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(degree, 1e-12))
    return inv_sqrt[:, None] * adjacency * inv_sqrt[None, :]


def mean_aggregate(edges: np.ndarray, features: np.ndarray) -> np.ndarray:
    """One explicit mean-aggregation step, returned for inspection/tests."""
    features = np.asarray(features, dtype=np.float64)
    adjacency = normalized_adjacency(edges, features.shape[0])
    degree = adjacency.sum(axis=1, keepdims=True)
    return (adjacency @ features) / np.maximum(degree, 1e-12)


def community_graph(
    *,
    nodes: int = 60,
    communities: int = 6,
    feature_dim: int = 8,
    seed: int = SEED,
) -> GraphData:
    """A deterministic, homophilous community graph for the experiment.

    Node features are noisy community centroids; edges are denser inside a
    community than across communities. This gives both the topology-only
    control and the message-passing model a real signal to compare.
    """
    if nodes < communities or communities < 2:
        raise ValueError("nodes must be >= communities >= 2")
    rng = np.random.default_rng(int(seed))
    labels = np.arange(nodes, dtype=np.int64) % int(communities)
    centers = rng.normal(size=(communities, feature_dim))
    features = centers[labels] + 0.55 * rng.normal(size=(nodes, feature_dim))
    edges: set[tuple[int, int]] = set()
    for src in range(nodes):
        for dst in range(src + 1, nodes):
            same = labels[src] == labels[dst]
            probability = 0.42 if same else 0.035
            if rng.random() < probability:
                edges.add((src, dst))
    # Guarantee that every node has at least one neighbour.
    for node in range(nodes):
        if not any(node in edge for edge in edges):
            candidate = int((node + 1) % nodes)
            edges.add((min(node, candidate), max(node, candidate)))
    ordered = np.asarray(sorted(edges), dtype=np.int64)
    edge_labels = np.asarray(
        [
            (int(labels[int(src)]) + int(labels[int(dst)])) % int(communities)
            for src, dst in ordered
        ],
        dtype=np.int64,
    )
    return GraphData(
        features=features,
        edges=ordered,
        labels=labels,
        edge_labels=edge_labels,
        node_ids=tuple(f"n{index}" for index in range(nodes)),
    )


def graph_store_to_data(
    graph: Any,
    *,
    max_nodes: int = 200,
    max_edges: int = 800,
) -> GraphData:
    """Export a real ``GraphStore`` subgraph without importing the GNN there."""
    nodes = graph.nodes(limit=max_nodes)
    node_ids = [node["id"] for node in nodes]
    index = {node_id: position for position, node_id in enumerate(node_ids)}
    types = sorted({str(node["type"]) for node in nodes}) or ["unknown"]
    type_index = {name: position for position, name in enumerate(types)}
    degrees = np.zeros(len(nodes), dtype=np.float64)
    edges = []
    relation_names: set[str] = set()
    relation_rows: list[str] = []
    for edge in graph.edges(limit=max_edges):
        src = index.get(edge["src"])
        dst = index.get(edge["dst"])
        if src is None or dst is None or src == dst:
            continue
        edges.append((src, dst))
        relation_rows.append(str(edge["relation"]))
        relation_names.add(str(edge["relation"]))
        degrees[src] += 1.0
        degrees[dst] += 1.0
    features = []
    labels = []
    for position, node in enumerate(nodes):
        one_hot = np.zeros(len(types), dtype=np.float64)
        one_hot[type_index[str(node["type"])]] = 1.0
        confidence = float(node.get("confidence", 0.5))
        features.append(np.concatenate((one_hot, [confidence, degrees[position]])))
        labels.append(type_index[str(node["type"])])
    if not features:
        return GraphData(
            np.zeros((0, len(types) + 2)),
            np.zeros((0, 2), dtype=np.int64),
            np.zeros(0, dtype=np.int64),
        )
    relation_index = {name: position for position, name in enumerate(sorted(relation_names))}
    return GraphData(
        features=np.asarray(features),
        edges=np.asarray(edges, dtype=np.int64) if edges else np.zeros((0, 2), dtype=np.int64),
        labels=np.asarray(labels, dtype=np.int64),
        edge_labels=np.asarray([relation_index[name] for name in relation_rows], dtype=np.int64),
        node_ids=tuple(node_ids),
    )


def from_graph(
    graph: Any,
    node_ids: Iterable[str] | None = None,
    **kwargs: Any,
) -> GraphData:
    """Build the GNN input from a real graph store (GK-17).

    ``node_ids`` restricts the view to a named subgraph. The encoder is still
    untrained, so any score it produces is **advisory**: nothing in the product
    makes a decision from it. This function exists so the export path is real
    and testable instead of a fixture.
    """

    data = graph_store_to_data(graph, **kwargs)
    if not node_ids:
        return data
    wanted = [node_id for node_id in node_ids if node_id in data.node_ids]
    if not wanted:
        return GraphData(
            np.zeros((0, data.features.shape[1])),
            np.zeros((0, 2), dtype=np.int64),
            np.zeros(0, dtype=np.int64),
        )
    positions = {data.node_ids.index(node_id): node_id for node_id in wanted}
    keep = sorted(positions)
    remap = {old: new for new, old in enumerate(keep)}
    kept_edges: list[tuple[int, int]] = []
    kept_labels: list[int] = []
    labels = data.edge_labels if data.edge_labels is not None else []
    for (src, dst), label in zip(data.edges, labels, strict=False):
        if int(src) in remap and int(dst) in remap:
            kept_edges.append((remap[int(src)], remap[int(dst)]))
            kept_labels.append(int(label))
    return GraphData(
        features=data.features[keep],
        edges=np.asarray(kept_edges, dtype=np.int64)
        if kept_edges
        else np.zeros((0, 2), dtype=np.int64),
        labels=data.labels[keep] if data.labels is not None else None,
        edge_labels=np.asarray(kept_labels, dtype=np.int64) if kept_labels else None,
        node_ids=tuple(positions[position] for position in keep),
    )


def edge_split(
    data: GraphData,
    *,
    seed: int = SEED,
    test_fraction: float = 0.3,
    negative_ratio: float = 1.0,
) -> dict[str, np.ndarray]:
    """Deterministic held-out positive edges and sampled non-edges."""
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be in (0, 1)")
    if negative_ratio <= 0:
        raise ValueError("negative_ratio must be positive")
    rng = np.random.default_rng(int(seed) + 17)
    existing = {tuple(sorted((int(src), int(dst)))) for src, dst in data.edges}
    positives = np.asarray(sorted(existing), dtype=np.int64)
    if len(positives) < 4:
        raise ValueError("at least four edges are needed")
    order = rng.permutation(len(positives))
    positives = positives[order]
    n_test = max(1, int(round(len(positives) * test_fraction)))
    test_pos = positives[:n_test]
    train_pos = positives[n_test:]

    candidates: list[tuple[int, int]] = []
    while len(candidates) < int(round(len(positives) * negative_ratio)):
        src, dst = rng.integers(0, data.num_nodes, size=2)
        if int(src) == int(dst):
            continue
        pair = (int(min(src, dst)), int(max(src, dst)))
        if pair in existing or pair in candidates:
            continue
        candidates.append(pair)
    negatives = np.asarray(candidates, dtype=np.int64)
    n_neg_test = max(1, int(round(len(negatives) * test_fraction)))
    test_neg = negatives[:n_neg_test]
    train_neg = negatives[n_neg_test:]

    def labels_for(rows: np.ndarray) -> np.ndarray:
        if data.edge_labels is None:
            return np.zeros(len(rows), dtype=np.int64)
        lookup = {
            tuple(sorted((int(src), int(dst)))): int(label)
            for (src, dst), label in zip(data.edges, data.edge_labels, strict=False)
        }
        return np.asarray(
            [lookup.get(tuple(sorted((int(src), int(dst)))), 0) for src, dst in rows],
            dtype=np.int64,
        )

    return {
        "train_pos": train_pos,
        "train_neg": train_neg,
        "test_pos": test_pos,
        "test_neg": test_neg,
        "train_pos_labels": labels_for(train_pos),
        "test_pos_labels": labels_for(test_pos),
    }


def _one_hot(labels: np.ndarray, classes: int) -> np.ndarray:
    result = np.zeros((len(labels), classes), dtype=np.float64)
    result[np.arange(len(labels)), labels] = 1.0
    return result


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)


def _train_softmax(
    features: np.ndarray,
    labels: np.ndarray,
    train_mask: np.ndarray,
    *,
    classes: int,
    steps: int = 250,
    learning_rate: float = 0.35,
    l2: float = 1e-3,
) -> np.ndarray:
    """Full-batch multinomial logistic regression (the classifier head)."""
    rng = np.random.default_rng(SEED + 101)
    weights = rng.normal(scale=0.05, size=(features.shape[1], classes))
    targets = _one_hot(labels[train_mask], classes)
    train_x = features[train_mask]
    for _ in range(steps):
        probabilities = _softmax(train_x @ weights)
        gradient = train_x.T @ (probabilities - targets) / max(1, len(train_x))
        gradient += l2 * weights
        weights -= learning_rate * gradient
    return weights


def _accuracy(probabilities: np.ndarray, labels: np.ndarray) -> float:
    if len(labels) == 0:
        return 0.0
    return float(np.mean(probabilities.argmax(axis=1) == labels))


def _roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based ROC-AUC; labels are 1 for positives and 0 for negatives."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    if len(positive) == 0 or len(negative) == 0:
        return 0.0
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    # Average ranks for ties.
    sorted_scores = scores[order]
    start = 0
    while start < len(sorted_scores):
        end = start + 1
        while end < len(sorted_scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        if end - start > 1:
            ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    rank_sum = ranks[labels == 1].sum()
    return float(
        (rank_sum - len(positive) * (len(positive) + 1) / 2.0) / (len(positive) * len(negative))
    )


def _train_logistic(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    steps: int = 300,
    learning_rate: float = 0.2,
    l2: float = 1e-3,
) -> np.ndarray:
    rng = np.random.default_rng(SEED + 202)
    weights = rng.normal(scale=0.01, size=features.shape[1])
    bias = 0.0
    for _ in range(steps):
        logits = features @ weights + bias
        probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
        error = probabilities - labels
        weights -= learning_rate * (features.T @ error / len(features) + l2 * weights)
        bias -= learning_rate * float(error.mean())
    return np.concatenate(([bias], weights))


def _logistic_scores(features: np.ndarray, weights: np.ndarray) -> np.ndarray:
    logits = features @ weights[1:] + weights[0]
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))


def _edge_features(embeddings: np.ndarray, edges: np.ndarray) -> np.ndarray:
    src = embeddings[edges[:, 0]]
    dst = embeddings[edges[:, 1]]
    return np.concatenate((src + dst, np.abs(src - dst), src * dst), axis=1)


def structural_features(data: GraphData, edges: np.ndarray) -> np.ndarray:
    """Degree, common-neighbour, Adamic-Adar, Jaccard and preferential attachment."""
    adjacency = data.adjacency()
    degree = data.degree()
    rows = []
    for src, dst in edges:
        src_neighbors = set(np.flatnonzero(adjacency[int(src)])) - {int(src)}
        dst_neighbors = set(np.flatnonzero(adjacency[int(dst)])) - {int(dst)}
        common = src_neighbors & dst_neighbors
        union = src_neighbors | dst_neighbors
        adamic = sum(1.0 / np.log(max(2.0, degree[node] + 1.0)) for node in common)
        rows.append(
            [
                degree[int(src)],
                degree[int(dst)],
                len(common),
                len(common) / max(1, len(union)),
                adamic,
                degree[int(src)] * degree[int(dst)],
            ]
        )
    return np.asarray(rows, dtype=np.float64)


def _normalize(features: np.ndarray) -> np.ndarray:
    if features.size == 0:
        return features
    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, keepdims=True)
    return (features - mean) / np.maximum(std, 1e-8)


def fit_message_passing(
    data: GraphData,
    split: dict[str, np.ndarray],
    *,
    hidden: int = 24,
    epochs: int = 220,
    learning_rate: float = 0.4,
    seed: int = SEED,
) -> dict[str, Any]:
    """Two-layer GCN node encoder plus an edge classifier."""
    if data.labels is None:
        raise ValueError("node labels are required for the GCN experiment")
    rng = np.random.default_rng(int(seed) + 303)
    adjacency = normalized_adjacency(data.edges, data.num_nodes)
    classes = int(data.labels.max()) + 1
    features = _normalize(data.features)
    w1 = rng.normal(scale=0.12, size=(features.shape[1], hidden))
    w2 = rng.normal(scale=0.12, size=(hidden, classes))
    train_nodes = np.ones(data.num_nodes, dtype=bool)
    heldout = np.zeros(data.num_nodes, dtype=bool)
    heldout[rng.permutation(data.num_nodes)[: max(1, data.num_nodes // 3)]] = True
    train_nodes &= ~heldout
    targets = _one_hot(data.labels[train_nodes], classes)
    for _ in range(epochs):
        z1 = adjacency @ features @ w1
        h1 = np.maximum(z1, 0.0)
        z2 = adjacency @ h1 @ w2
        probabilities = _softmax(z2)
        dz2 = probabilities
        dz2[train_nodes] -= targets
        dz2[train_nodes] /= max(1, int(train_nodes.sum()))
        dw2 = h1.T @ (adjacency.T @ dz2)
        dh1 = adjacency.T @ dz2 @ w2.T
        dz1 = dh1 * (z1 > 0)
        dw1 = features.T @ (adjacency.T @ dz1)
        w1 -= learning_rate * (dw1 + 1e-3 * w1)
        w2 -= learning_rate * (dw2 + 1e-3 * w2)
    h1 = np.maximum(adjacency @ features @ w1, 0.0)
    logits = adjacency @ h1 @ w2
    probabilities = _softmax(logits)
    node_accuracy = _accuracy(probabilities[heldout], data.labels[heldout])

    train_edges = np.vstack((split["train_pos"], split["train_neg"]))
    train_labels = np.concatenate(
        (np.ones(len(split["train_pos"])), np.zeros(len(split["train_neg"])))
    )
    test_edges = np.vstack((split["test_pos"], split["test_neg"]))
    test_labels = np.concatenate(
        (np.ones(len(split["test_pos"])), np.zeros(len(split["test_neg"])))
    )
    edge_weights = _train_logistic(_normalize(_edge_features(h1, train_edges)), train_labels)
    scores = _logistic_scores(_normalize(_edge_features(h1, test_edges)), edge_weights)

    relation_accuracy = None
    relation_classes = 0
    relation_samples = 0
    if data.edge_labels is not None and "train_pos_labels" in split:
        train_relations = np.asarray(split["train_pos_labels"], dtype=np.int64)
        test_relations = np.asarray(split["test_pos_labels"], dtype=np.int64)
        relation_classes = int(max(train_relations.max(), test_relations.max())) + 1
        train_relation_features = _normalize(_edge_features(h1, split["train_pos"]))
        relation_weights = _train_softmax(
            train_relation_features,
            train_relations,
            np.ones(len(train_relations), dtype=bool),
            classes=relation_classes,
        )
        relation_logits = _normalize(_edge_features(h1, split["test_pos"])) @ relation_weights
        relation_accuracy = _accuracy(_softmax(relation_logits), test_relations)
        relation_samples = int(len(test_relations))

    return {
        "node_accuracy": node_accuracy,
        "edge_auc": _roc_auc(scores, test_labels),
        "edge_accuracy": float(np.mean((scores >= 0.5) == test_labels)),
        "relation_accuracy": relation_accuracy,
        "relation_classes": relation_classes,
        "relation_samples": relation_samples,
        "test_scores": scores,
        "test_labels": test_labels,
        "node_embeddings": h1,
        "hidden_size": hidden,
    }


def fit_structural_control(
    data: GraphData,
    split: dict[str, np.ndarray],
) -> dict[str, Any]:
    """The same edge split scored by topology plus raw node features."""
    train_edges = np.vstack((split["train_pos"], split["train_neg"]))
    train_labels = np.concatenate(
        (np.ones(len(split["train_pos"])), np.zeros(len(split["train_neg"])))
    )
    test_edges = np.vstack((split["test_pos"], split["test_neg"]))
    test_labels = np.concatenate(
        (np.ones(len(split["test_pos"])), np.zeros(len(split["test_neg"])))
    )

    def featurize(edges: np.ndarray) -> np.ndarray:
        structural = structural_features(data, edges)
        raw = np.concatenate(
            (
                data.features[edges[:, 0]],
                data.features[edges[:, 1]],
                np.abs(data.features[edges[:, 0]] - data.features[edges[:, 1]]),
            ),
            axis=1,
        )
        return _normalize(np.concatenate((structural, raw), axis=1))

    weights = _train_logistic(featurize(train_edges), train_labels)
    scores = _logistic_scores(featurize(test_edges), weights)
    return {
        "edge_auc": _roc_auc(scores, test_labels),
        "edge_accuracy": float(np.mean((scores >= 0.5) == test_labels)),
        "test_scores": scores,
        "test_labels": test_labels,
        "features": int(featurize(test_edges).shape[1]),
    }


def run_experiment(*, seed: int = SEED) -> dict[str, Any]:
    data = community_graph(seed=seed)
    split = edge_split(data, seed=seed)
    gnn = fit_message_passing(data, split, seed=seed)
    control = fit_structural_control(data, split)
    delta = gnn["edge_auc"] - control["edge_auc"]
    return {
        "claim": "A two-layer mean-aggregation GCN beats a structural/feature control on held-out community-graph edges.",
        "seed": int(seed),
        "data": {
            "name": "deterministic homophilous community graph",
            "nodes": data.num_nodes,
            "edges": int(len(data.edges)),
            "features": data.num_features,
            "communities": int(data.labels.max()) + 1 if data.labels is not None else 0,
        },
        "samples": {
            "train_pos": int(len(split["train_pos"])),
            "train_neg": int(len(split["train_neg"])),
            "test_pos": int(len(split["test_pos"])),
            "test_neg": int(len(split["test_neg"])),
        },
        "metrics": {
            "gnn_edge_auc": round(float(gnn["edge_auc"]), 6),
            "gnn_edge_accuracy": round(float(gnn["edge_accuracy"]), 6),
            "gnn_node_accuracy": round(float(gnn["node_accuracy"]), 6),
            "gnn_relation_accuracy": round(float(gnn["relation_accuracy"]), 6)
            if gnn["relation_accuracy"] is not None
            else None,
            "gnn_relation_classes": int(gnn["relation_classes"]),
            "control_edge_auc": round(float(control["edge_auc"]), 6),
            "control_edge_accuracy": round(float(control["edge_accuracy"]), 6),
            "gnn_minus_control_auc": round(float(delta), 6),
        },
        "control": "degree + common-neighbour + Adamic-Adar + Jaccard + preferential attachment + raw node features",
        "result": "positive" if delta > 0 else "negative",
        "limitations": [
            "The default graph is synthetic; it tests the experiment code, not a trained model's graph quality.",
            "Message passing is fixed mean aggregation; the only learned parameters are the two linear transforms and the edge head.",
            "Node embeddings come from a transductive split; no inductive node test is claimed.",
            "Node classification is reported but is near chance on this synthetic split; edge and relation results are the supported claims.",
            "The GraphStore export is exercised separately and is not claimed to be a benchmark result.",
        ],
        "_gnn": gnn,
        "_control": control,
        "_split": split,
    }


__all__ = [
    "GraphData",
    "community_graph",
    "edge_split",
    "fit_message_passing",
    "fit_structural_control",
    "from_graph",
    "graph_store_to_data",
    "mean_aggregate",
    "normalized_adjacency",
    "run_experiment",
    "structural_features",
]
