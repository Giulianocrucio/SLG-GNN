"""Shared definitions for the Seeliger et al. distinguishing-graphs run."""

import json
from pathlib import Path

import networkx as nx


DATASET_SCHEMA_VERSION = 1
RESULT_SCHEMA_VERSION = 3
EXPECTED_GRAPH_COUNTS = {2: 1, 3: 2, 4: 6, 5: 21, 6: 112, 7: 853}
EXPECTED_GRAPH_COUNT = sum(EXPECTED_GRAPH_COUNTS.values())
PAPER_WL_COLLISIONS = 20

METHODS = (
    ("l2_degree", "L2 degree multiset"),
    ("l3_degree", "L3 degree multiset"),
    ("wl", "Stable 1-WL"),
    ("wl_l2", "WL(L2(G))"),
    ("wl_enriched_l2", "WL(L2^WL(G))"),
    ("wl_l2_degree", "WL-L2 degree multiset"),
)
METHOD_LABELS = dict(METHODS)


def load_dataset(path):
    path = Path(path)
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if payload.get("schema_version") != DATASET_SCHEMA_VERSION:
        raise ValueError("Unsupported distinguishing-graphs dataset schema")

    records = payload.get("graphs", [])
    if len(records) != EXPECTED_GRAPH_COUNT:
        raise ValueError(
            "Expected {} distinguishing graphs, found {}".format(
                EXPECTED_GRAPH_COUNT, len(records)
            )
        )

    graphs = []
    observed_counts = {}
    for expected_id, record in enumerate(records):
        if int(record["graph_id"]) != expected_id:
            raise ValueError("Graph IDs must be contiguous and ordered")
        node_count = int(record["num_nodes"])
        graph = nx.Graph()
        graph.add_nodes_from(range(node_count))
        graph.add_edges_from(
            (int(edge[0]), int(edge[1])) for edge in record["edges"]
        )
        if graph.number_of_nodes() != node_count:
            raise ValueError("Invalid node count for graph {}".format(expected_id))
        if graph.number_of_edges() != int(record["num_edges"]):
            raise ValueError("Invalid edge count for graph {}".format(expected_id))
        if graph.is_multigraph() or nx.number_of_selfloops(graph):
            raise ValueError("Dataset graphs must be simple")
        if not nx.is_connected(graph):
            raise ValueError("Dataset graph {} is disconnected".format(expected_id))
        observed_counts[node_count] = observed_counts.get(node_count, 0) + 1
        graph.graph.update(record)
        graphs.append(graph)

    if observed_counts != EXPECTED_GRAPH_COUNTS:
        raise ValueError(
            "Unexpected graph-count distribution: {}".format(observed_counts)
        )
    return payload, graphs


def canonical_histogram(histogram):
    return tuple(sorted((int(key), int(value)) for key, value in histogram.items()))
