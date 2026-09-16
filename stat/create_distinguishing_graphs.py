"""Create the 995 connected unlabeled graphs used by Seeliger et al."""

import argparse
import sys
from collections import Counter
from pathlib import Path

import networkx as nx

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brec_common import write_json_atomic  # noqa: E402
from distinguishing_common import (  # noqa: E402
    DATASET_SCHEMA_VERSION,
    EXPECTED_GRAPH_COUNT,
    EXPECTED_GRAPH_COUNTS,
)


def create_dataset(output_file="run/datasets/distinguishing_graphs.json"):
    selected = []
    for atlas_index, atlas_graph in enumerate(nx.graph_atlas_g()):
        node_count = atlas_graph.number_of_nodes()
        if not 2 <= node_count <= 7 or not nx.is_connected(atlas_graph):
            continue
        graph = nx.convert_node_labels_to_integers(
            atlas_graph, ordering="sorted"
        )
        edges = sorted(
            [min(int(u), int(v)), max(int(u), int(v))]
            for u, v in graph.edges()
        )
        selected.append({
            "atlas_index": atlas_index,
            "num_nodes": node_count,
            "num_edges": len(edges),
            "edges": edges,
        })

    selected.sort(key=lambda item: (
        item["num_nodes"], item["num_edges"], item["edges"]
    ))
    for graph_id, record in enumerate(selected):
        record["graph_id"] = graph_id

    counts = Counter(record["num_nodes"] for record in selected)
    if len(selected) != EXPECTED_GRAPH_COUNT or dict(counts) != EXPECTED_GRAPH_COUNTS:
        raise RuntimeError(
            "NetworkX graph atlas did not produce the paper dataset: "
            "count={}, distribution={}".format(len(selected), dict(counts))
        )

    payload = {
        "schema_version": DATASET_SCHEMA_VERSION,
        "name": "Seeliger et al. Distinguishing Graphs",
        "paper": "Graph Product Representations",
        "paper_path": "tests/Seeliger et al. - Graph Product Representations.pdf",
        "source": "networkx.graph_atlas_g",
        "networkx_version": nx.__version__,
        "selection": (
            "All non-isomorphic, unlabeled, connected simple graphs with "
            "2 through 7 vertices; the one-vertex graph is excluded."
        ),
        "graph_count": len(selected),
        "counts_by_num_nodes": {
            str(key): counts[key] for key in sorted(counts)
        },
        "graphs": selected,
    }
    write_json_atomic(output_file, payload)
    print("Wrote {} distinguishing graphs to {}.".format(
        len(selected), output_file
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", default="run/datasets/distinguishing_graphs.json"
    )
    args = parser.parse_args()
    create_dataset(args.output)


if __name__ == "__main__":
    main()
