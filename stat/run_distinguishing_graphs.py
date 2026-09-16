"""Evaluate the SLG/WL invariants on the paper's 995-graph dataset."""

import argparse
import csv
import datetime
import itertools
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch_geometric.data import Data
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brec_common import sha256_file, sha256_paths, write_json_atomic  # noqa: E402
from distinguishing_common import (  # noqa: E402
    METHODS,
    RESULT_SCHEMA_VERSION,
    canonical_histogram,
    load_dataset,
)
from graphgym.contrib.transform.slg2_transform import L2Transform  # noqa: E402
from tools.direct_dense_l3_only import exact_direct_dense_l3_degrees  # noqa: E402
from tools.direct_dense_only import exact_direct_dense_degrees  # noqa: E402
from tools.direct_dense_wl import (  # noqa: E402
    exact_direct_dense_wl_distinguishes,
    exact_edge_index_wl_distinguishes,
    exact_wl_enriched_l2_distinguishes,
    exact_wl_l2_degree_distinguishes,
)


COLLISION_FIELDNAMES = (
    "schema_version",
    "method",
    "collision_class",
    "graph_id_1",
    "graph_id_2",
    "nodes_1",
    "nodes_2",
    "edges_1",
    "edges_2",
)


def _atomic_csv(path, fieldnames, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".{}.tmp".format(os.getpid()))
    try:
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def _pyg_graph(graph):
    edges = sorted(
        (min(int(u), int(v)), max(int(u), int(v)))
        for u, v in graph.edges()
    )
    if edges:
        one_direction = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_index = torch.cat(
            (one_direction, one_direction.flip(0)), dim=1
        )
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    return Data(edge_index=edge_index, num_nodes=graph.number_of_nodes())


def _explicit_l2_graphs(graphs):
    transform = L2Transform()
    transformed = []
    for graph in tqdm(graphs, desc="Construct each explicit L2 graph once"):
        l2_graph = transform(_pyg_graph(graph))
        node_count = int(l2_graph.l2_node_mapping.size(1))
        edge_index = l2_graph.l2_edge_index
        degrees = torch.bincount(
            edge_index[0], minlength=node_count
        ).tolist()
        transformed.append({
            "graph": l2_graph,
            "node_count": node_count,
            "edge_count": int(edge_index.size(1) // 2),
            "degree_multiset": tuple(sorted(int(item) for item in degrees)),
            "edge_index": edge_index,
        })
    return transformed


def _classes_from_fingerprints(fingerprints):
    grouped = defaultdict(list)
    for graph_id, fingerprint in enumerate(fingerprints):
        grouped[fingerprint].append(graph_id)
    return list(grouped.values())


def _classes_from_comparator(items, coarse_keys, distinguishes, description):
    buckets = defaultdict(list)
    for graph_id, key in enumerate(coarse_keys):
        buckets[key].append(graph_id)

    classes = []
    progress = tqdm(
        sorted(buckets.values(), key=lambda item: item[0]),
        desc=description,
    )
    for bucket in progress:
        bucket_classes = []
        for graph_id in bucket:
            for equivalence_class in bucket_classes:
                representative = equivalence_class[0]
                if not distinguishes(
                    items[representative], items[graph_id]
                ):
                    equivalence_class.append(graph_id)
                    break
            else:
                bucket_classes.append([graph_id])
        classes.extend(bucket_classes)
    return classes


def _original_coarse_key(graph):
    return (
        graph.number_of_nodes(),
        graph.number_of_edges(),
        tuple(sorted(int(degree) for _, degree in graph.degree())),
    )


def _summarize_classes(method, classes, graphs, total_pairs):
    collision_rows = []
    collision_pairs_by_order = defaultdict(int)
    colliding_sizes = []
    for class_id, equivalence_class in enumerate(classes):
        if len(equivalence_class) < 2:
            continue
        colliding_sizes.append(len(equivalence_class))
        for first, second in itertools.combinations(equivalence_class, 2):
            graph1 = graphs[first]
            graph2 = graphs[second]
            order_key = "{}-{}".format(
                min(graph1.number_of_nodes(), graph2.number_of_nodes()),
                max(graph1.number_of_nodes(), graph2.number_of_nodes()),
            )
            collision_pairs_by_order[order_key] += 1
            collision_rows.append({
                "schema_version": RESULT_SCHEMA_VERSION,
                "method": method,
                "collision_class": class_id,
                "graph_id_1": first,
                "graph_id_2": second,
                "nodes_1": graph1.number_of_nodes(),
                "nodes_2": graph2.number_of_nodes(),
                "edges_1": graph1.number_of_edges(),
                "edges_2": graph2.number_of_edges(),
            })

    collision_count = len(collision_rows)
    graphs_in_collisions = sum(colliding_sizes)
    return ({
        "method": method,
        "graph_count": len(graphs),
        "total_nonisomorphic_pairs": total_pairs,
        "collision_pairs": collision_count,
        "distinguished_pairs": total_pairs - collision_count,
        "distinguishing_power": (
            (total_pairs - collision_count) / total_pairs
            if total_pairs else None
        ),
        "equivalence_classes": len(classes),
        "singleton_classes": sum(len(item) == 1 for item in classes),
        "colliding_classes": len(colliding_sizes),
        "graphs_in_collisions": graphs_in_collisions,
        "largest_collision_class": max(colliding_sizes or [1]),
        "collision_pairs_by_order": dict(sorted(
            collision_pairs_by_order.items()
        )),
    }, collision_rows)


def run_experiment(
    dataset_file="run/datasets/distinguishing_graphs.json",
    output_file="stat/results/distinguishing_graphs_results.json",
    collision_file="stat/results/distinguishing_graphs_collisions.csv",
    limit=None,
):
    dataset_path = Path(dataset_file)
    dataset_metadata, graphs = load_dataset(dataset_path)
    if limit is not None:
        if limit < 2:
            raise ValueError("--limit must be at least 2")
        graphs = graphs[:limit]

    total_pairs = len(graphs) * (len(graphs) - 1) // 2
    l2_fingerprints = [
        canonical_histogram(exact_direct_dense_degrees(graph))
        for graph in tqdm(graphs, desc="Compute implicit L2 degree multisets")
    ]
    l3_fingerprints = [
        canonical_histogram(exact_direct_dense_l3_degrees(graph))
        for graph in tqdm(graphs, desc="Compute implicit L3 degree multisets")
    ]
    explicit_l2 = _explicit_l2_graphs(graphs)
    original_coarse_keys = [_original_coarse_key(graph) for graph in graphs]
    l2_coarse_keys = [
        (
            item["node_count"],
            item["edge_count"],
            item["degree_multiset"],
        )
        for item in explicit_l2
    ]

    classes_by_method = {
        "l2_degree": _classes_from_fingerprints(l2_fingerprints),
        "l3_degree": _classes_from_fingerprints(l3_fingerprints),
        "wl": _classes_from_comparator(
            graphs,
            original_coarse_keys,
            exact_direct_dense_wl_distinguishes,
            "Partition by stable 1-WL",
        ),
        "wl_l2": _classes_from_comparator(
            explicit_l2,
            l2_coarse_keys,
            lambda first, second: exact_edge_index_wl_distinguishes(
                first["node_count"], first["edge_index"],
                second["node_count"], second["edge_index"],
            ),
            "Partition by WL(L2(G))",
        ),
        "wl_enriched_l2": _classes_from_comparator(
            [item["graph"] for item in explicit_l2],
            l2_coarse_keys,
            exact_wl_enriched_l2_distinguishes,
            "Partition by WL(L2^WL(G))",
        ),
        "wl_l2_degree": _classes_from_comparator(
            graphs,
            l2_fingerprints,
            exact_wl_l2_degree_distinguishes,
            "Partition by WL-L2 degree",
        ),
    }

    summaries = {}
    collision_rows = []
    for method, _ in METHODS:
        summary, method_rows = _summarize_classes(
            method, classes_by_method[method], graphs, total_pairs
        )
        summaries[method] = summary
        collision_rows.extend(method_rows)

    source_paths = (
        Path(__file__),
        Path(__file__).parent / "distinguishing_common.py",
        Path(__file__).parent / "tools/direct_dense_only.cpp",
        Path(__file__).parent / "tools/direct_dense_only.py",
        Path(__file__).parent / "tools/direct_dense_l3_only.cpp",
        Path(__file__).parent / "tools/direct_dense_l3_only.py",
        Path(__file__).parent / "tools/direct_dense_wl.cpp",
        Path(__file__).parent / "tools/direct_dense_wl.py",
        REPO_ROOT / "graphgym/contrib/transform/slg2_transform.py",
        REPO_ROOT / "graphgym/contrib/slg2/slg2lib.cpp",
    )
    payload = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "generated_at_utc": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
        "dataset_path": str(dataset_path),
        "dataset_sha256": sha256_file(dataset_path),
        "dataset_graph_count": len(graphs),
        "full_dataset_graph_count": dataset_metadata["graph_count"],
        "limit": limit,
        "total_nonisomorphic_pairs": total_pairs,
        "method_order": [key for key, _ in METHODS],
        "methods": summaries,
        "collision_row_count": len(collision_rows),
        "source_sha256": sha256_paths(source_paths),
        "definitions": {
            "l2_degree": "Exact degree multiset of the full L2(G)",
            "l3_degree": "Exact degree multiset of the full L3(G)",
            "wl": "Stable joint 1-WL on G",
            "wl_l2": "Stable joint 1-WL on explicitly constructed L2(G)",
            "wl_enriched_l2": (
                "Stable joint 1-WL on G, endpoint-color initialization of "
                "the already-constructed L2(G), then stable joint 1-WL"
            ),
            "wl_l2_degree": (
                "Implicit exact L2 degree paired with the stable-WL-derived "
                "types of both original edges"
            ),
        },
    }
    _atomic_csv(collision_file, COLLISION_FIELDNAMES, collision_rows)
    write_json_atomic(output_file, payload)
    print("Evaluated {} methods on {} graphs ({} pairs).".format(
        len(METHODS), len(graphs), total_pairs
    ))
    for method, label in METHODS:
        print("{}: {} collision pairs".format(
            label, summaries[method]["collision_pairs"]
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", default="run/datasets/distinguishing_graphs.json"
    )
    parser.add_argument(
        "--output",
        default="stat/results/distinguishing_graphs_results.json",
    )
    parser.add_argument(
        "--collisions",
        default="stat/results/distinguishing_graphs_collisions.csv",
    )
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    run_experiment(
        dataset_file=args.dataset,
        output_file=args.output,
        collision_file=args.collisions,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
