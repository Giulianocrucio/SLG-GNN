"""Create and validate the normalized 800-graph BREC comparison dataset."""

import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
from torch_geometric.utils import from_networkx

from brec_common import (
    BREC_PAIR_NUM,
    load_couples,
    sha256_file,
    write_json_atomic,
)


RELABELINGS_PER_GRAPH = 32
GRAPHS_PER_BENCHMARK_PAIR = 2 * RELABELINGS_PER_GRAPH
PAIR_SCHEMA_VERSION = 1


def _manifest_matches(manifest_path, input_path, output_path):
    if not manifest_path.exists() or not output_path.exists():
        return False
    try:
        with manifest_path.open("r", encoding="utf-8") as stream:
            manifest = json.load(stream)
        if manifest.get("schema_version") != PAIR_SCHEMA_VERSION:
            return False
        if manifest.get("couples_sha256") != sha256_file(output_path):
            return False
        if input_path.exists():
            return manifest.get("brec_v3_sha256") == sha256_file(input_path)
        return True
    except (OSError, ValueError, KeyError):
        return False


def _write_manifest(input_path, output_path, manifest_path):
    payload = {
        "schema_version": PAIR_SCHEMA_VERSION,
        "brec_v3_path": str(input_path),
        "brec_v3_sha256": (
            sha256_file(input_path) if input_path.exists() else None
        ),
        "couples_path": str(output_path),
        "couples_sha256": sha256_file(output_path),
        "benchmark_pairs": BREC_PAIR_NUM,
        "raw_graphs_per_pair": GRAPHS_PER_BENCHMARK_PAIR,
        "selected_offsets": [0, 1],
    }
    write_json_atomic(manifest_path, payload)


def extract_couples(
    input_file="run/datasets/brec_v3.npy",
    output_file="run/datasets/couples.npy",
    manifest_file="run/datasets/couples_manifest.json",
    force=False,
):
    input_path = Path(input_file)
    output_path = Path(output_file)
    manifest_path = Path(manifest_file)

    if not force and output_path.exists():
        try:
            load_couples(output_path)
            if _manifest_matches(manifest_path, input_path, output_path):
                print("Validated existing normalized BREC pairs; reusing {}.".format(
                    output_path
                ))
                return
            if not input_path.exists():
                print(
                    "Warning: reusing validated {} because {} is unavailable; "
                    "the output hash will still be recorded for reproducibility."
                    .format(output_path, input_path)
                )
                _write_manifest(input_path, output_path, manifest_path)
                return
            print("Pair manifest is absent or stale; regenerating normalized pairs.")
        except (OSError, ValueError) as error:
            print("Existing normalized pairs are invalid: {}".format(error))

    if not input_path.exists():
        raise FileNotFoundError(
            "Neither a reusable normalized dataset nor the source BREC file "
            "is available. Expected {}.".format(input_path)
        )

    print("Loading dataset from {}...".format(input_path))
    data = np.load(str(input_path), allow_pickle=True)
    required_graphs = BREC_PAIR_NUM * GRAPHS_PER_BENCHMARK_PAIR
    if len(data) < required_graphs:
        raise ValueError(
            "BREC data contains {} graphs, but at least {} are required."
            .format(len(data), required_graphs)
        )

    pyg_data_list = []
    for pair_id in range(BREC_PAIR_NUM):
        raw_index = pair_id * GRAPHS_PER_BENCHMARK_PAIR
        raw_graphs = (data[raw_index], data[raw_index + 1])
        for side, raw_graph in enumerate(raw_graphs):
            graph_bytes = (
                raw_graph.strip() if isinstance(raw_graph, bytes) else raw_graph
            )
            pyg_graph = from_networkx(nx.from_graph6_bytes(graph_bytes))
            pyg_graph.id = 2 * pair_id + side
            pyg_data_list.append(pyg_graph)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_array = np.empty(len(pyg_data_list), dtype=object)
    output_array[:] = pyg_data_list
    temporary_path = output_path.with_name(output_path.name + ".tmp.npy")
    try:
        np.save(str(temporary_path), output_array)
        temporary_path.replace(output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    load_couples(output_path)
    _write_manifest(input_path, output_path, manifest_path)
    print("Saved and validated {} normalized BREC graphs.".format(
        len(pyg_data_list)
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="run/datasets/brec_v3.npy")
    parser.add_argument("--output", default="run/datasets/couples.npy")
    parser.add_argument(
        "--manifest", default="run/datasets/couples_manifest.json"
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    extract_couples(
        input_file=args.input,
        output_file=args.output,
        manifest_file=args.manifest,
        force=args.force,
    )


if __name__ == "__main__":
    main()
