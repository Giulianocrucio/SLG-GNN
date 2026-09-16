"""Run cached-L2 methods once and repeat the implicit BREC methods."""

import argparse
import csv
import gc
import json
import multiprocessing as mp
import os
import random
import socket
import sys
import time
from pathlib import Path

import networkx as nx
import torch
from torch_geometric.utils import to_networkx
from tqdm import tqdm

from brec_common import (
    BREC_METHODS,
    NETWORKX_BASELINE_ITERATIONS,
    ONE_SHOT_METHODS,
    TIMING_PASSES,
    TIMING_SEED,
    active_l2_cache_dir,
    benchmark_environment_signature,
    build_pairs,
    get_brec_category,
    load_couples,
    sha256_file,
    sha256_paths,
)
from tools import fwl_helper
from tools.direct_dense_l3_only import exact_direct_dense_l3_degrees
from tools.direct_dense_only import exact_direct_dense_degrees
from tools.direct_dense_wl import (
    exact_direct_dense_wl_distinguishes,
    exact_edge_index_wl_distinguishes,
    exact_wl_enriched_l2_distinguishes,
    exact_wl_l2_degree_distinguishes,
)
from tools.memory_isolation import (
    child_exit_status,
    is_out_of_memory_error,
    limit_additional_address_space,
    worker_allocation_budget_bytes,
)
from tools.wl_library_baseline import (
    NETWORKX_WL_ITERATIONS,
    networkx_wl_distinguishes,
)


EXPERIMENT_SCHEMA_VERSION = 4
METHODS = BREC_METHODS
METHOD_KEYS = tuple(key for key, _ in METHODS)
if NETWORKX_WL_ITERATIONS != NETWORKX_BASELINE_ITERATIONS:
    raise RuntimeError("NetworkX WL iteration constants are inconsistent")
FIELDNAMES = (
    "schema_version",
    "run_config",
    "timing_pass",
    "graph_id",
    "category",
    "method",
    "status",
    "distinguished",
    "seconds",
    "n_nodes_1",
    "n_nodes_2",
    "n_edges_1",
    "n_edges_2",
    "detail",
    "hostname",
    "slurm_job_id",
)


def _load_torch_object(path):
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError as error:
        if "weights_only" not in str(error):
            raise
        return torch.load(str(path), map_location="cpu")


def _time_operation(operation):
    gc_was_enabled = gc.isenabled()
    if gc_was_enabled:
        gc.disable()
    start_ns = time.perf_counter_ns()
    try:
        value = operation()
    finally:
        elapsed = (time.perf_counter_ns() - start_ns) / 1_000_000_000
        if gc_was_enabled:
            gc.enable()
    return value, elapsed


def _adjacency_matrix(graph):
    return nx.to_numpy_array(
        graph, nodelist=list(graph.nodes()), dtype=bool
    )


def _fwl_worker(send_connection, graph1, graph2, memory_budget):
    limit_additional_address_space(memory_budget)
    try:
        start_ns = time.perf_counter_ns()
        adjacency1 = _adjacency_matrix(graph1)
        adjacency2 = _adjacency_matrix(graph2)
        match, _, _ = fwl_helper.test_fwl_isomorphism(
            adjacency1, adjacency2, k=3
        )
        elapsed = (time.perf_counter_ns() - start_ns) / 1_000_000_000
        send_connection.send({
            "status": "ok",
            "distinguished": not match,
            "seconds": elapsed,
        })
    except BaseException as error:
        send_connection.send({
            "status": "oom" if is_out_of_memory_error(error) else "error",
            "detail": "{}: {}".format(type(error).__name__, error),
        })
    finally:
        send_connection.close()


def _wl_l2_worker(send_connection, path1, path2, memory_budget):
    limit_additional_address_space(memory_budget)
    try:
        graph1 = _load_torch_object(path1)
        graph2 = _load_torch_object(path2)
        node_count1 = int(graph1.l2_node_mapping.size(1))
        node_count2 = int(graph2.l2_node_mapping.size(1))
        start_ns = time.perf_counter_ns()
        distinguished = exact_edge_index_wl_distinguishes(
            node_count1,
            graph1.l2_edge_index,
            node_count2,
            graph2.l2_edge_index,
        )
        elapsed = (time.perf_counter_ns() - start_ns) / 1_000_000_000
        send_connection.send({
            "status": "ok",
            "distinguished": distinguished,
            "seconds": elapsed,
            "detail": json.dumps({
                "l2_nodes": [node_count1, node_count2],
                "l2_edges": [
                    int(graph1.l2_edge_index.size(1) // 2),
                    int(graph2.l2_edge_index.size(1) // 2),
                ],
            }, sort_keys=True),
        })
    except BaseException as error:
        send_connection.send({
            "status": "oom" if is_out_of_memory_error(error) else "error",
            "detail": "{}: {}".format(type(error).__name__, error),
        })
    finally:
        send_connection.close()


def _wl_enriched_l2_worker(send_connection, path1, path2, memory_budget):
    """Time both WL passes while excluding cache loading and L2 creation."""
    limit_additional_address_space(memory_budget)
    try:
        graph1 = _load_torch_object(path1)
        graph2 = _load_torch_object(path2)
        node_count1 = int(graph1.l2_node_mapping.size(1))
        node_count2 = int(graph2.l2_node_mapping.size(1))
        start_ns = time.perf_counter_ns()
        distinguished = exact_wl_enriched_l2_distinguishes(graph1, graph2)
        elapsed = (time.perf_counter_ns() - start_ns) / 1_000_000_000
        send_connection.send({
            "status": "ok",
            "distinguished": distinguished,
            "seconds": elapsed,
            "detail": json.dumps({
                "l2_nodes": [node_count1, node_count2],
                "l2_edges": [
                    int(graph1.l2_edge_index.size(1) // 2),
                    int(graph2.l2_edge_index.size(1) // 2),
                ],
                "timing_scope": "original_WL_plus_coloring_plus_L2_WL",
                "l2_construction_included": False,
            }, sort_keys=True),
        })
    except BaseException as error:
        send_connection.send({
            "status": "oom" if is_out_of_memory_error(error) else "error",
            "detail": "{}: {}".format(type(error).__name__, error),
        })
    finally:
        send_connection.close()


def _run_isolated(target, args, memory_budget):
    context = mp.get_context("spawn")
    receive_connection, send_connection = context.Pipe(duplex=False)
    process = context.Process(
        target=target,
        args=(send_connection,) + tuple(args) + (memory_budget,),
    )
    process.start()
    send_connection.close()
    process.join()
    payload = None
    if receive_connection.poll():
        try:
            payload = receive_connection.recv()
        except EOFError:
            pass
    receive_connection.close()
    if payload is not None:
        return payload
    detail = child_exit_status(process.exitcode)
    return {
        "status": "oom" if process.exitcode and process.exitcode < 0 else "error",
        "detail": detail,
    }


def _archive_incompatible(path, run_config):
    if not path.exists():
        return
    compatible = False
    old_schema = "unknown"
    try:
        with path.open("r", newline="", encoding="utf-8-sig") as stream:
            row = next(csv.DictReader(stream), None)
        if row:
            old_schema = row.get("schema_version", "unknown")
            compatible = (
                int(old_schema) == EXPERIMENT_SCHEMA_VERSION
                and row.get("run_config") == run_config
            )
    except (OSError, TypeError, ValueError):
        pass
    if compatible:
        return
    timestamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    archive = path.with_name(
        "{}.schema-{}.{}.bak".format(path.name, old_schema, timestamp)
    )
    path.replace(archive)
    print("Archived incompatible experiment rows as {}.".format(archive))


def _load_completed(path, run_config):
    if not path.exists():
        return set()
    retained = []
    completed = set()
    total = 0
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or []) != set(FIELDNAMES):
            raise ValueError("Unexpected experiment CSV columns")
        for row in reader:
            total += 1
            try:
                key = (
                    int(row["timing_pass"]),
                    int(row["graph_id"]),
                    row["method"],
                )
            except (KeyError, TypeError, ValueError):
                continue
            if row.get("run_config") != run_config:
                raise ValueError("Mixed experiment run configurations")
            status = row.get("status")
            detail = row.get("detail", "")
            # A transformation timeout is terminal and must remain remembered
            # across resumed jobs. Other unavailable rows may become runnable
            # after a repaired/restarted cache stage and remain retryable.
            terminal_unavailable = (
                status == "unavailable"
                and detail.startswith("l2_transform_timeout")
            )
            if status in {"ok", "oom"} or terminal_unavailable:
                if key in completed:
                    raise ValueError("Duplicate completed result: {}".format(key))
                completed.add(key)
                retained.append(row)
    if len(retained) != total:
        _rewrite_rows(path, retained)
        print("Removed retryable experiment error rows.")
    return completed


def _rewrite_rows(path, rows):
    temporary = path.with_name(path.name + ".retry.tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def _append_row(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()
        os.fsync(stream.fileno())


def _evaluate_method(
    method,
    graph1,
    graph2,
    cache_paths,
    memory_budget,
    l2_timeout_graph_ids=(),
):
    if method in {"wl_l2", "wl_enriched_l2"}:
        if l2_timeout_graph_ids:
            return {
                "status": "unavailable",
                "detail": "l2_transform_timeout:graph_ids={}".format(
                    ",".join(str(item) for item in l2_timeout_graph_ids)
                ),
            }
        path1, path2 = cache_paths
        if not path1.exists() or not path2.exists():
            return {
                "status": "unavailable",
                "detail": "missing_l2_cache",
            }
        worker = (
            _wl_l2_worker if method == "wl_l2"
            else _wl_enriched_l2_worker
        )
        return _run_isolated(worker, (str(path1), str(path2)), memory_budget)
    if method == "wl_3":
        return _run_isolated(
            _fwl_worker, (graph1, graph2), memory_budget
        )

    operations = {
        "wl_cpp": lambda: exact_direct_dense_wl_distinguishes(graph1, graph2),
        "wl_networkx": lambda: networkx_wl_distinguishes(graph1, graph2),
        "l2_degree": lambda: (
            exact_direct_dense_degrees(graph1)
            != exact_direct_dense_degrees(graph2)
        ),
        "wl_l2_degree": lambda: (
            exact_wl_l2_degree_distinguishes(graph1, graph2)
        ),
        "l3_degree": lambda: (
            exact_direct_dense_l3_degrees(graph1)
            != exact_direct_dense_l3_degrees(graph2)
        ),
    }
    try:
        distinguished, elapsed = _time_operation(operations[method])
        return {
            "status": "ok",
            "distinguished": distinguished,
            "seconds": elapsed,
        }
    except BaseException as error:
        return {
            "status": "oom" if is_out_of_memory_error(error) else "error",
            "detail": "{}: {}".format(type(error).__name__, error),
        }


def run_experiment(
    couples_file="run/datasets/couples.npy",
    cache_manifest="run/datasets/couples_l2_graphs/active_manifest.json",
    output_file="stat/results/brec_experiment.csv",
    system_file="stat/results/system_info.json",
    transform_timing_file="stat/results/l2_transform_times.csv",
    passes=TIMING_PASSES,
    pair_limit=None,
):
    couples_path = Path(couples_file)
    pairs = build_pairs(load_couples(couples_path))
    if pair_limit is not None:
        pairs = {key: value for key, value in pairs.items() if key < pair_limit}

    cache_dir, cache_metadata = active_l2_cache_dir(cache_manifest)
    transform_status = {}
    transform_timing_path = Path(transform_timing_file)
    if transform_timing_path.exists():
        with transform_timing_path.open(
            "r", newline="", encoding="utf-8-sig"
        ) as stream:
            for row in csv.DictReader(stream):
                try:
                    if int(row.get("timing_pass", 0)) == 1:
                        transform_status[int(row["graph_id"])] = row.get(
                            "status", ""
                        )
                except (KeyError, TypeError, ValueError):
                    continue
    source_paths = (
        Path(__file__),
        Path(__file__).parent / "tools/direct_dense_wl.cpp",
        Path(__file__).parent / "tools/direct_dense_wl.py",
        Path(__file__).parent / "tools/direct_dense_only.cpp",
        Path(__file__).parent / "tools/direct_dense_only.py",
        Path(__file__).parent / "tools/direct_dense_l3_only.cpp",
        Path(__file__).parent / "tools/direct_dense_l3_only.py",
        Path(__file__).parent / "tools/fwl_helper.py",
        Path(__file__).parent / "tools/wl_library_baseline.py",
        Path(__file__).parent / "brec_common.py",
    )
    source_hash = sha256_paths(source_paths)
    memory_budget = worker_allocation_budget_bytes()
    environment_hash = benchmark_environment_signature(system_file)
    run_config = (
        "schema={};couples={};cache_key={};sources={};passes={};seed={};"
        "cached_l2_method_passes=1;"
        "networkx={};networkx_wl_iterations={};timing_start=loaded_graph_objects;"
        "environment={};worker_budget={};method_conversions=included;"
        "process_startup=excluded;pair_limit={}"
    ).format(
        EXPERIMENT_SCHEMA_VERSION,
        sha256_file(couples_path),
        cache_metadata["cache_key"],
        source_hash,
        passes,
        TIMING_SEED,
        nx.__version__,
        NETWORKX_WL_ITERATIONS,
        environment_hash,
        memory_budget,
        pair_limit,
    )

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _archive_incompatible(output_path, run_config)
    completed = _load_completed(output_path, run_config)
    nx_pairs = {
        pair_id: (
            to_networkx(pair[0], to_undirected=True),
            to_networkx(pair[1], to_undirected=True),
        )
        for pair_id, pair in pairs.items()
    }

    for timing_pass in range(1, passes + 1):
        pair_ids = list(nx_pairs)
        random.Random(TIMING_SEED + timing_pass).shuffle(pair_ids)
        progress = tqdm(
            pair_ids, desc="BREC methods pass {}/{}".format(timing_pass, passes)
        )
        for pair_id in progress:
            graph1, graph2 = nx_pairs[pair_id]
            methods = list(METHOD_KEYS)
            random.Random(
                TIMING_SEED + timing_pass * 1000 + pair_id
            ).shuffle(methods)
            cache_paths = (
                cache_dir / "graph_{}.pt".format(2 * pair_id),
                cache_dir / "graph_{}.pt".format(2 * pair_id + 1),
            )
            for method in methods:
                if method in ONE_SHOT_METHODS and timing_pass != 1:
                    continue
                key = (timing_pass, pair_id, method)
                if key in completed:
                    continue
                result = _evaluate_method(
                    method,
                    graph1,
                    graph2,
                    cache_paths,
                    memory_budget,
                    l2_timeout_graph_ids=tuple(
                        graph_id for graph_id in (
                            2 * pair_id, 2 * pair_id + 1
                        ) if transform_status.get(graph_id) == "timeout"
                    ),
                )
                row = {
                    "schema_version": EXPERIMENT_SCHEMA_VERSION,
                    "run_config": run_config,
                    "timing_pass": timing_pass,
                    "graph_id": pair_id,
                    "category": get_brec_category(pair_id),
                    "method": method,
                    "status": result["status"],
                    "distinguished": result.get("distinguished"),
                    "seconds": result.get("seconds"),
                    "n_nodes_1": graph1.number_of_nodes(),
                    "n_nodes_2": graph2.number_of_nodes(),
                    "n_edges_1": graph1.number_of_edges(),
                    "n_edges_2": graph2.number_of_edges(),
                    "detail": result.get("detail", ""),
                    "hostname": socket.gethostname(),
                    "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
                }
                _append_row(output_path, row)
                completed.add(key)
                if result["status"] not in {"ok", "unavailable"}:
                    print(
                        "{} {} on pair {}: {}".format(
                            method,
                            result["status"],
                            pair_id,
                            result.get("detail", ""),
                        )
                    )
            gc.collect()

    repeated_method_count = len(METHODS) - len(ONE_SHOT_METHODS)
    expected = len(pairs) * (
        len(ONE_SHOT_METHODS) + passes * repeated_method_count
    )
    print("BREC experiment complete: {}/{} method rows.".format(
        len(completed), expected
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--couples", default="run/datasets/couples.npy")
    parser.add_argument(
        "--cache-manifest",
        default="run/datasets/couples_l2_graphs/active_manifest.json",
    )
    parser.add_argument("--output", default="stat/results/brec_experiment.csv")
    parser.add_argument("--system", default="stat/results/system_info.json")
    parser.add_argument(
        "--transform-timings",
        default="stat/results/l2_transform_times.csv",
    )
    parser.add_argument("--passes", type=int, default=TIMING_PASSES)
    parser.add_argument("--pair-limit", type=int, default=None)
    args = parser.parse_args()
    run_experiment(
        couples_file=args.couples,
        cache_manifest=args.cache_manifest,
        output_file=args.output,
        system_file=args.system,
        transform_timing_file=args.transform_timings,
        passes=args.passes,
        pair_limit=args.pair_limit,
    )


if __name__ == "__main__":
    main()
