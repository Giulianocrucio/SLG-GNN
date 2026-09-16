"""Build each BREC L2 graph once with resumable pair-level timeouts."""

import argparse
import csv
import gc
import multiprocessing as mp
import os
import random
import socket
import sys
import time
from pathlib import Path

import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brec_common import (  # noqa: E402
    L2_PAIR_TIMEOUT_SECONDS,
    TIMING_PASSES,
    TIMING_SEED,
    benchmark_environment_signature,
    get_brec_category,
    load_couples,
    sha256_file,
    sha256_paths,
    write_json_atomic,
)
from graphgym.contrib.transform.slg2_transform import L2Transform  # noqa: E402
from tools.memory_isolation import (  # noqa: E402
    child_exit_status,
    is_out_of_memory_error,
    limit_additional_address_space,
    worker_allocation_budget_bytes,
)


TRANSFORM_SCHEMA_VERSION = 2
FIELDNAMES = (
    "schema_version",
    "run_config",
    "timing_pass",
    "graph_id",
    "pair_id",
    "category",
    "status",
    "seconds",
    "n_nodes",
    "n_edges",
    "l2_nodes",
    "l2_edges",
    "cache_path",
    "hostname",
    "slurm_job_id",
    "error",
)


def _undirected_edge_count(graph):
    if not hasattr(graph, "edge_index"):
        return 0
    source, target = graph.edge_index
    return int((source < target).sum().item())


def _transform_worker(send_connection, graph, out_path, memory_budget):
    """Time only L2Transform; serialization is deliberately excluded."""
    limit_additional_address_space(memory_budget)
    temporary_path = out_path + ".{}.tmp".format(os.getpid())
    try:
        start_ns = time.perf_counter_ns()
        l2_graph = L2Transform()(graph)
        elapsed = (time.perf_counter_ns() - start_ns) / 1_000_000_000
        l2_graph.id = int(graph.id)

        if not os.path.exists(out_path):
            torch.save(l2_graph, temporary_path)
            os.replace(temporary_path, out_path)

        send_connection.send({
            "status": "ok",
            "seconds": elapsed,
            "l2_nodes": int(l2_graph.l2_node_mapping.size(1)),
            "l2_edges": int(l2_graph.l2_edge_index.size(1) // 2),
        })
    except BaseException as error:
        send_connection.send({
            "status": "oom" if is_out_of_memory_error(error) else "error",
            "error": "{}: {}".format(type(error).__name__, error),
        })
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        send_connection.close()


def _transform_isolated(graph, out_path, memory_budget, timeout_seconds):
    context = mp.get_context("spawn")
    receive_connection, send_connection = context.Pipe(duplex=False)
    process = context.Process(
        target=_transform_worker,
        args=(send_connection, graph, out_path, memory_budget),
    )
    process.start()
    send_connection.close()
    process.join(timeout_seconds)

    if process.is_alive():
        process.terminate()
        process.join(10)
        if process.is_alive():
            process.kill()
            process.join()
        temporary_path = out_path + ".{}.tmp".format(process.pid)
        if os.path.exists(temporary_path):
            try:
                os.remove(temporary_path)
            except OSError:
                pass
        receive_connection.close()
        return {
            "status": "timeout",
            "seconds": timeout_seconds,
            "error": "L2 pair construction exceeded the {:.3f} s remaining "
                     "pair budget".format(timeout_seconds),
        }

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
        "error": detail,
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
                int(old_schema) == TRANSFORM_SCHEMA_VERSION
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
    print("Archived incompatible transform timings as {}.".format(archive))


def _load_completed(path, run_config, cache_dir):
    if not path.exists():
        return set()
    retained = []
    completed = set()
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or []) != set(FIELDNAMES):
            raise ValueError("Unexpected L2 timing CSV columns")
        for row in reader:
            try:
                key = (int(row["timing_pass"]), int(row["graph_id"]))
            except (KeyError, TypeError, ValueError):
                continue
            if row.get("run_config") != run_config:
                raise ValueError("Mixed L2 transform run configurations")
            status = row.get("status")
            cache_exists = (cache_dir / "graph_{}.pt".format(key[1])).exists()
            if ((status == "ok" and cache_exists)
                    or status in {"oom", "timeout"}):
                completed.add(key)
                retained.append(row)

    if len(retained) != sum(1 for _ in _read_rows(path)):
        _rewrite_rows(path, retained)
        print("Removed retryable or cache-incomplete L2 timing rows.")
    return completed


def _read_rows(path):
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            yield row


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


def create_l2_pairs(
    input_file="run/datasets/couples.npy",
    cache_root="run/datasets/couples_l2_graphs",
    manifest_file="run/datasets/couples_l2_graphs/active_manifest.json",
    timing_file="stat/results/l2_transform_times.csv",
    system_file="stat/results/system_info.json",
    passes=TIMING_PASSES,
    pair_limit=None,
):
    input_path = Path(input_file)
    couples = load_couples(input_path)
    if pair_limit is not None:
        couples = [graph for graph in couples if int(graph.id) // 2 < pair_limit]

    transform_paths = (
        REPO_ROOT / "graphgym/contrib/transform/slg2_transform.py",
        REPO_ROOT / "graphgym/contrib/slg2/slg2lib.cpp",
    )
    couples_hash = sha256_file(input_path)
    transform_hash = sha256_paths(transform_paths)
    benchmark_hash = sha256_paths((
        Path(__file__),
        Path(__file__).parent / "brec_common.py",
        Path(__file__).parent / "tools/memory_isolation.py",
    ))
    cache_key = "{}-{}".format(couples_hash[:12], transform_hash[:12])
    cache_root_path = Path(cache_root)
    cache_dir = cache_root_path / ("cache_" + cache_key)
    cache_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = Path(manifest_file)
    manifest_payload = {
        "schema_version": TRANSFORM_SCHEMA_VERSION,
        "cache_key": cache_key,
        "cache_dir": os.path.relpath(str(cache_dir), str(Path.cwd())),
        "couples_path": str(input_path),
        "couples_sha256": couples_hash,
        "transform_sha256": transform_hash,
        "timing_passes": 1,
        "timing_scope": "L2Transform only; torch.save excluded",
        "pair_timeout_seconds": L2_PAIR_TIMEOUT_SECONDS,
        "pair_timeout_scope": "both BREC graphs share one wall-clock budget",
    }
    write_json_atomic(manifest_path, manifest_payload)

    memory_budget = worker_allocation_budget_bytes()
    environment_hash = benchmark_environment_signature(system_file)
    run_config = (
        "schema={};couples={};transform={};benchmark={};passes=1;seed={};"
        "environment={};worker_budget={};scope=L2Transform_only;"
        "isolation=spawn;pair_timeout_seconds={};pair_limit={}"
    ).format(
        TRANSFORM_SCHEMA_VERSION,
        couples_hash,
        transform_hash,
        benchmark_hash,
        TIMING_SEED,
        environment_hash,
        memory_budget,
        L2_PAIR_TIMEOUT_SECONDS,
        pair_limit,
    )
    timing_path = Path(timing_file)
    timing_path.parent.mkdir(parents=True, exist_ok=True)
    _archive_incompatible(timing_path, run_config)
    completed = _load_completed(timing_path, run_config, cache_dir)
    completed_status = {}
    if timing_path.exists():
        for row in _read_rows(timing_path):
            try:
                completed_status[(
                    int(row["timing_pass"]), int(row["graph_id"])
                )] = row.get("status", "")
            except (KeyError, TypeError, ValueError):
                continue

    print(
        "L2 cache key {}. Each worker may allocate about {:.2f} GiB."
        .format(cache_key, memory_budget / 1024 ** 3)
    )

    graphs = {int(graph.id): graph for graph in couples}
    pair_ids = sorted(set(graph_id // 2 for graph_id in graphs))
    random.Random(TIMING_SEED + 1).shuffle(pair_ids)
    progress = tqdm(pair_ids, desc="One-shot L2 construction")
    for pair_id in progress:
        pair_start = time.monotonic()
        pair_timed_out = any(
            completed_status.get((1, graph_id)) == "timeout"
            for graph_id in (2 * pair_id, 2 * pair_id + 1)
        )
        for graph_id in (2 * pair_id, 2 * pair_id + 1):
            graph = graphs[graph_id]
            key = (1, graph_id)
            if key in completed:
                continue
            out_path = cache_dir / "graph_{}.pt".format(graph_id)
            if out_path.exists():
                result = {
                    "status": "ok",
                    "error": "recovered_existing_cache_without_timing",
                }
            else:
                remaining = L2_PAIR_TIMEOUT_SECONDS - (
                    time.monotonic() - pair_start
                )
                if pair_timed_out or remaining <= 0:
                    result = {
                        "status": "timeout",
                        "seconds": max(0.0, remaining),
                        "error": "shared pair timeout expired before this graph",
                    }
                else:
                    result = _transform_isolated(
                        graph, str(out_path), memory_budget, remaining
                    )
                pair_timed_out = result["status"] == "timeout"
            row = {
                "schema_version": TRANSFORM_SCHEMA_VERSION,
                "run_config": run_config,
                "timing_pass": 1,
                "graph_id": graph_id,
                "pair_id": pair_id,
                "category": get_brec_category(pair_id),
                "status": result["status"],
                "seconds": result.get("seconds"),
                "n_nodes": int(graph.num_nodes),
                "n_edges": _undirected_edge_count(graph),
                "l2_nodes": result.get("l2_nodes"),
                "l2_edges": result.get("l2_edges"),
                "cache_path": str(out_path),
                "hostname": socket.gethostname(),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
                "error": result.get("error", ""),
            }
            _append_row(timing_path, row)
            completed.add(key)
            completed_status[key] = result["status"]
            if result["status"] != "ok":
                print("L2 transform {} for graph {} (pair {}): {}".format(
                    result["status"], graph_id, pair_id,
                    result.get("error", ""),
                ))
            gc.collect()

    expected = len(couples)
    print("L2 transform stage complete: {}/{} rows.".format(
        len(completed), expected
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="run/datasets/couples.npy")
    parser.add_argument("--cache-root", default="run/datasets/couples_l2_graphs")
    parser.add_argument(
        "--manifest",
        default="run/datasets/couples_l2_graphs/active_manifest.json",
    )
    parser.add_argument(
        "--timings", default="stat/results/l2_transform_times.csv"
    )
    parser.add_argument("--system", default="stat/results/system_info.json")
    parser.add_argument(
        "--passes", type=int, default=TIMING_PASSES,
        help="Retained for CLI compatibility; explicit L2 is always run once.",
    )
    parser.add_argument("--pair-limit", type=int, default=None)
    args = parser.parse_args()
    create_l2_pairs(
        input_file=args.input,
        cache_root=args.cache_root,
        manifest_file=args.manifest,
        timing_file=args.timings,
        system_file=args.system,
        passes=args.passes,
        pair_limit=args.pair_limit,
    )


if __name__ == "__main__":
    main()
