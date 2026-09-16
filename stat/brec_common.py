"""Shared constants and validation helpers for the reproducible BREC run."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np


BREC_PAIR_NUM = 400
BREC_GRAPH_NUM = 2 * BREC_PAIR_NUM
TIMING_PASSES = 3
TIMING_SEED = 20260829
NETWORKX_BASELINE_ITERATIONS = 3
L2_PAIR_TIMEOUT_SECONDS = 5 * 60
ONE_SHOT_METHODS = frozenset(("wl_l2", "wl_enriched_l2"))

BREC_METHODS = (
    ("wl_l2", "WL(L2(G))"),
    ("wl_enriched_l2", "WL(L2^WL(G))"),
    ("wl_cpp", "C++ 1-WL (stable)"),
    ("wl_networkx", "NetworkX 1-WL"),
    ("l2_degree", "L2 degree"),
    ("wl_l2_degree", "WL-L2 degree"),
    ("l3_degree", "L3 degree"),
    ("wl_3", "3-WL (2-FWL)"),
)

CATEGORIES = (
    ("Basic", "Basic Graphs", 60),
    ("Regular", "Regular Graphs", 140),
    ("Extension", "Extension Graphs", 100),
    ("CFI", "CFI Graphs", 100),
)


def get_brec_category(pair_id):
    if 0 <= pair_id < 60:
        return "Basic"
    if 60 <= pair_id < 160 or 360 <= pair_id < 400:
        return "Regular"
    if 160 <= pair_id < 260:
        return "Extension"
    if 260 <= pair_id < 360:
        return "CFI"
    raise ValueError("Invalid BREC benchmark pair ID: {}".format(pair_id))


def validate_couples(couples):
    graph_ids = [int(graph.id) for graph in couples]
    expected_ids = set(range(BREC_GRAPH_NUM))
    actual_ids = set(graph_ids)
    if len(graph_ids) != BREC_GRAPH_NUM or actual_ids != expected_ids:
        missing = sorted(expected_ids - actual_ids)
        unexpected = sorted(actual_ids - expected_ids)
        raise ValueError(
            "couples.npy must contain exactly 800 normalized graph IDs 0-799. "
            "Regenerate it with stat/create_pairs.py. Missing IDs: {}; "
            "unexpected IDs: {}".format(missing[:10], unexpected[:10])
        )
    if len(actual_ids) != len(graph_ids):
        raise ValueError("couples.npy contains duplicate graph IDs")


def load_couples(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError("Required dataset not found: {}".format(path))
    couples = np.load(str(path), allow_pickle=True)
    validate_couples(couples)
    return couples


def build_pairs(couples):
    validate_couples(couples)
    pairs = {}
    for graph in couples:
        graph_id = int(graph.id)
        pairs.setdefault(graph_id // 2, [None, None])[graph_id % 2] = graph
    incomplete = [
        pair_id for pair_id, pair in pairs.items()
        if pair[0] is None or pair[1] is None
    ]
    if incomplete:
        raise ValueError("Incomplete BREC pairs: {}".format(incomplete[:10]))
    return pairs


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(str(path), "rb") as stream:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_paths(paths):
    digest = hashlib.sha256()
    for path in sorted(Path(item) for item in paths):
        digest.update(str(path).replace(os.sep, "/").encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as stream:
            while True:
                chunk = stream.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def sha256_json_data(payload):
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def benchmark_environment_signature(system_info_path):
    """Hash timing-relevant environment fields while permitting job resume."""
    info = read_json(system_info_path)
    host = info.get("host", {})
    scheduler = info.get("scheduler", {})
    software = info.get("software", {})
    payload = {
        "cpu_model": host.get("cpu_model"),
        "machine": host.get("machine"),
        "logical_cpus_visible": host.get("logical_cpus_visible"),
        "slurm_partition": scheduler.get("SLURM_JOB_PARTITION"),
        "slurm_cpus_per_task": scheduler.get("SLURM_CPUS_PER_TASK"),
        "slurm_mem_per_node": scheduler.get("SLURM_MEM_PER_NODE"),
        "thread_environment": info.get("thread_environment", {}),
        "python": software.get("python"),
        "numpy": software.get("numpy"),
        "networkx": software.get("networkx"),
        "torch": software.get("torch"),
        "torch_geometric": software.get("torch_geometric"),
    }
    return sha256_json_data(payload)


def write_json_atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        "{}.{}.tmp".format(path.name, os.getpid())
    )
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def read_json(path):
    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def active_l2_cache_dir(manifest_path):
    manifest_path = Path(manifest_path)
    manifest = read_json(manifest_path)
    cache_dir = Path(manifest["cache_dir"])
    if not cache_dir.is_absolute():
        cache_dir = Path.cwd() / cache_dir
    return cache_dir, manifest
