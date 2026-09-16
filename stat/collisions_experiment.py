"""Run the collision experiment on connected graphs with up to seven nodes."""

import os
from pathlib import Path

os.environ.update({
    "PYTHONUNBUFFERED": "1",
    "PYTHONHASHSEED": "0",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
})

from brec_common import read_json, sha256_file
from create_distinguishing_graphs import create_dataset
from distinguishing_common import METHODS, RESULT_SCHEMA_VERSION
from run_distinguishing_graphs import run_experiment


STAT_DIR = Path(__file__).resolve().parent
REPO_ROOT = STAT_DIR.parent
DATASET_FILE = REPO_ROOT / "run" / "datasets" / "distinguishing_graphs.json"
RAW_RESULT_FILE = STAT_DIR / "results" / "distinguishing_graphs_results.json"
COLLISION_FILE = STAT_DIR / "results" / "distinguishing_graphs_collisions.csv"
RESULT_FILE = STAT_DIR / "results" / "collisions_results.txt"


def _result_text(results):
    if results.get("schema_version") != RESULT_SCHEMA_VERSION:
        raise ValueError("Unsupported collision-result schema")
    if results.get("dataset_sha256") != sha256_file(DATASET_FILE):
        raise ValueError("Collision results do not match the generated dataset")

    lines = [
        "experiment=collisions",
        "graphs={}".format(results["dataset_graph_count"]),
        "nonisomorphic_pairs={}".format(results["total_nonisomorphic_pairs"]),
        "",
        "method\tcollision_pairs\tcolliding_classes\tgraphs_in_collisions\t"
        "largest_collision_class\tdistinguished_pairs",
    ]
    for method, label in METHODS:
        item = results["methods"][method]
        lines.append(
            "{}\t{}\t{}\t{}\t{}\t{}".format(
                label,
                item["collision_pairs"],
                item["colliding_classes"],
                item["graphs_in_collisions"],
                item["largest_collision_class"],
                item["distinguished_pairs"],
            )
        )
    return "\n".join(lines) + "\n"


def _write_atomic(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("{}.{}.tmp".format(path.name, os.getpid()))
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def main():
    create_dataset(DATASET_FILE)
    run_experiment(
        dataset_file=DATASET_FILE,
        output_file=RAW_RESULT_FILE,
        collision_file=COLLISION_FILE,
    )
    result = _result_text(read_json(RAW_RESULT_FILE))
    _write_atomic(RESULT_FILE, result)
    print("\n" + result, end="")
    print("result_file={}".format(RESULT_FILE))


if __name__ == "__main__":
    main()
