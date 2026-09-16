"""Compare the 4x4 Rook graph with the Shrikhande graph."""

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

from expressivity_examples_common import (
    METHODS,
    evaluate_rook_case,
    validate_expected_patterns,
)


STAT_DIR = Path(__file__).resolve().parent
RESULT_FILE = STAT_DIR / "results" / "graph_comparison_results.txt"


def _histogram(items):
    return ", ".join(
        "{}:{}".format(item["degree"], item["multiplicity"])
        for item in items
    )


def _result_text(case):
    graph_1 = case["graph_1"]
    graph_2 = case["graph_2"]
    lines = [
        "experiment=4x4_rook_vs_shrikhande",
        "graph_1={} vertices={} edges={}".format(
            graph_1["name"],
            graph_1["size"]["vertices"],
            graph_1["size"]["edges"],
        ),
        "graph_2={} vertices={} edges={}".format(
            graph_2["name"],
            graph_2["size"]["vertices"],
            graph_2["size"]["edges"],
        ),
        "graph_1_l2_vertices={} graph_1_l2_edges={}".format(
            graph_1["l2_size"]["vertices"],
            graph_1["l2_size"]["edges"],
        ),
        "graph_2_l2_vertices={} graph_2_l2_edges={}".format(
            graph_2["l2_size"]["vertices"],
            graph_2["l2_size"]["edges"],
        ),
        "graph_1_l2_degree_histogram={}".format(
            _histogram(graph_1["l2_degree_histogram"])
        ),
        "graph_2_l2_degree_histogram={}".format(
            _histogram(graph_2["l2_degree_histogram"])
        ),
        "",
        "method\tdistinguishes",
    ]
    lines.extend(
        "{}\t{}".format(label, case["distinguishes"][method])
        for method, label in METHODS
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
    case = evaluate_rook_case()
    validate_expected_patterns([case])
    result = _result_text(case)
    _write_atomic(RESULT_FILE, result)
    print(result, end="")
    print("result_file={}".format(RESULT_FILE))


if __name__ == "__main__":
    main()
