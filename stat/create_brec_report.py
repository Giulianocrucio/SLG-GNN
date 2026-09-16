"""Create concise text and machine-readable BREC experiment reports."""

import csv
import datetime
import math
import statistics
from collections import defaultdict
from pathlib import Path

from brec_common import (
    BREC_METHODS,
    BREC_PAIR_NUM,
    CATEGORIES,
    L2_PAIR_TIMEOUT_SECONDS,
    NETWORKX_BASELINE_ITERATIONS,
    ONE_SHOT_METHODS,
    TIMING_PASSES,
    get_brec_category,
    write_json_atomic,
)


METHODS = BREC_METHODS


METHOD_LABELS = dict(METHODS)
REPORT_METHODS = (
    ("wl_l2_end_to_end", "WL(L2(G)), end-to-end"),
    ("wl_enriched_l2", METHOD_LABELS["wl_enriched_l2"]),
    ("wl_cpp", METHOD_LABELS["wl_cpp"]),
    ("wl_networkx", METHOD_LABELS["wl_networkx"]),
    ("l2_degree", METHOD_LABELS["l2_degree"]),
    ("wl_l2_degree", METHOD_LABELS["wl_l2_degree"]),
    ("l3_degree", METHOD_LABELS["l3_degree"]),
    ("wl_3", METHOD_LABELS["wl_3"]),
)


def _method_passes(method, passes):
    if method in ONE_SHOT_METHODS or method == "wl_l2_end_to_end":
        return (1,)
    return tuple(range(1, passes + 1))


def _read_csv(path):
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _optional_bool(value):
    normalized = (value or "").strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    return None


def _optional_seconds(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _format_time(seconds):
    if seconds is None:
        return "NA"
    if seconds < 0.001:
        return "{:.1f} us".format(seconds * 1_000_000)
    if seconds < 1:
        return "{:.3f} ms".format(seconds * 1000)
    if seconds < 60:
        return "{:.3f} s".format(seconds)
    return "{:.2f} min".format(seconds / 60)


def _percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (
        position - lower
    )


def _expected_pairs(pair_limit):
    limit = BREC_PAIR_NUM if pair_limit is None else pair_limit
    return list(range(limit))


def _index_experiment(rows):
    indexed = {}
    duplicates = []
    for row in rows:
        try:
            key = (
                int(row["timing_pass"]),
                int(row["graph_id"]),
                row["method"],
            )
        except (KeyError, TypeError, ValueError):
            continue
        if key in indexed:
            duplicates.append(key)
        indexed[key] = row
    return indexed, duplicates


def _index_transforms(rows):
    indexed = {}
    duplicates = []
    for row in rows:
        try:
            key = (int(row["timing_pass"]), int(row["graph_id"]))
        except (KeyError, TypeError, ValueError):
            continue
        if key in indexed:
            duplicates.append(key)
        indexed[key] = row
    return indexed, duplicates


def _experiment_sample(indexed, timing_pass, pair_id, method):
    row = indexed.get((timing_pass, pair_id, method))
    if row is None or row.get("status") != "ok":
        return None
    return _optional_seconds(row.get("seconds"))


def _transform_sample(indexed, timing_pass, graph_id):
    row = indexed.get((timing_pass, graph_id))
    if row is None or row.get("status") != "ok":
        return None
    return _optional_seconds(row.get("seconds"))


def _timing_sample(exp_index, transform_index, timing_pass, pair_id, method):
    if method != "wl_l2_end_to_end":
        return _experiment_sample(
            exp_index, timing_pass, pair_id, method
        )
    wl_seconds = _experiment_sample(
        exp_index, timing_pass, pair_id, "wl_l2"
    )
    first = _transform_sample(transform_index, timing_pass, 2 * pair_id)
    second = _transform_sample(transform_index, timing_pass, 2 * pair_id + 1)
    if wl_seconds is None or first is None or second is None:
        return None
    return first + second + wl_seconds


def _category_pair_ids(expected_pairs, category):
    return [pair_id for pair_id in expected_pairs
            if get_brec_category(pair_id) == category]


def _median_forward_times(exp_index, transform_index, expected_pairs, passes):
    groups = [(category, label) for category, label, _ in CATEGORIES]
    groups.append(("Total", "Total"))
    summary = {}
    for method, label in REPORT_METHODS:
        summary[method] = {"label": label, "groups": {}}
        for category, category_label in groups:
            pair_ids = (
                expected_pairs if category == "Total"
                else _category_pair_ids(expected_pairs, category)
            )
            if not pair_ids:
                summary[method]["groups"][category] = {
                    "label": category_label,
                    "median_seconds": None,
                    "pass_totals_seconds": [],
                    "coverage": [
                        [0, 0] for _ in _method_passes(method, passes)
                    ],
                }
                continue
            pass_totals = []
            coverage = []
            method_passes = _method_passes(method, passes)
            for timing_pass in method_passes:
                values = [
                    _timing_sample(
                        exp_index, transform_index, timing_pass, pair_id, method
                    )
                    for pair_id in pair_ids
                ]
                available = [value for value in values if value is not None]
                coverage.append([len(available), len(pair_ids)])
                if len(available) == len(pair_ids):
                    pass_totals.append(sum(available))
            summary[method]["groups"][category] = {
                "label": category_label,
                "median_seconds": (
                    statistics.median(pass_totals)
                    if len(pass_totals) == len(method_passes) else None
                ),
                "pass_totals_seconds": pass_totals,
                "coverage": coverage,
            }
    return summary


def _expressivity(exp_index, expected_pairs, passes):
    summary = {}
    for method, label in METHODS:
        method_summary = {"label": label, "groups": {}}
        decisions = {}
        inconsistent = []
        for pair_id in expected_pairs:
            values = set()
            for timing_pass in _method_passes(method, passes):
                row = exp_index.get((timing_pass, pair_id, method))
                if row and row.get("status") == "ok":
                    value = _optional_bool(row.get("distinguished"))
                    if value is not None:
                        values.add(value)
            if len(values) == 1:
                decisions[pair_id] = values.pop()
            elif len(values) > 1:
                inconsistent.append(pair_id)

        groups = [(category, label_) for category, label_, _ in CATEGORIES]
        groups.append(("Total", "Total"))
        for category, category_label in groups:
            pair_ids = (
                expected_pairs if category == "Total"
                else _category_pair_ids(expected_pairs, category)
            )
            available = [pair_id for pair_id in pair_ids if pair_id in decisions]
            distinguished = sum(decisions[pair_id] for pair_id in available)
            method_summary["groups"][category] = {
                "label": category_label,
                "expected": len(pair_ids),
                "available": len(available),
                "distinguished": distinguished,
                "accuracy": (
                    distinguished / len(available) if available else None
                ),
            }
        method_summary["inconsistent_pairs"] = inconsistent
        summary[method] = method_summary
    return summary


def _completion(exp_index, transform_index, expected_pairs, passes):
    experiment = {}
    for method, label in METHODS:
        counts = defaultdict(int)
        method_passes = _method_passes(method, passes)
        for timing_pass in method_passes:
            for pair_id in expected_pairs:
                row = exp_index.get((timing_pass, pair_id, method))
                counts[row.get("status", "unknown") if row else "missing"] += 1
        experiment[method] = {
            "label": label,
            "expected": len(method_passes) * len(expected_pairs),
            "statuses": dict(counts),
        }
    transform_counts = defaultdict(int)
    for timing_pass in (1,):
        for pair_id in expected_pairs:
            for graph_id in (2 * pair_id, 2 * pair_id + 1):
                row = transform_index.get((timing_pass, graph_id))
                transform_counts[
                    row.get("status", "unknown") if row else "missing"
                ] += 1
    return {
        "experiment": experiment,
        "l2_transform": {
            "expected": 2 * len(expected_pairs),
            "statuses": dict(transform_counts),
        },
    }


def _per_pair_runtime(exp_index, transform_index, expected_pairs, passes):
    summary = {}
    for method, label in REPORT_METHODS:
        medians = []
        for pair_id in expected_pairs:
            samples = [
                _timing_sample(
                    exp_index, transform_index, timing_pass, pair_id, method
                )
                for timing_pass in _method_passes(method, passes)
            ]
            if all(value is not None for value in samples):
                medians.append(statistics.median(samples))
        summary[method] = {
            "label": label,
            "available_pairs": len(medians),
            "expected_pairs": len(expected_pairs),
            "mean_seconds": statistics.mean(medians) if medians else None,
            "median_seconds": statistics.median(medians) if medians else None,
            "p95_seconds": _percentile(medians, 0.95) if medians else None,
            "maximum_seconds": max(medians) if medians else None,
            "total_seconds": sum(medians) if medians else None,
        }
    return summary


def _forward_runtime_by_category(exp_index, expected_pairs, passes):
    """Summarize forward-only method timings over pairs in each category."""
    summary = {}
    for method, label in METHODS:
        groups = {}
        for category, category_label, _ in CATEGORIES:
            pair_ids = _category_pair_ids(expected_pairs, category)
            values = []
            for pair_id in pair_ids:
                samples = [
                    _experiment_sample(exp_index, timing_pass, pair_id, method)
                    for timing_pass in _method_passes(method, passes)
                ]
                if samples and all(value is not None for value in samples):
                    values.append(statistics.median(samples))
            groups[category] = {
                "label": category_label,
                "available_pairs": len(values),
                "expected_pairs": len(pair_ids),
                "mean_seconds": statistics.mean(values) if values else None,
                "sample_std_seconds": (
                    statistics.stdev(values) if len(values) > 1 else None
                ),
                "q1_seconds": _percentile(values, 0.25) if values else None,
                "median_seconds": statistics.median(values) if values else None,
                "q3_seconds": _percentile(values, 0.75) if values else None,
                "p95_seconds": _percentile(values, 0.95) if values else None,
                "maximum_seconds": max(values) if values else None,
            }
        summary[method] = {"label": label, "groups": groups}
    return summary


def _l2_decomposition(exp_index, transform_index, expected_pairs, passes):
    rows = []
    for category, label, _ in CATEGORIES + (("Total", "Total", 0),):
        pair_ids = (
            expected_pairs if category == "Total"
            else _category_pair_ids(expected_pairs, category)
        )
        if not pair_ids:
            rows.append({
                "category": category,
                "label": label,
                "construction_seconds": None,
                "refinement_seconds": None,
                "end_to_end_seconds": None,
            })
            continue
        construction_totals = []
        refinement_totals = []
        end_to_end_totals = []
        for timing_pass in (1,):
            construction = []
            refinement = []
            end_to_end = []
            for pair_id in pair_ids:
                first = _transform_sample(
                    transform_index, timing_pass, 2 * pair_id
                )
                second = _transform_sample(
                    transform_index, timing_pass, 2 * pair_id + 1
                )
                wl_time = _experiment_sample(
                    exp_index, timing_pass, pair_id, "wl_l2"
                )
                if first is not None and second is not None:
                    construction.append(first + second)
                if wl_time is not None:
                    refinement.append(wl_time)
                if first is not None and second is not None and wl_time is not None:
                    end_to_end.append(first + second + wl_time)
            if len(construction) == len(pair_ids):
                construction_totals.append(sum(construction))
            if len(refinement) == len(pair_ids):
                refinement_totals.append(sum(refinement))
            if len(end_to_end) == len(pair_ids):
                end_to_end_totals.append(sum(end_to_end))
        rows.append({
            "category": category,
            "label": label,
            "construction_seconds": (
                statistics.median(construction_totals)
                if len(construction_totals) == 1 else None
            ),
            "refinement_seconds": (
                statistics.median(refinement_totals)
                if len(refinement_totals) == 1 else None
            ),
            "end_to_end_seconds": (
                statistics.median(end_to_end_totals)
                if len(end_to_end_totals) == 1 else None
            ),
        })
    return rows


def _l2_timeout_summary(exp_index, transform_index, expected_pairs):
    timed_out_graphs = []
    timed_out_pairs = []
    skipped_wl_pairs = []
    skipped_enriched_wl_pairs = []
    for pair_id in expected_pairs:
        graph_ids = (2 * pair_id, 2 * pair_id + 1)
        pair_timeout_graphs = [
            graph_id for graph_id in graph_ids
            if (transform_index.get((1, graph_id)) or {}).get("status")
            == "timeout"
        ]
        if pair_timeout_graphs:
            timed_out_graphs.extend(pair_timeout_graphs)
            timed_out_pairs.append(pair_id)
        wl_row = exp_index.get((1, pair_id, "wl_l2"))
        if (wl_row and wl_row.get("status") == "unavailable"
                and wl_row.get("detail", "").startswith(
                    "l2_transform_timeout"
                )):
            skipped_wl_pairs.append(pair_id)
        enriched_row = exp_index.get((1, pair_id, "wl_enriched_l2"))
        if (enriched_row and enriched_row.get("status") == "unavailable"
                and enriched_row.get("detail", "").startswith(
                    "l2_transform_timeout"
                )):
            skipped_enriched_wl_pairs.append(pair_id)
    return {
        "timeout_seconds_per_pair": L2_PAIR_TIMEOUT_SECONDS,
        "timed_out_graph_ids": timed_out_graphs,
        "timed_out_pair_ids": timed_out_pairs,
        "wl_l2_skipped_pair_ids": skipped_wl_pairs,
        "wl_enriched_l2_skipped_pair_ids": skipped_enriched_wl_pairs,
    }


def _render_text(summary):
    categories = ("Basic", "Regular", "Extension", "CFI", "Total")
    lines = [
        "experiment=brec",
        "pairs={}".format(summary["expected_pairs"]),
        "iterations={}".format(summary["timing_passes"]),
        "",
        "[expressivity]",
        "method\t" + "\t".join(categories),
    ]
    for method, label in METHODS:
        cells = []
        for category in categories:
            item = summary["expressivity"][method]["groups"][category]
            cells.append("{}/{}".format(
                item["distinguished"], item["available"]
            ))
        lines.append("{}\t{}".format(label, "\t".join(cells)))

    lines.extend([
        "",
        "[median_forward_runtime]",
        "method\t" + "\t".join(categories),
    ])
    for method, label in REPORT_METHODS:
        groups = summary["forward_times"][method]["groups"]
        lines.append("{}\t{}".format(
            label,
            "\t".join(
                _format_time(groups[category]["median_seconds"])
                for category in categories
            ),
        ))

    lines.extend([
        "",
        "[per_pair_runtime]",
        "method\tcoverage\tmean\tmedian\tp95\tmaximum\ttotal",
    ])
    for method, label in REPORT_METHODS:
        item = summary["per_pair_runtime"][method]
        lines.append(
            "{}\t{}/{}\t{}\t{}\t{}\t{}\t{}".format(
                label,
                item["available_pairs"],
                item["expected_pairs"],
                _format_time(item["mean_seconds"]),
                _format_time(item["median_seconds"]),
                _format_time(item["p95_seconds"]),
                _format_time(item["maximum_seconds"]),
                _format_time(item["total_seconds"]),
            )
        )

    lines.extend([
        "",
        "[forward_runtime_by_category]",
        "method\tcategory\tcoverage\tmedian\tq1\tq3\tmean\tsd\tp95\tmaximum",
    ])
    for method, label in METHODS:
        groups = summary["forward_runtime_by_category"][method]["groups"]
        for category in categories[:-1]:
            item = groups[category]
            lines.append(
                "{}\t{}\t{}/{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}".format(
                    label,
                    category,
                    item["available_pairs"],
                    item["expected_pairs"],
                    _format_time(item["median_seconds"]),
                    _format_time(item["q1_seconds"]),
                    _format_time(item["q3_seconds"]),
                    _format_time(item["mean_seconds"]),
                    _format_time(item["sample_std_seconds"]),
                    _format_time(item["p95_seconds"]),
                    _format_time(item["maximum_seconds"]),
                )
            )

    timeout = summary["l2_timeouts"]
    lines.extend([
        "",
        "[l2_timeouts]",
        "pair_budget={}".format(
            _format_time(timeout["timeout_seconds_per_pair"])
        ),
        "timed_out_pairs={}".format(len(timeout["timed_out_pair_ids"])),
        "timed_out_pair_ids={}".format(
            ",".join(str(item) for item in timeout["timed_out_pair_ids"])
            or "none"
        ),
        "",
        "[completion]",
        "stage\texpected\tok\ttimeout\toom\tunavailable\terror\tmissing",
    ])
    stages = [("L2 construction", summary["completion"]["l2_transform"])]
    stages.extend(
        (label, summary["completion"]["experiment"][method])
        for method, label in METHODS
    )
    for label, item in stages:
        statuses = item["statuses"]
        lines.append("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}".format(
            label,
            item["expected"],
            statuses.get("ok", 0),
            statuses.get("timeout", 0),
            statuses.get("oom", 0),
            statuses.get("unavailable", 0),
            statuses.get("error", 0),
            statuses.get("missing", 0),
        ))
    return "\n".join(lines) + "\n"


def create_report(
    experiment_file,
    transform_file,
    report_file,
    json_file,
    passes=TIMING_PASSES,
    pair_limit=None,
):
    experiment_path = Path(experiment_file)
    transform_path = Path(transform_file)
    experiment_rows = _read_csv(experiment_path)
    transform_rows = _read_csv(transform_path)
    exp_index, exp_duplicates = _index_experiment(experiment_rows)
    transform_index, transform_duplicates = _index_transforms(transform_rows)
    expected_pairs = _expected_pairs(pair_limit)

    summary = {
        "generated_at_utc": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
        "expected_pairs": len(expected_pairs),
        "timing_passes": passes,
        "one_shot_methods": sorted(ONE_SHOT_METHODS),
        "l2_pair_timeout_seconds": L2_PAIR_TIMEOUT_SECONDS,
        "networkx_wl_iterations": NETWORKX_BASELINE_ITERATIONS,
        "raw_rows": {
            "experiment": len(experiment_rows),
            "l2_transform": len(transform_rows),
        },
        "run_configs": {
            "experiment": sorted(set(
                row.get("run_config", "") for row in experiment_rows
                if row.get("run_config")
            )),
            "l2_transform": sorted(set(
                row.get("run_config", "") for row in transform_rows
                if row.get("run_config")
            )),
        },
        "execution_nodes": sorted(set(
            row.get("hostname", "")
            for row in experiment_rows + transform_rows
            if row.get("hostname")
        )),
        "slurm_job_ids": sorted(set(
            row.get("slurm_job_id", "")
            for row in experiment_rows + transform_rows
            if row.get("slurm_job_id")
        )),
        "duplicates": {
            "experiment": [list(item) for item in exp_duplicates],
            "l2_transform": [list(item) for item in transform_duplicates],
        },
        "expressivity": _expressivity(exp_index, expected_pairs, passes),
        "completion": _completion(
            exp_index, transform_index, expected_pairs, passes
        ),
        "forward_times": _median_forward_times(
            exp_index, transform_index, expected_pairs, passes
        ),
        "l2_decomposition": _l2_decomposition(
            exp_index, transform_index, expected_pairs, passes
        ),
        "l2_timeouts": _l2_timeout_summary(
            exp_index, transform_index, expected_pairs
        ),
        "per_pair_runtime": _per_pair_runtime(
            exp_index, transform_index, expected_pairs, passes
        ),
        "forward_runtime_by_category": _forward_runtime_by_category(
            exp_index, expected_pairs, passes
        ),
    }
    write_json_atomic(json_file, summary)
    report = _render_text(summary)
    report_path = Path(report_file)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = report_path.with_name(report_path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(report)
        temporary.replace(report_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    print("Wrote report to {} and {}.".format(report_path, json_file))
    return summary
