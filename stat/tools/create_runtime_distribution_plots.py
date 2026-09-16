"""Create per-category forward-runtime distribution plots from BREC results."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RESULTS = Path("stat/results/brec_experiment.csv")
OUTPUT_DIR = Path("stat/results/runtime_distributions")
CATEGORIES = ("Basic", "Regular", "Extension", "CFI")
METHODS = (
    ("wl_l2", "WL(L2(G))\nrefinement only"),
    ("wl_enriched_l2", "WL(L2^WL(G))\nforward only"),
    ("wl_cpp", "C++ 1-WL\n(stable)"),
    ("wl_networkx", "NetworkX 1-WL"),
    ("l2_degree", "L2 degree"),
    ("wl_l2_degree", "WL-L2 degree"),
    ("l3_degree", "L3 degree"),
    ("wl_3", "3-WL (2-FWL)"),
)
EXPECTED = {"Basic": 60, "Regular": 140, "Extension": 100, "CFI": 100}
COLORS = (
    "#277DA1",
    "#4D908E",
    "#43AA8B",
    "#90BE6D",
    "#F9C74F",
    "#F8961E",
    "#F3722C",
    "#B565A7",
)


def pair_medians(frame):
    successful = frame.loc[
        (frame["status"] == "ok") & frame["seconds"].notna()
    ].copy()
    successful["seconds"] = pd.to_numeric(successful["seconds"])
    return (
        successful.groupby(["method", "category", "graph_id"], as_index=False)
        ["seconds"].median()
    )


def runtime_tick(value):
    seconds = 10.0 ** value
    if seconds < 1e-3:
        return "{:.0f} us".format(seconds * 1e6)
    if seconds < 1:
        return "{:g} ms".format(seconds * 1e3)
    return "{:g} s".format(seconds)


def create_plot(frame, category):
    distributions = []
    labels = []
    for key, label in METHODS:
        values = frame.loc[
            (frame["method"] == key) & (frame["category"] == category),
            "seconds",
        ].to_numpy(dtype=float)
        distributions.append(np.log10(values))
        labels.append("{}  (n={}/{})".format(label, len(values), EXPECTED[category]))

    all_values = np.concatenate(distributions)
    lower = np.floor(all_values.min())
    upper = np.ceil(all_values.max())
    positions = np.arange(1, len(METHODS) + 1)

    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    violins = ax.violinplot(
        distributions,
        positions=positions,
        vert=False,
        widths=0.76,
        showmeans=False,
        showmedians=False,
        showextrema=False,
        quantiles=[[0.25, 0.5, 0.75] for _ in distributions],
        bw_method=0.25,
    )
    for body, color in zip(violins["bodies"], COLORS):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.58)
        body.set_linewidth(1.0)
    violins["cquantiles"].set_color("#243447")
    violins["cquantiles"].set_linewidth([1.1, 2.4, 1.1] * len(distributions))

    rng = np.random.RandomState(20260829)
    for position, values, color in zip(positions, distributions, COLORS):
        jitter = rng.uniform(-0.17, 0.17, size=len(values))
        ax.scatter(
            values,
            position + jitter,
            s=13,
            color=color,
            edgecolor="white",
            linewidth=0.35,
            alpha=0.70,
            zorder=3,
        )

    ticks = np.arange(lower, upper + 1)
    ax.set_xticks(ticks)
    ax.set_xticklabels([runtime_tick(value) for value in ticks])
    ax.set_xlim(lower - 0.15, upper + 0.15)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Forward runtime per graph pair (logarithmic scale)")
    ax.set_ylabel("Algorithm")
    ax.set_title("{} graphs: forward-runtime distributions".format(category), pad=14)
    ax.grid(axis="x", which="major", color="#CBD5E1", linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    fig.text(
        0.5,
        0.012,
        "Violin width shows density on log time; points are graph pairs; lines mark Q1, median, and Q3.",
        ha="center",
        color="#475569",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))

    output = OUTPUT_DIR / "{}_runtime_distribution.png".format(category.lower())
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    medians = pair_medians(pd.read_csv(RESULTS))
    for category in CATEGORIES:
        create_plot(medians, category)


if __name__ == "__main__":
    main()
