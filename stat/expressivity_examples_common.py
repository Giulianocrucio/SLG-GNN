"""Deterministic graph pairs and evaluators for the WL/SLG2 examples."""

import sys
from pathlib import Path

import networkx as nx
import torch
from torch_geometric.data import Data


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from graphgym.contrib.transform.slg2_transform import L2Transform  # noqa: E402
from tools.direct_dense_only import exact_direct_dense_degrees  # noqa: E402
from tools.direct_dense_wl import (  # noqa: E402
    exact_direct_dense_wl_distinguishes,
    exact_edge_index_wl_distinguishes,
    exact_wl_enriched_l2_distinguishes,
    exact_wl_l2_degree_distinguishes,
)


SCHEMA_VERSION = 1
METHODS = (
    ("wl", "Stable 1-WL"),
    ("l2_degree", "L2 degree multiset"),
    ("wl_l2", "WL(L2(G))"),
    ("wl_enriched_l2", "WL(L2^WL(G))"),
    ("wl_l2_degree", "WL-L2 degree multiset"),
)
EXPECTED_ROOK_PATTERN = {
    "wl": False,
    "l2_degree": True,
    "wl_l2": True,
    "wl_enriched_l2": True,
    "wl_l2_degree": True,
}
EXPECTED_STAR_PATTERN = {
    "wl": True,
    "l2_degree": False,
    "wl_l2": False,
    "wl_enriched_l2": True,
    "wl_l2_degree": True,
}


def pyg_l2(graph):
    """Construct a canonical PyG representation and its exact L2 graph."""
    node_ids = {node: index for index, node in enumerate(graph.nodes())}
    edges = sorted(
        (min(node_ids[u], node_ids[v]), max(node_ids[u], node_ids[v]))
        for u, v in graph.edges()
    )
    if edges:
        one_direction = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_index = torch.cat(
            (one_direction, one_direction.flip(0)), dim=1
        )
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    return L2Transform()(Data(
        edge_index=edge_index, num_nodes=graph.number_of_nodes()
    ))


def rook_and_shrikhande():
    """Return canonical constructions of the 4x4 rook and Shrikhande graphs."""
    rook = nx.line_graph(nx.complete_bipartite_graph(4, 4))
    shrikhande = nx.Graph()
    shrikhande.add_nodes_from(
        (row, column) for row in range(4) for column in range(4)
    )
    shifts = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1))
    shrikhande.add_edges_from(
        (
            (row, column),
            ((row + delta_row) % 4, (column + delta_column) % 4),
        )
        for row, column in shrikhande
        for delta_row, delta_column in shifts
    )
    return rook, shrikhande


def star_and_modified_star(n, equal_order=False):
    """Return K_1,n and K_1,n-1 plus an edge between two leaves.

    The literal pair has different graph orders. With ``equal_order=True``,
    one isolated vertex is added to the second graph to remove that shortcut.
    Both versions have exactly ``n`` edges and therefore equally sized L2s.
    """
    if n < 3:
        raise ValueError("n must be at least 3 so two leaves are available")
    star = nx.star_graph(n)
    modified = nx.star_graph(n - 1)
    modified.add_edge(1, 2)
    if equal_order:
        modified.add_node(n)
    return star, modified


def _graph_size(graph):
    return {
        "vertices": int(graph.number_of_nodes()),
        "edges": int(graph.number_of_edges()),
    }


def _histogram_records(histogram):
    return [
        {"degree": int(degree), "multiplicity": int(multiplicity)}
        for degree, multiplicity in sorted(histogram.items())
    ]


def evaluate_pair(case_id, title, graph1_name, graph1, graph2_name, graph2,
                  family, n=None, equal_order=None):
    """Evaluate all requested exact invariants on one graph pair."""
    l2_graph1 = pyg_l2(graph1)
    l2_graph2 = pyg_l2(graph2)
    l2_vertices1 = int(l2_graph1.l2_node_mapping.size(1))
    l2_vertices2 = int(l2_graph2.l2_node_mapping.size(1))
    l2_edges1 = int(l2_graph1.l2_edge_index.size(1) // 2)
    l2_edges2 = int(l2_graph2.l2_edge_index.size(1) // 2)
    degree_histogram1 = exact_direct_dense_degrees(graph1)
    degree_histogram2 = exact_direct_dense_degrees(graph2)

    distinguishes = {
        "wl": bool(exact_direct_dense_wl_distinguishes(graph1, graph2)),
        "l2_degree": bool(degree_histogram1 != degree_histogram2),
        "wl_l2": bool(exact_edge_index_wl_distinguishes(
            l2_vertices1,
            l2_graph1.l2_edge_index,
            l2_vertices2,
            l2_graph2.l2_edge_index,
        )),
        "wl_enriched_l2": bool(exact_wl_enriched_l2_distinguishes(
            l2_graph1, l2_graph2
        )),
        "wl_l2_degree": bool(exact_wl_l2_degree_distinguishes(
            graph1, graph2
        )),
    }
    record = {
        "case_id": case_id,
        "title": title,
        "family": family,
        "graph_1": {
            "name": graph1_name,
            "size": _graph_size(graph1),
            "l2_size": {"vertices": l2_vertices1, "edges": l2_edges1},
            "l2_degree_histogram": _histogram_records(degree_histogram1),
        },
        "graph_2": {
            "name": graph2_name,
            "size": _graph_size(graph2),
            "l2_size": {"vertices": l2_vertices2, "edges": l2_edges2},
            "l2_degree_histogram": _histogram_records(degree_histogram2),
        },
        "distinguishes": distinguishes,
    }
    if n is not None:
        record["n"] = int(n)
    if equal_order is not None:
        record["equal_order"] = bool(equal_order)
    return record


def evaluate_rook_case():
    rook, shrikhande = rook_and_shrikhande()
    return evaluate_pair(
        "rook_vs_shrikhande",
        "4x4 Rook vs Shrikhande",
        "4x4 Rook",
        rook,
        "Shrikhande",
        shrikhande,
        "rook_shrikhande",
    )


def evaluate_star_case(n, equal_order=False):
    star, modified = star_and_modified_star(n, equal_order=equal_order)
    suffix = "equal_order" if equal_order else "literal"
    second_name = "K1,{} + leaf edge".format(n - 1)
    if equal_order:
        second_name += " + isolated vertex"
    return evaluate_pair(
        "star_n{}_{}".format(n, suffix),
        "K1,{} vs {}".format(n, second_name),
        "K1,{}".format(n),
        star,
        second_name,
        modified,
        "star",
        n=n,
        equal_order=equal_order,
    )


def validate_expected_patterns(cases):
    """Fail loudly if a future implementation changes the known outcomes."""
    for case in cases:
        expected = (
            EXPECTED_ROOK_PATTERN
            if case["family"] == "rook_shrikhande"
            else EXPECTED_STAR_PATTERN
        )
        if case["distinguishes"] != expected:
            raise AssertionError(
                "Unexpected invariant pattern for {}: {} != {}".format(
                    case["case_id"], case["distinguishes"], expected
                )
            )

