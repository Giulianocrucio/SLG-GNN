"""NetworkX 1-WL baseline used by the BREC comparison."""

import networkx as nx


NETWORKX_WL_ITERATIONS = 3


def networkx_wl_distinguishes(graph1, graph2):
    """Return whether NetworkX's three-iteration WL hashes differ."""
    hash1 = nx.weisfeiler_lehman_graph_hash(
        graph1, iterations=NETWORKX_WL_ITERATIONS
    )
    hash2 = nx.weisfeiler_lehman_graph_hash(
        graph2, iterations=NETWORKX_WL_ITERATIONS
    )
    return hash1 != hash2


__all__ = ["NETWORKX_WL_ITERATIONS", "networkx_wl_distinguishes"]
