"""NetworkX adapter for compiled direct-dense 1-WL color refinement."""

import torch  # Load the PyTorch DLLs before importing the native extension.

try:
    from . import _wl_direct_dense
except ImportError as error:
    raise ImportError(
        "The direct-dense 1-WL extension is not built. Run "
        "`python setup.py build_ext --inplace` from the repository root using "
        "the same environment that runs the experiments."
    ) from error

direct_dense_wl_distinguishes = _wl_direct_dense.direct_dense_wl_distinguishes
direct_dense_wl_distinguishes_edge_index = getattr(
    _wl_direct_dense, "direct_dense_wl_distinguishes_edge_index", None
)
direct_dense_wl_enriched_l2_distinguishes_edge_index = getattr(
    _wl_direct_dense,
    "direct_dense_wl_enriched_l2_distinguishes_edge_index",
    None,
)
direct_dense_wl_l2_degree_distinguishes = getattr(
    _wl_direct_dense, "direct_dense_wl_l2_degree_distinguishes", None
)


def _dense_graph(graph):
    if graph.is_directed():
        raise ValueError("directed graphs are not supported")
    if graph.is_multigraph():
        raise ValueError("multigraphs are not supported")

    node_ids = {node: index for index, node in enumerate(graph.nodes())}
    edges = [(node_ids[u], node_ids[v]) for u, v in graph.edges()]
    return len(node_ids), edges


def exact_direct_dense_wl_distinguishes(graph1, graph2):
    """Return whether standard 1-WL distinguishes two NetworkX graphs."""
    vertex_count1, edges1 = _dense_graph(graph1)
    vertex_count2, edges2 = _dense_graph(graph2)
    return direct_dense_wl_distinguishes(
        vertex_count1, edges1, vertex_count2, edges2
    )


def exact_wl_l2_degree_distinguishes(graph1, graph2):
    """Compare ``WL-L2degree`` fingerprints without constructing ``L2``.

    BREC is unlabeled, so the input node and edge labels are constant. Stable
    joint 1-WL colors the original vertices, each original edge receives its
    unordered endpoint-color pair, and every pair of edges is represented by
    its two edge colors plus its exact implicit ``L2`` degree.
    """
    if direct_dense_wl_l2_degree_distinguishes is None:
        raise RuntimeError(
            "The WL extension predates WL-L2degree. Rebuild it with "
            "`python setup.py build_ext --inplace --force` in the graphgym "
            "environment."
        )
    vertex_count1, edges1 = _dense_graph(graph1)
    vertex_count2, edges2 = _dense_graph(graph2)
    return direct_dense_wl_l2_degree_distinguishes(
        vertex_count1, edges1, vertex_count2, edges2
    )


def exact_wl_enriched_l2_distinguishes(graph1, graph2):
    """Compare ``WL(L2^WL(G))`` using already-constructed PyG ``L2`` data.

    ``graph1`` and ``graph2`` must contain the original ``edge_index``, the
    cached ``l2_node_mapping``, and the cached ``l2_edge_index``. No ``L2``
    transformation is performed by this function.
    """
    if direct_dense_wl_enriched_l2_distinguishes_edge_index is None:
        raise RuntimeError(
            "The WL extension predates WL(L2^WL(G)). Rebuild it with "
            "`python setup.py build_ext --inplace --force` in the graphgym "
            "environment."
        )
    return direct_dense_wl_enriched_l2_distinguishes_edge_index(
        int(graph1.num_nodes),
        graph1.edge_index,
        graph1.l2_node_mapping,
        graph1.l2_edge_index,
        int(graph2.num_nodes),
        graph2.edge_index,
        graph2.l2_node_mapping,
        graph2.l2_edge_index,
    )


def exact_edge_index_wl_distinguishes(
    vertex_count1, edge_index1, vertex_count2, edge_index2
):
    """Run exact 1-WL directly on PyG edge-index tensors.

    The input may contain both orientations of every undirected edge. Keeping
    it as a tensor avoids materializing the same large SLG2 graph as Python
    tuples and NetworkX adjacency dictionaries.
    """
    if direct_dense_wl_distinguishes_edge_index is None:
        raise RuntimeError(
            "The WL extension predates tensor input support. Rebuild it with "
            "`python setup.py build_ext --inplace --force` in the graphgym "
            "environment."
        )
    return direct_dense_wl_distinguishes_edge_index(
        vertex_count1, edge_index1, vertex_count2, edge_index2
    )


__all__ = [
    "exact_direct_dense_wl_distinguishes",
    "exact_edge_index_wl_distinguishes",
    "exact_wl_enriched_l2_distinguishes",
    "exact_wl_l2_degree_distinguishes",
]
