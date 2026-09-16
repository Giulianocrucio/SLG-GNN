"""NetworkX adapter for the compiled direct-dense L3 degree algorithm."""

try:
    from ._l3_direct_dense import direct_dense_l3_histogram
except ImportError as error:
    raise ImportError(
        "The direct-dense L3 extension is not built. Run "
        "`python setup.py build_ext --inplace` from the repository root using "
        "the same environment that runs the experiments."
    ) from error


def exact_direct_dense_l3_degrees(graph):
    """Return the exact L3 degree histogram without constructing L3(G)."""
    if graph.is_directed():
        raise ValueError("directed graphs are not supported")
    if graph.is_multigraph():
        raise ValueError("multigraphs are not supported")

    node_ids = {node: index for index, node in enumerate(graph.nodes())}
    edges = [(node_ids[u], node_ids[v]) for u, v in graph.edges()]
    return direct_dense_l3_histogram(edges)


__all__ = ["exact_direct_dense_l3_degrees"]
