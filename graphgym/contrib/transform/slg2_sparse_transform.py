"""Sparse local-replacement transform for the index-2 super line graph.

The construction adapts the local delta-2-WL neighborhood of Morris, Rattan,
and Mutzel (2020) to unordered pairs of original edges.  All ``m choose 2``
SLG2 nodes are retained.  Two such nodes are connected only when they share
one original edge and their two differing edges are incident in the original
graph.  Thus a transition replaces one coordinate locally in the line graph
of the input graph.

``l2_plus_count`` stores an inexpensive, static analogue of the paper's
LWL+ multiplicity.  For every directed local message it counts all possible
one-edge replacements of the receiver having the same initial unlabelled
line-graph type (incident or disjoint) as the sender.  This is exact at round
zero for our unordered, distinct-edge state space; later learned colors are
not discretized or globally counted.
"""

import itertools

import torch
from torch_geometric.transforms import BaseTransform

from graphgym.contrib.transform.slg2_transform import SLG2Data


def pair_to_lexicographic_id(first, second, num_edges):
    """Map unordered edge pairs to rows of ``torch.combinations(arange(m), 2)``."""
    lo = min(first, second)
    hi = max(first, second)
    return lo * (2 * num_edges - lo - 1) // 2 + hi - lo - 1


def build_sparse_slg2(unique_edges):
    """Build SLG2 nodes, local replacement edges, and round-zero plus counts."""
    device = unique_edges.device
    num_edges = unique_edges.size(1)

    if num_edges >= 2:
        l2_node_mapping = torch.combinations(
            torch.arange(num_edges, device=device), r=2
        ).t().contiguous()
    else:
        l2_node_mapping = torch.empty((2, 0), dtype=torch.long, device=device)

    if num_edges < 3:
        return (
            l2_node_mapping,
            torch.empty((2, 0), dtype=torch.long, device=device),
            torch.empty(0, dtype=torch.float, device=device),
        )

    # Vertices of the line graph are original edges.  Build its undirected
    # edge set from pairs of original edges incident at each original vertex.
    incident_by_vertex = {}
    for edge_id, (u, v) in enumerate(unique_edges.t().tolist()):
        incident_by_vertex.setdefault(u, []).append(edge_id)
        incident_by_vertex.setdefault(v, []).append(edge_id)

    line_edges = set()
    for incident_edges in incident_by_vertex.values():
        for first, second in itertools.combinations(incident_edges, 2):
            line_edges.add((min(first, second), max(first, second)))

    if not line_edges:
        return (
            l2_node_mapping,
            torch.empty((2, 0), dtype=torch.long, device=device),
            torch.empty(0, dtype=torch.float, device=device),
        )

    line_neighbors = [set() for _ in range(num_edges)]
    for first, second in line_edges:
        line_neighbors[first].add(second)
        line_neighbors[second].add(first)
    line_degree = [len(neighbors) for neighbors in line_neighbors]

    sources = []
    targets = []
    plus_counts = []

    # Fix the retained edge r.  Every line-graph edge {i,k}, disjoint from r,
    # induces a local transition {r,i} <-> {r,k} in the sparse SLG2 graph.
    for removed, replacement in sorted(line_edges):
        for retained in range(num_edges):
            if retained == removed or retained == replacement:
                continue

            node_a = pair_to_lexicographic_id(retained, removed, num_edges)
            node_b = pair_to_lexicographic_id(retained, replacement, num_edges)

            removed_incident = removed in line_neighbors[retained]
            replacement_incident = replacement in line_neighbors[retained]

            # Message B -> A: among every allowed replacement of ``removed``
            # in A, count candidates with B's initial incident/disjoint type.
            if replacement_incident:
                count_a_to_b = line_degree[retained] - int(removed_incident)
            else:
                count_a_to_b = (
                    num_edges
                    - 1
                    - line_degree[retained]
                    - int(not removed_incident)
                )

            # Reverse message A -> B uses A's type among replacements of B.
            if removed_incident:
                count_b_to_a = line_degree[retained] - int(replacement_incident)
            else:
                count_b_to_a = (
                    num_edges
                    - 1
                    - line_degree[retained]
                    - int(not replacement_incident)
                )

            sources.extend((node_b, node_a))
            targets.extend((node_a, node_b))
            plus_counts.extend((count_a_to_b, count_b_to_a))

    l2_edge_index = torch.tensor(
        [sources, targets], dtype=torch.long, device=device
    )
    l2_plus_count = torch.tensor(plus_counts, dtype=torch.float, device=device)
    if l2_plus_count.numel() > 0 and int(l2_plus_count.min()) < 1:
        raise RuntimeError("Every local neighbor must occur in its plus class")
    return l2_node_mapping, l2_edge_index, l2_plus_count


class L2SparseLocalTransform(BaseTransform):
    """Keep every SLG2 node but only local line-graph replacement edges."""

    def __call__(self, data):
        return self.forward(data)

    def forward(self, data):
        u, v = data.edge_index
        undirected_edge_mask = u < v
        unique_edges = data.edge_index[:, undirected_edge_mask]
        l2_node_mapping, l2_edge_index, l2_plus_count = build_sparse_slg2(
            unique_edges
        )

        sparse_data = SLG2Data()
        for key, item in data:
            sparse_data[key] = item
        sparse_data.l2_node_mapping = l2_node_mapping
        sparse_data.l2_edge_index = l2_edge_index
        sparse_data.l2_plus_count = l2_plus_count
        sparse_data.undirected_edge_mask = undirected_edge_mask
        return sparse_data

