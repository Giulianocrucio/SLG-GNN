// Standalone pybind11 implementation of the direct-dense L2 degree histogram.
// Input: a simple undirected graph as dense non-negative integer edge pairs.
// Output: {L2 degree: number of L2 vertices having that degree}.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace py = pybind11;

static std::unordered_map<std::int64_t, std::int64_t>
direct_dense_histogram(const std::vector<std::pair<int, int>>& edges) {
    const auto m = static_cast<std::int64_t>(edges.size());
    if (m < 2) return {};

    int largest_vertex = -1;
    for (const auto& [u, v] : edges) {
        if (u < 0 || v < 0)
            throw std::invalid_argument("vertex IDs must be non-negative integers");
        if (u == v)
            throw std::invalid_argument("self-loops are not supported");
        largest_vertex = std::max(largest_vertex, std::max(u, v));
    }

    const int n = largest_vertex + 1;
    std::vector<int> degree(n, 0);
    std::vector<unsigned char> adjacency(static_cast<std::size_t>(n) * n, 0);

    for (const auto& [u, v] : edges) {
        const auto uv = static_cast<std::size_t>(u) * n + v;
        const auto vu = static_cast<std::size_t>(v) * n + u;
        if (adjacency[uv])
            throw std::invalid_argument("parallel or duplicate edges are not supported");
        adjacency[uv] = adjacency[vu] = 1;
        ++degree[u];
        ++degree[v];
    }

    const std::int64_t total_pairs = m * (m - 1) / 2;
    std::vector<std::int64_t> dense_counts(
        static_cast<std::size_t>(total_pairs), 0
    );

    for (std::int64_t i = 0; i < m - 1; ++i) {
        const auto [u, v] = edges[static_cast<std::size_t>(i)];

        for (std::int64_t j = i + 1; j < m; ++j) {
            const auto [x, y] = edges[static_cast<std::size_t>(j)];

            bool selected_edges_are_adjacent = true;
            std::int64_t incident_edges;

            if (u == x) {
                incident_edges = degree[u] + degree[v] + degree[y] - 2
                    - adjacency[static_cast<std::size_t>(v) * n + y];
            } else if (u == y) {
                incident_edges = degree[u] + degree[v] + degree[x] - 2
                    - adjacency[static_cast<std::size_t>(v) * n + x];
            } else if (v == x) {
                incident_edges = degree[v] + degree[u] + degree[y] - 2
                    - adjacency[static_cast<std::size_t>(u) * n + y];
            } else if (v == y) {
                incident_edges = degree[v] + degree[u] + degree[x] - 2
                    - adjacency[static_cast<std::size_t>(u) * n + x];
            } else {
                selected_edges_are_adjacent = false;
                const int cross_edges =
                    adjacency[static_cast<std::size_t>(u) * n + x]
                    + adjacency[static_cast<std::size_t>(u) * n + y]
                    + adjacency[static_cast<std::size_t>(v) * n + x]
                    + adjacency[static_cast<std::size_t>(v) * n + y];

                incident_edges = degree[u] + degree[v] + degree[x] + degree[y]
                    - 4 - cross_edges;
            }

            const std::int64_t outside = m - incident_edges;
            const std::int64_t l2_degree = total_pairs
                - (selected_edges_are_adjacent ? 1 : 0)
                - outside * (outside - 1) / 2;

            ++dense_counts[static_cast<std::size_t>(l2_degree)];
        }
    }

    std::unordered_map<std::int64_t, std::int64_t> histogram;
    histogram.reserve(64);
    for (std::size_t d = 0; d < dense_counts.size(); ++d) {
        if (dense_counts[d] != 0)
            histogram.emplace(static_cast<std::int64_t>(d), dense_counts[d]);
    }
    return histogram;
}

PYBIND11_MODULE(_l2_direct_dense, module) {
    module.doc() = "Standalone direct-dense implicit L2 degree histogram";
    module.def(
        "direct_dense_histogram",
        &direct_dense_histogram,
        py::arg("edges"),
        "Compute the L2 degree histogram of a simple undirected integer graph."
    );
}
