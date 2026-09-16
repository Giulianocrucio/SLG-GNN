// Standalone pybind11 implementation of the direct-dense L3 degree histogram.
// Input: a simple undirected graph as dense non-negative integer edge pairs.
// Output: {L3 degree: number of L3 vertices having that degree}.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace py = pybind11;

static std::int64_t choose_three(const std::int64_t value) {
    if (value < 3) return 0;
    return value * (value - 1) * (value - 2) / 6;
}

static bool incident(
    const std::pair<int, int>& first,
    const std::pair<int, int>& second
) {
    return first.first == second.first || first.first == second.second
        || first.second == second.first || first.second == second.second;
}

static std::unordered_map<std::int64_t, std::int64_t>
direct_dense_l3_histogram(const std::vector<std::pair<int, int>>& edges) {
    const auto m = static_cast<std::int64_t>(edges.size());
    if (m < 3) return {};

    int largest_vertex = -1;
    for (const auto& edge : edges) {
        const int u = edge.first;
        const int v = edge.second;
        if (u < 0 || v < 0)
            throw std::invalid_argument("vertex IDs must be non-negative integers");
        if (u == v)
            throw std::invalid_argument("self-loops are not supported");
        largest_vertex = std::max(largest_vertex, std::max(u, v));
    }

    const int n = largest_vertex + 1;
    std::vector<std::int64_t> degree(static_cast<std::size_t>(n), 0);
    std::vector<unsigned char> adjacency(static_cast<std::size_t>(n) * n, 0);

    for (const auto& edge : edges) {
        const int u = edge.first;
        const int v = edge.second;
        const auto uv = static_cast<std::size_t>(u) * n + v;
        const auto vu = static_cast<std::size_t>(v) * n + u;
        if (adjacency[uv])
            throw std::invalid_argument("parallel or duplicate edges are not supported");
        adjacency[uv] = adjacency[vu] = 1;
        ++degree[static_cast<std::size_t>(u)];
        ++degree[static_cast<std::size_t>(v)];
    }

    const std::int64_t total_triples = choose_three(m);
    std::unordered_map<std::int64_t, std::int64_t> histogram;
    histogram.reserve(128);

    for (std::int64_t i = 0; i < m - 2; ++i) {
        const auto& first = edges[static_cast<std::size_t>(i)];

        for (std::int64_t j = i + 1; j < m - 1; ++j) {
            const auto& second = edges[static_cast<std::size_t>(j)];
            const bool adjacent_ij = incident(first, second);

            for (std::int64_t k = j + 1; k < m; ++k) {
                const auto& third = edges[static_cast<std::size_t>(k)];
                const bool adjacent_ik = incident(first, third);
                const bool adjacent_jk = incident(second, third);

                // Collect the distinct endpoints of the three selected edges.
                std::array<int, 6> endpoints = {
                    first.first, first.second,
                    second.first, second.second,
                    third.first, third.second,
                };
                std::sort(endpoints.begin(), endpoints.end());
                const auto unique_end = std::unique(endpoints.begin(), endpoints.end());
                const auto endpoint_count = static_cast<std::size_t>(
                    unique_end - endpoints.begin()
                );

                // Number of original edges touching at least one selected
                // endpoint. Internal edges are present in two degree sums.
                std::int64_t touching = 0;
                for (std::size_t a = 0; a < endpoint_count; ++a)
                    touching += degree[static_cast<std::size_t>(endpoints[a])];

                for (std::size_t a = 0; a < endpoint_count; ++a) {
                    for (std::size_t b = a + 1; b < endpoint_count; ++b) {
                        touching -= adjacency[
                            static_cast<std::size_t>(endpoints[a]) * n
                            + endpoints[b]
                        ];
                    }
                }

                // A selected edge belongs to the open incidence union only
                // when it is incident to another selected edge.
                const std::int64_t isolated_selected_edges =
                    (!adjacent_ij && !adjacent_ik)
                    + (!adjacent_ij && !adjacent_jk)
                    + (!adjacent_ik && !adjacent_jk);
                const std::int64_t incidence_union =
                    touching - isolated_selected_edges;
                const std::int64_t outside = m - incidence_union;

                // If the selected triple contains an incident pair, it was
                // counted as adjacent to itself and must be removed.
                const std::int64_t self_correction =
                    adjacent_ij || adjacent_ik || adjacent_jk;
                const std::int64_t l3_degree = total_triples
                    - choose_three(outside) - self_correction;

                ++histogram[l3_degree];
            }
        }
    }

    return histogram;
}

PYBIND11_MODULE(_l3_direct_dense, module) {
    module.doc() = "Standalone direct-dense implicit L3 degree histogram";
    module.def(
        "direct_dense_l3_histogram",
        &direct_dense_l3_histogram,
        py::arg("edges"),
        "Compute the L3 degree histogram of a simple undirected integer graph."
    );
}
