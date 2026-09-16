// Standalone pybind11 implementations of pairwise 1-WL color refinement and
// WL-enriched L2 comparisons. Both graphs use dense non-negative vertex IDs;
// isolated vertices are represented by the explicit vertex counts.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace py = pybind11;

struct VectorHash {
    std::size_t operator()(const std::vector<int>& values) const noexcept {
        std::size_t seed = values.size();
        for (const int value : values) {
            seed ^= static_cast<std::size_t>(value) + 0x9e3779b9U
                + (seed << 6) + (seed >> 2);
        }
        return seed;
    }
};

static std::vector<std::vector<int>> make_adjacency(
    const int vertex_count,
    const std::vector<std::pair<int, int>>& edges,
    const bool validate_duplicates
) {
    if (vertex_count < 0)
        throw std::invalid_argument("vertex count must be non-negative");

    std::vector<std::vector<int>> adjacency(
        static_cast<std::size_t>(vertex_count)
    );
    std::unordered_set<std::size_t> seen;
    if (validate_duplicates) seen.reserve(edges.size());

    for (const auto& edge : edges) {
        const int u = edge.first;
        const int v = edge.second;
        if (u < 0 || v < 0 || u >= vertex_count || v >= vertex_count)
            throw std::invalid_argument("edge endpoint is outside the vertex range");
        if (u == v)
            throw std::invalid_argument("self-loops are not supported");

        const int low = std::min(u, v);
        const int high = std::max(u, v);
        const auto key = static_cast<std::size_t>(low) * vertex_count + high;
        if (validate_duplicates && !seen.emplace(key).second)
            throw std::invalid_argument("parallel or duplicate edges are not supported");

        adjacency[static_cast<std::size_t>(u)].push_back(v);
        adjacency[static_cast<std::size_t>(v)].push_back(u);
    }
    return adjacency;
}

static bool same_histogram(std::vector<int> first, std::vector<int> second) {
    if (first.size() != second.size()) return false;
    std::sort(first.begin(), first.end());
    std::sort(second.begin(), second.end());
    return first == second;
}

static std::size_t distinct_color_count(const std::vector<int>& colors) {
    std::vector<int> ordered = colors;
    std::sort(ordered.begin(), ordered.end());
    return static_cast<std::size_t>(
        std::unique(ordered.begin(), ordered.end()) - ordered.begin()
    );
}

static std::size_t distinct_joint_color_count(
    const std::vector<int>& colors1,
    const std::vector<int>& colors2
) {
    std::vector<int> ordered;
    ordered.reserve(colors1.size() + colors2.size());
    ordered.insert(ordered.end(), colors1.begin(), colors1.end());
    ordered.insert(ordered.end(), colors2.begin(), colors2.end());
    std::sort(ordered.begin(), ordered.end());
    return static_cast<std::size_t>(
        std::unique(ordered.begin(), ordered.end()) - ordered.begin()
    );
}

static void refine_jointly_from_colors(
    const std::vector<std::vector<int>>& adjacency1,
    const std::vector<std::vector<int>>& adjacency2,
    std::vector<int>& colors1,
    std::vector<int>& colors2
) {
    if (colors1.size() != adjacency1.size()
            || colors2.size() != adjacency2.size())
        throw std::invalid_argument("initial color count must match vertex count");

    const auto max_iterations = adjacency1.size() + adjacency2.size() + 1;
    for (std::size_t iteration = 0; iteration < max_iterations; ++iteration) {
        std::unordered_map<std::vector<int>, int, VectorHash> color_map;
        color_map.reserve(std::min<std::size_t>(
            colors1.size() + colors2.size(), 65536
        ));
        std::vector<int> new_colors1(colors1.size());
        std::vector<int> new_colors2(colors2.size());
        int next_color = 0;

        const auto refine = [&color_map, &next_color](
            const std::vector<std::vector<int>>& adjacency,
            const std::vector<int>& colors,
            std::vector<int>& new_colors
        ) {
            for (std::size_t vertex = 0; vertex < adjacency.size(); ++vertex) {
                std::vector<int> signature;
                signature.reserve(adjacency[vertex].size() + 1);
                signature.push_back(colors[vertex]);
                for (const int neighbor : adjacency[vertex])
                    signature.push_back(colors[static_cast<std::size_t>(neighbor)]);
                std::sort(signature.begin() + 1, signature.end());

                const auto inserted = color_map.emplace(signature, next_color);
                if (inserted.second) ++next_color;
                new_colors[vertex] = inserted.first->second;
            }
        };

        const auto previous_count = distinct_joint_color_count(colors1, colors2);
        refine(adjacency1, colors1, new_colors1);
        refine(adjacency2, colors2, new_colors2);
        colors1.swap(new_colors1);
        colors2.swap(new_colors2);
        if (static_cast<std::size_t>(next_color) == previous_count) return;
    }
    throw std::runtime_error("joint 1-WL did not stabilize");
}

static void stable_joint_original_colors(
    const std::vector<std::vector<int>>& adjacency1,
    const std::vector<std::vector<int>>& adjacency2,
    std::vector<int>& colors1,
    std::vector<int>& colors2
) {
    colors1.resize(adjacency1.size());
    colors2.resize(adjacency2.size());
    for (std::size_t vertex = 0; vertex < adjacency1.size(); ++vertex)
        colors1[vertex] = static_cast<int>(adjacency1[vertex].size());
    for (std::size_t vertex = 0; vertex < adjacency2.size(); ++vertex)
        colors2[vertex] = static_cast<int>(adjacency2[vertex].size());
    refine_jointly_from_colors(adjacency1, adjacency2, colors1, colors2);
}

static bool refine_jointly_until_stable(
    const std::vector<std::vector<int>>& adjacency1,
    const std::vector<std::vector<int>>& adjacency2,
    std::vector<int>& colors1,
    std::vector<int>& colors2
) {
    const auto n = adjacency1.size();
    colors1.resize(n);
    colors2.resize(n);
    for (std::size_t vertex = 0; vertex < n; ++vertex) {
        colors1[vertex] = static_cast<int>(adjacency1[vertex].size());
        colors2[vertex] = static_cast<int>(adjacency2[vertex].size());
    }
    if (!same_histogram(colors1, colors2)) return true;

    for (std::size_t iteration = 0; iteration < n; ++iteration) {
        std::unordered_map<std::vector<int>, int, VectorHash> color_map;
        color_map.reserve(2 * n);
        std::vector<int> new_colors1(n);
        std::vector<int> new_colors2(n);
        int next_color = 0;

        const auto refine = [&color_map, &next_color](
            const std::vector<std::vector<int>>& adjacency,
            const std::vector<int>& colors,
            std::vector<int>& new_colors
        ) {
            for (std::size_t vertex = 0; vertex < adjacency.size(); ++vertex) {
                std::vector<int> signature;
                signature.reserve(adjacency[vertex].size() + 1);
                signature.push_back(colors[vertex]);
                for (const int neighbor : adjacency[vertex])
                    signature.push_back(colors[static_cast<std::size_t>(neighbor)]);
                std::sort(signature.begin() + 1, signature.end());

                const auto inserted = color_map.emplace(signature, next_color);
                if (inserted.second) ++next_color;
                new_colors[vertex] = inserted.first->second;
            }
        };

        refine(adjacency1, colors1, new_colors1);
        refine(adjacency2, colors2, new_colors2);
        if (!same_histogram(new_colors1, new_colors2)) return true;

        const auto previous_count = distinct_color_count(colors1);
        const auto new_count = distinct_color_count(new_colors1);
        colors1.swap(new_colors1);
        colors2.swap(new_colors2);
        if (new_count == previous_count) return false;
    }
    return false;
}

static bool direct_dense_wl_distinguishes_impl(
    const int vertex_count1,
    const std::vector<std::pair<int, int>>& edges1,
    const int vertex_count2,
    const std::vector<std::pair<int, int>>& edges2,
    const bool validate_duplicates
) {
    if (vertex_count1 != vertex_count2 || edges1.size() != edges2.size())
        return true;

    const auto adjacency1 = make_adjacency(
        vertex_count1, edges1, validate_duplicates
    );
    const auto adjacency2 = make_adjacency(
        vertex_count2, edges2, validate_duplicates
    );
    std::vector<int> colors1;
    std::vector<int> colors2;
    return refine_jointly_until_stable(
        adjacency1, adjacency2, colors1, colors2
    );
}

static bool direct_dense_wl_distinguishes(
    const int vertex_count1,
    const std::vector<std::pair<int, int>>& edges1,
    const int vertex_count2,
    const std::vector<std::pair<int, int>>& edges2
) {
    return direct_dense_wl_distinguishes_impl(
        vertex_count1, edges1, vertex_count2, edges2, true
    );
}

static std::vector<std::pair<int, int>> tensor_edges(
    torch::Tensor edge_index,
    const int vertex_count
) {
    if (edge_index.dim() != 2 || edge_index.size(0) != 2)
        throw std::invalid_argument("edge_index must have shape [2, num_edges]");

    edge_index = edge_index.cpu().contiguous().to(torch::kInt64);
    const auto values = edge_index.accessor<std::int64_t, 2>();
    std::vector<std::pair<int, int>> edges;
    edges.reserve(static_cast<std::size_t>(edge_index.size(1) / 2));
    for (std::int64_t index = 0; index < edge_index.size(1); ++index) {
        const auto u64 = values[0][index];
        const auto v64 = values[1][index];
        if (u64 < 0 || v64 < 0 || u64 >= vertex_count || v64 >= vertex_count)
            throw std::invalid_argument("edge endpoint is outside the vertex range");
        if (u64 < v64)
            edges.emplace_back(static_cast<int>(u64), static_cast<int>(v64));
    }
    return edges;
}

static std::vector<std::vector<int>> tensor_adjacency(
    torch::Tensor edge_index,
    const int vertex_count
) {
    if (vertex_count < 0)
        throw std::invalid_argument("vertex count must be non-negative");
    if (edge_index.dim() != 2 || edge_index.size(0) != 2)
        throw std::invalid_argument("edge_index must have shape [2, num_edges]");

    edge_index = edge_index.cpu().contiguous().to(torch::kInt64);
    const auto values = edge_index.accessor<std::int64_t, 2>();
    std::vector<std::size_t> degrees(static_cast<std::size_t>(vertex_count), 0);
    for (std::int64_t index = 0; index < edge_index.size(1); ++index) {
        const auto u64 = values[0][index];
        const auto v64 = values[1][index];
        if (u64 < 0 || v64 < 0 || u64 >= vertex_count || v64 >= vertex_count)
            throw std::invalid_argument("edge endpoint is outside the vertex range");
        if (u64 == v64)
            throw std::invalid_argument("self-loops are not supported");
        if (u64 < v64) {
            ++degrees[static_cast<std::size_t>(u64)];
            ++degrees[static_cast<std::size_t>(v64)];
        }
    }

    std::vector<std::vector<int>> adjacency(
        static_cast<std::size_t>(vertex_count)
    );
    for (std::size_t vertex = 0; vertex < adjacency.size(); ++vertex)
        adjacency[vertex].reserve(degrees[vertex]);
    for (std::int64_t index = 0; index < edge_index.size(1); ++index) {
        const auto u64 = values[0][index];
        const auto v64 = values[1][index];
        if (u64 < v64) {
            const int u = static_cast<int>(u64);
            const int v = static_cast<int>(v64);
            adjacency[static_cast<std::size_t>(u)].push_back(v);
            adjacency[static_cast<std::size_t>(v)].push_back(u);
        }
    }
    return adjacency;
}

static std::vector<std::pair<int, int>> tensor_mapping(
    torch::Tensor mapping,
    const std::size_t original_edge_count
) {
    if (mapping.dim() != 2 || mapping.size(0) != 2)
        throw std::invalid_argument("l2_node_mapping must have shape [2, num_l2_nodes]");
    mapping = mapping.cpu().contiguous().to(torch::kInt64);
    const auto values = mapping.accessor<std::int64_t, 2>();
    std::vector<std::pair<int, int>> result;
    result.reserve(static_cast<std::size_t>(mapping.size(1)));
    for (std::int64_t index = 0; index < mapping.size(1); ++index) {
        const auto first = values[0][index];
        const auto second = values[1][index];
        if (first < 0 || second < 0
                || static_cast<std::size_t>(first) >= original_edge_count
                || static_cast<std::size_t>(second) >= original_edge_count
                || first == second)
            throw std::invalid_argument("invalid original-edge index in l2_node_mapping");
        result.emplace_back(static_cast<int>(first), static_cast<int>(second));
    }
    return result;
}

static std::array<int, 2> stable_edge_color(
    const std::pair<int, int>& edge,
    const std::vector<int>& vertex_colors
) {
    const int first = vertex_colors[static_cast<std::size_t>(edge.first)];
    const int second = vertex_colors[static_cast<std::size_t>(edge.second)];
    return {std::min(first, second), std::max(first, second)};
}

static std::vector<int> l2_initial_signature(
    const std::pair<int, int>& edge_pair,
    const std::vector<std::array<int, 2>>& edge_colors
) {
    auto first = edge_colors[static_cast<std::size_t>(edge_pair.first)];
    auto second = edge_colors[static_cast<std::size_t>(edge_pair.second)];
    if (second < first) std::swap(first, second);
    return {first[0], first[1], second[0], second[1]};
}

static bool direct_dense_wl_enriched_l2_distinguishes_edge_index(
    const int original_vertex_count1,
    const torch::Tensor& original_edge_index1,
    const torch::Tensor& l2_node_mapping1,
    const torch::Tensor& l2_edge_index1,
    const int original_vertex_count2,
    const torch::Tensor& original_edge_index2,
    const torch::Tensor& l2_node_mapping2,
    const torch::Tensor& l2_edge_index2
) {
    const auto original_edges1 = tensor_edges(
        original_edge_index1, original_vertex_count1
    );
    const auto original_edges2 = tensor_edges(
        original_edge_index2, original_vertex_count2
    );
    const auto original_adjacency1 = make_adjacency(
        original_vertex_count1, original_edges1, false
    );
    const auto original_adjacency2 = make_adjacency(
        original_vertex_count2, original_edges2, false
    );

    std::vector<int> original_colors1;
    std::vector<int> original_colors2;
    stable_joint_original_colors(
        original_adjacency1, original_adjacency2,
        original_colors1, original_colors2
    );

    std::vector<std::array<int, 2>> edge_colors1;
    std::vector<std::array<int, 2>> edge_colors2;
    edge_colors1.reserve(original_edges1.size());
    edge_colors2.reserve(original_edges2.size());
    for (const auto& edge : original_edges1)
        edge_colors1.push_back(stable_edge_color(edge, original_colors1));
    for (const auto& edge : original_edges2)
        edge_colors2.push_back(stable_edge_color(edge, original_colors2));

    const auto mapping1 = tensor_mapping(l2_node_mapping1, original_edges1.size());
    const auto mapping2 = tensor_mapping(l2_node_mapping2, original_edges2.size());
    const int l2_vertex_count1 = static_cast<int>(mapping1.size());
    const int l2_vertex_count2 = static_cast<int>(mapping2.size());
    const auto l2_adjacency1 = tensor_adjacency(
        l2_edge_index1, l2_vertex_count1
    );
    const auto l2_adjacency2 = tensor_adjacency(
        l2_edge_index2, l2_vertex_count2
    );

    std::unordered_map<std::vector<int>, int, VectorHash> initial_palette;
    initial_palette.reserve(std::min<std::size_t>(
        mapping1.size() + mapping2.size(), 65536
    ));
    std::vector<int> l2_colors1(mapping1.size());
    std::vector<int> l2_colors2(mapping2.size());
    int next_color = 0;
    const auto assign_initial = [&initial_palette, &next_color](
        const std::vector<std::pair<int, int>>& mapping,
        const std::vector<std::array<int, 2>>& edge_colors,
        std::vector<int>& colors
    ) {
        for (std::size_t index = 0; index < mapping.size(); ++index) {
            auto signature = l2_initial_signature(mapping[index], edge_colors);
            const auto inserted = initial_palette.emplace(signature, next_color);
            if (inserted.second) ++next_color;
            colors[index] = inserted.first->second;
        }
    };
    assign_initial(mapping1, edge_colors1, l2_colors1);
    assign_initial(mapping2, edge_colors2, l2_colors2);
    refine_jointly_from_colors(
        l2_adjacency1, l2_adjacency2, l2_colors1, l2_colors2
    );
    return !same_histogram(l2_colors1, l2_colors2);
}

struct EnrichedDegreeSignature {
    std::int64_t l2_degree;
    std::array<int, 2> first_edge_color;
    std::array<int, 2> second_edge_color;

    bool operator==(const EnrichedDegreeSignature& other) const noexcept {
        return l2_degree == other.l2_degree
            && first_edge_color == other.first_edge_color
            && second_edge_color == other.second_edge_color;
    }
};

struct EnrichedDegreeSignatureHash {
    std::size_t operator()(const EnrichedDegreeSignature& signature) const noexcept {
        std::size_t seed = std::hash<std::int64_t>{}(signature.l2_degree);
        const int values[4] = {
            signature.first_edge_color[0], signature.first_edge_color[1],
            signature.second_edge_color[0], signature.second_edge_color[1],
        };
        for (const int value : values) {
            seed ^= static_cast<std::size_t>(value) + 0x9e3779b9U
                + (seed << 6) + (seed >> 2);
        }
        return seed;
    }
};

using EnrichedDegreeDifference = std::unordered_map<
    EnrichedDegreeSignature, std::int64_t, EnrichedDegreeSignatureHash
>;

static void add_wl_l2_degree_fingerprint(
    const std::vector<std::pair<int, int>>& edges,
    const std::vector<int>& vertex_colors,
    const std::int64_t delta,
    EnrichedDegreeDifference& difference
) {
    const auto m = static_cast<std::int64_t>(edges.size());
    if (m < 2) return;
    const auto n = vertex_colors.size();
    std::vector<int> degree(n, 0);
    std::vector<unsigned char> adjacency(n * n, 0);
    std::vector<std::array<int, 2>> edge_colors;
    edge_colors.reserve(edges.size());
    for (const auto& edge : edges) {
        const int u = edge.first;
        const int v = edge.second;
        if (u < 0 || v < 0
                || static_cast<std::size_t>(u) >= n
                || static_cast<std::size_t>(v) >= n)
            throw std::invalid_argument("edge endpoint is outside the vertex range");
        const auto uv = static_cast<std::size_t>(u) * n + v;
        const auto vu = static_cast<std::size_t>(v) * n + u;
        if (adjacency[uv])
            throw std::invalid_argument("parallel or duplicate edges are not supported");
        adjacency[uv] = adjacency[vu] = 1;
        ++degree[static_cast<std::size_t>(u)];
        ++degree[static_cast<std::size_t>(v)];
        edge_colors.push_back(stable_edge_color(edge, vertex_colors));
    }

    const std::int64_t total_pairs = m * (m - 1) / 2;
    for (std::int64_t first_index = 0; first_index < m - 1; ++first_index) {
        const auto [u, v] = edges[static_cast<std::size_t>(first_index)];
        for (std::int64_t second_index = first_index + 1;
                second_index < m; ++second_index) {
            const auto [x, y] = edges[static_cast<std::size_t>(second_index)];
            bool incident = true;
            std::int64_t incident_edge_count;
            if (u == x) {
                incident_edge_count = degree[u] + degree[v] + degree[y] - 2
                    - adjacency[static_cast<std::size_t>(v) * n + y];
            } else if (u == y) {
                incident_edge_count = degree[u] + degree[v] + degree[x] - 2
                    - adjacency[static_cast<std::size_t>(v) * n + x];
            } else if (v == x) {
                incident_edge_count = degree[v] + degree[u] + degree[y] - 2
                    - adjacency[static_cast<std::size_t>(u) * n + y];
            } else if (v == y) {
                incident_edge_count = degree[v] + degree[u] + degree[x] - 2
                    - adjacency[static_cast<std::size_t>(u) * n + x];
            } else {
                incident = false;
                const int cross_edges =
                    adjacency[static_cast<std::size_t>(u) * n + x]
                    + adjacency[static_cast<std::size_t>(u) * n + y]
                    + adjacency[static_cast<std::size_t>(v) * n + x]
                    + adjacency[static_cast<std::size_t>(v) * n + y];
                incident_edge_count = degree[u] + degree[v] + degree[x] + degree[y]
                    - 4 - cross_edges;
            }
            const std::int64_t outside = m - incident_edge_count;
            const std::int64_t l2_degree = total_pairs
                - (incident ? 1 : 0) - outside * (outside - 1) / 2;

            auto first_color = edge_colors[static_cast<std::size_t>(first_index)];
            auto second_color = edge_colors[static_cast<std::size_t>(second_index)];
            if (second_color < first_color) std::swap(first_color, second_color);
            const EnrichedDegreeSignature signature{
                l2_degree, first_color, second_color
            };
            const auto found = difference.find(signature);
            if (found == difference.end()) {
                difference.emplace(signature, delta);
            } else {
                found->second += delta;
                if (found->second == 0) difference.erase(found);
            }
        }
    }
}

static bool direct_dense_wl_l2_degree_distinguishes(
    const int vertex_count1,
    const std::vector<std::pair<int, int>>& edges1,
    const int vertex_count2,
    const std::vector<std::pair<int, int>>& edges2
) {
    const auto adjacency1 = make_adjacency(vertex_count1, edges1, true);
    const auto adjacency2 = make_adjacency(vertex_count2, edges2, true);
    std::vector<int> colors1;
    std::vector<int> colors2;
    stable_joint_original_colors(adjacency1, adjacency2, colors1, colors2);

    EnrichedDegreeDifference difference;
    difference.reserve(256);
    add_wl_l2_degree_fingerprint(edges1, colors1, 1, difference);
    add_wl_l2_degree_fingerprint(edges2, colors2, -1, difference);
    return !difference.empty();
}

static bool direct_dense_wl_distinguishes_edge_index(
    const int vertex_count1,
    const torch::Tensor& edge_index1,
    const int vertex_count2,
    const torch::Tensor& edge_index2
) {
    auto edges1 = tensor_edges(edge_index1, vertex_count1);
    auto edges2 = tensor_edges(edge_index2, vertex_count2);
    return direct_dense_wl_distinguishes_impl(
        vertex_count1, edges1, vertex_count2, edges2, false
    );
}

PYBIND11_MODULE(_wl_direct_dense, module) {
    module.doc() = "Standalone direct-dense pairwise 1-WL color refinement";
    module.def(
        "direct_dense_wl_distinguishes",
        &direct_dense_wl_distinguishes,
        py::arg("vertex_count1"),
        py::arg("edges1"),
        py::arg("vertex_count2"),
        py::arg("edges2"),
        "Return true exactly when 1-WL distinguishes the two graphs."
    );
    module.def(
        "direct_dense_wl_distinguishes_edge_index",
        &direct_dense_wl_distinguishes_edge_index,
        py::arg("vertex_count1"),
        py::arg("edge_index1"),
        py::arg("vertex_count2"),
        py::arg("edge_index2"),
        "Run exact 1-WL directly on undirected PyG edge-index tensors."
    );
    module.def(
        "direct_dense_wl_enriched_l2_distinguishes_edge_index",
        &direct_dense_wl_enriched_l2_distinguishes_edge_index,
        py::arg("original_vertex_count1"),
        py::arg("original_edge_index1"),
        py::arg("l2_node_mapping1"),
        py::arg("l2_edge_index1"),
        py::arg("original_vertex_count2"),
        py::arg("original_edge_index2"),
        py::arg("l2_node_mapping2"),
        py::arg("l2_edge_index2"),
        "Run stable WL on G, initialize cached L2 vertices from the resulting "
        "edge colors, and run stable WL on L2 without constructing L2."
    );
    module.def(
        "direct_dense_wl_l2_degree_distinguishes",
        &direct_dense_wl_l2_degree_distinguishes,
        py::arg("vertex_count1"),
        py::arg("edges1"),
        py::arg("vertex_count2"),
        py::arg("edges2"),
        "Compare exact stable-WL-enriched implicit L2 degree histograms."
    );
}
