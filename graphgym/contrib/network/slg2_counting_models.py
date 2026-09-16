"""Theory-aligned SLG2 models used by the thesis counting experiments.

The two registered networks deliberately preserve an explicit histogram of
SLG2 degrees. 
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import scatter

from graphgym.config import cfg
from graphgym.models.feature_encoder_pyg import edge_encoder_dict, node_encoder_dict
from graphgym.models.head_pyg import head_dict
from graphgym.register import register_network


class _ChunkedSymmetricDiffusion(torch.autograd.Function):
    """Memory-bounded normalized adjacency multiplication.

    A direct ``x[source]`` gather materializes one hidden vector per directed
    SLG2 edge.  Dense, unpruned SLG2 batches can make that temporary several
    GiB large.  Chunk both the forward gather and its analytical backward so
    peak temporary memory is independent of the total SLG2 edge count.
    """

    @staticmethod
    def forward(ctx, x, edge_index, chunk_size):
        source, target = edge_index
        degree = torch.bincount(source, minlength=x.size(0)).to(x.dtype) + 1.0
        reciprocal = degree.reciprocal()
        inv_sqrt = degree.rsqrt()
        out = x * reciprocal.unsqueeze(-1)

        chunk_size = int(chunk_size)
        for start in range(0, source.numel(), chunk_size):
            end = min(start + chunk_size, source.numel())
            source_chunk = source[start:end]
            target_chunk = target[start:end]
            weight = inv_sqrt[source_chunk] * inv_sqrt[target_chunk]
            out.index_add_(
                0,
                target_chunk,
                x[source_chunk] * weight.unsqueeze(-1),
            )

        ctx.save_for_backward(edge_index, inv_sqrt, reciprocal)
        ctx.chunk_size = chunk_size
        return out

    @staticmethod
    def backward(ctx, grad_output):
        edge_index, inv_sqrt, reciprocal = ctx.saved_tensors
        source, target = edge_index
        grad_x = grad_output * reciprocal.unsqueeze(-1)

        for start in range(0, source.numel(), ctx.chunk_size):
            end = min(start + ctx.chunk_size, source.numel())
            source_chunk = source[start:end]
            target_chunk = target[start:end]
            weight = inv_sqrt[source_chunk] * inv_sqrt[target_chunk]
            grad_x.index_add_(
                0,
                source_chunk,
                grad_output[target_chunk] * weight.unsqueeze(-1),
            )
        return grad_x, None, None


class _MLP(nn.Module):
    """LayerNorm MLP that is also safe for singleton graphs and batches."""

    def __init__(self, dim_in, dim_hidden, dim_out, num_layers=2, dropout=0.0):
        super().__init__()
        num_layers = max(1, int(num_layers))
        dims = [dim_in] + [dim_hidden] * (num_layers - 1) + [dim_out]
        self.layers = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1]) for i in range(num_layers)
        )
        self.norms = nn.ModuleList(
            nn.LayerNorm(dims[i + 1]) for i in range(num_layers - 1)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        for index, layer in enumerate(self.layers):
            x = layer(x)
            if index < len(self.layers) - 1:
                x = self.dropout(F.gelu(self.norms[index](x)))
        return x


def _pool_three(x, batch_index, num_graphs, dim):
    """Count-preserving sum plus scale-free mean and maximum."""
    if x.numel() == 0:
        return x.new_zeros((num_graphs, 3 * dim))
    sum_pool = scatter(
        x, batch_index, dim=0, dim_size=num_graphs, reduce="sum"
    )
    mean_pool = scatter(
        x, batch_index, dim=0, dim_size=num_graphs, reduce="mean"
    )
    max_pool = scatter(
        x, batch_index, dim=0, dim_size=num_graphs, reduce="max"
    )
    return torch.cat([sum_pool, mean_pool, max_pool], dim=-1)


class _SLG2StructuralBase(nn.Module):
    """Shared invariant encoders and exact SLG2 degree-multiset readout."""

    _PAIR_STATS = 11
    _GRAPH_STATS = 12
    _HISTOGRAM_STATS = 6

    def __init__(self, dim_out):
        super().__init__()
        self.dim = int(cfg.model.slg_mod2_hidden_dim)
        self.dropout_value = float(cfg.model.slg_mod2_dropout)
        self.num_mlp_layers = int(cfg.model.slg_mod2_num_layers_ffn)

        NodeEncoder = node_encoder_dict[cfg.dataset.node_encoder_name]
        EdgeEncoder = edge_encoder_dict[cfg.dataset.edge_encoder_name]
        self.node_encoder = NodeEncoder(self.dim)
        self.edge_encoder = EdgeEncoder(self.dim)

        self.node_norm = nn.LayerNorm(self.dim)
        self.edge_norm = nn.LayerNorm(self.dim)
        self.input_dropout = nn.Dropout(self.dropout_value)

        self.edge_mlp = _MLP(
            3 * self.dim,
            self.dim,
            self.dim,
            self.num_mlp_layers,
            self.dropout_value,
        )
        self.pair_mlp = _MLP(
            3 * self.dim + self._PAIR_STATS,
            self.dim,
            self.dim,
            self.num_mlp_layers,
            self.dropout_value,
        )
        self.degree_class_mlp = _MLP(
            self._HISTOGRAM_STATS,
            self.dim,
            self.dim,
            2,
            self.dropout_value,
        )
        self.graph_stats_mlp = _MLP(
            self._GRAPH_STATS,
            self.dim,
            self.dim,
            2,
            self.dropout_value,
        )

        GNNHead = head_dict[cfg.dataset.task]
        self.post_mp = GNNHead(dim_in=self.dim, dim_out=dim_out)

    def _encode_inputs(self, batch):
        batch = self.node_encoder(batch)
        node_x = self.input_dropout(F.gelu(self.node_norm(batch.x)))
        batch = self.edge_encoder(batch)
        edge_x = self.input_dropout(F.gelu(self.edge_norm(batch.edge_attr)))
        return batch, node_x, edge_x

    def _encode_edges(self, node_x, edge_x, unique_edges):
        u, v = unique_edges
        uv = torch.cat([node_x[u], edge_x, node_x[v]], dim=-1)
        vu = torch.cat([node_x[v], edge_x, node_x[u]], dim=-1)
        return 0.5 * (self.edge_mlp(uv) + self.edge_mlp(vu))

    def _encode_pairs(self, edge_h, structure):
        e_idx, f_idx = structure["e_idx"], structure["f_idx"]
        if e_idx.numel() == 0:
            return edge_h.new_empty((0, self.dim))
        h_e, h_f = edge_h[e_idx], edge_h[f_idx]
        pair_input = torch.cat(
            [h_e + h_f, torch.abs(h_e - h_f), h_e * h_f,
             structure["pair_stats"]],
            dim=-1,
        )
        return self.pair_mlp(pair_input)

    def _structure(self, batch, dtype):
        original_batch = batch.batch
        num_graphs = getattr(
            batch, "num_graphs", int(original_batch.max().item()) + 1
        )
        unique_mask = batch.undirected_edge_mask
        unique_edges = batch.edge_index[:, unique_mask]
        edge_batch = original_batch[unique_edges[0]]

        mapping = batch.l2_node_mapping
        e_idx, f_idx = mapping[0], mapping[1]
        num_l2 = mapping.size(1)
        l2_edge_index = batch.l2_edge_index

        original_degree = torch.bincount(
            batch.edge_index[0], minlength=original_batch.numel()
        ).to(dtype)
        node_count = torch.bincount(
            original_batch, minlength=num_graphs
        ).to(dtype)
        edge_count = torch.bincount(edge_batch, minlength=num_graphs).to(dtype)

        if num_l2 > 0:
            l2_batch = edge_batch[e_idx]
            l2_degree = torch.bincount(
                l2_edge_index[0], minlength=num_l2
            ).to(dtype)
            l2_count = torch.bincount(
                l2_batch, minlength=num_graphs
            ).to(dtype)

            u, v = unique_edges
            incident = (
                (u[e_idx] == u[f_idx])
                | (u[e_idx] == v[f_idx])
                | (v[e_idx] == u[f_idx])
                | (v[e_idx] == v[f_idx])
            )
            endpoint_degree = torch.stack(
                [
                    original_degree[u[e_idx]],
                    original_degree[v[e_idx]],
                    original_degree[u[f_idx]],
                    original_degree[v[f_idx]],
                ],
                dim=-1,
            ).sort(dim=-1).values

            m = edge_count[l2_batch]
            all_pairs = 0.5 * m * (m - 1.0)
            non_neighbours = (
                all_pairs - incident.to(dtype) - l2_degree
            ).clamp_min(0.0)
            remaining_edges = 0.5 * (
                1.0 + torch.sqrt(1.0 + 8.0 * non_neighbours)
            )
            incident_edge_count = (m - remaining_edges).clamp_min(0.0)
            max_degree = (l2_count[l2_batch] - 1.0).clamp_min(1.0)

            pair_stats = torch.cat(
                [
                    torch.log1p(endpoint_degree),
                    torch.log1p(l2_degree).unsqueeze(-1),
                    (l2_degree / max_degree).unsqueeze(-1),
                    incident.to(dtype).unsqueeze(-1),
                    torch.log1p(incident_edge_count).unsqueeze(-1),
                    (incident_edge_count / m.clamp_min(1.0)).unsqueeze(-1),
                    torch.log1p(m).unsqueeze(-1),
                    torch.log1p(node_count[l2_batch]).unsqueeze(-1),
                ],
                dim=-1,
            )
        else:
            l2_batch = torch.empty(0, dtype=torch.long, device=dtype.device)
            l2_degree = torch.empty(0, dtype=dtype.dtype, device=dtype.device)
            l2_count = torch.zeros(num_graphs, dtype=dtype.dtype,
                                   device=dtype.device)
            incident = torch.empty(0, dtype=torch.bool, device=dtype.device)
            pair_stats = torch.empty(
                (0, self._PAIR_STATS), dtype=dtype.dtype, device=dtype.device
            )

        return {
            "num_graphs": num_graphs,
            "unique_mask": unique_mask,
            "unique_edges": unique_edges,
            "edge_batch": edge_batch,
            "e_idx": e_idx,
            "f_idx": f_idx,
            "l2_batch": l2_batch,
            "l2_degree": l2_degree,
            "l2_count": l2_count,
            "l2_edge_index": l2_edge_index,
            "incident": incident,
            "pair_stats": pair_stats,
            "original_batch": original_batch,
            "original_degree": original_degree,
            "node_count": node_count,
            "edge_count": edge_count,
        }

    @staticmethod
    def _variance(values, batch_index, means, num_graphs):
        return scatter(
            (values - means[batch_index]).square(),
            batch_index,
            dim=0,
            dim_size=num_graphs,
            reduce="mean",
        )

    def _graph_stats(self, structure):
        num_graphs = structure["num_graphs"]
        original_degree = structure["original_degree"]
        original_batch = structure["original_batch"]
        l2_degree = structure["l2_degree"]
        l2_batch = structure["l2_batch"]
        device = original_degree.device

        original_mean = scatter(
            original_degree, original_batch, dim=0,
            dim_size=num_graphs, reduce="mean"
        )
        original_max = scatter(
            original_degree, original_batch, dim=0,
            dim_size=num_graphs, reduce="max"
        )
        original_var = self._variance(
            original_degree, original_batch, original_mean, num_graphs
        )

        if l2_degree.numel() > 0:
            l2_mean = scatter(
                l2_degree, l2_batch, dim=0,
                dim_size=num_graphs, reduce="mean"
            )
            l2_max = scatter(
                l2_degree, l2_batch, dim=0,
                dim_size=num_graphs, reduce="max"
            )
            l2_var = self._variance(
                l2_degree, l2_batch, l2_mean, num_graphs
            )
            incident_fraction = scatter(
                structure["incident"].to(l2_degree.dtype),
                l2_batch,
                dim=0,
                dim_size=num_graphs,
                reduce="mean",
            )
        else:
            l2_mean = torch.zeros(num_graphs, device=device)
            l2_max = torch.zeros(num_graphs, device=device)
            l2_var = torch.zeros(num_graphs, device=device)
            incident_fraction = torch.zeros(num_graphs, device=device)

        if structure["l2_edge_index"].numel() > 0:
            l2_edge_batch = l2_batch[structure["l2_edge_index"][0]]
            l2_edge_count = 0.5 * torch.bincount(
                l2_edge_batch, minlength=num_graphs
            ).to(original_degree.dtype)
        else:
            l2_edge_count = torch.zeros(num_graphs, device=device)

        stats = torch.stack(
            [
                torch.log1p(structure["node_count"]),
                torch.log1p(structure["edge_count"]),
                torch.log1p(structure["l2_count"]),
                torch.log1p(l2_edge_count),
                torch.log1p(original_mean),
                torch.log1p(original_var),
                torch.log1p(original_max),
                torch.log1p(l2_mean),
                torch.log1p(l2_var),
                torch.log1p(l2_max),
                incident_fraction,
                (original_var < 1e-8).to(original_degree.dtype),
            ],
            dim=-1,
        )
        return self.graph_stats_mlp(stats)

    def _degree_histogram(self, structure):
        """Embed exact ``(L2 degree, delta) -> multiplicity`` classes."""
        outputs = []
        l2_degree = structure["l2_degree"]
        l2_batch = structure["l2_batch"]
        incident = structure["incident"]
        num_graphs = structure["num_graphs"]

        for graph_index in range(num_graphs):
            mask = l2_batch == graph_index
            if not mask.any():
                outputs.append(l2_degree.new_zeros(self.dim))
                continue

            degree = l2_degree[mask].long()
            delta = incident[mask].long()
            class_key = 2 * degree + delta
            unique_key, counts = torch.unique(
                class_key, sorted=True, return_counts=True
            )
            class_degree = torch.div(unique_key, 2, rounding_mode="floor")
            class_delta = unique_key.remainder(2)
            counts_float = counts.to(l2_degree.dtype)
            total = counts_float.sum().clamp_min(1.0)
            degree_float = class_degree.to(l2_degree.dtype)
            delta_float = class_delta.to(l2_degree.dtype)
            class_features = torch.stack(
                [
                    torch.log1p(degree_float),
                    delta_float,
                    torch.log1p(degree_float) * delta_float,
                    torch.log1p(structure["edge_count"][graph_index]).expand_as(
                        degree_float
                    ),
                    counts_float / total,
                    torch.log1p(total).expand_as(degree_float),
                ],
                dim=-1,
            )
            class_h = self.degree_class_mlp(class_features)
            outputs.append((class_h * counts_float.unsqueeze(-1)).sum(dim=0))

        return torch.stack(outputs, dim=0)

    def _finish(self, batch, graph_h):
        batch.x = graph_h
        batch.batch = torch.arange(graph_h.size(0), device=graph_h.device)
        return self.post_mp(batch)


class SLG2DegreeDeepSet(_SLG2StructuralBase):
    """No-message-passing model centered on exact SLG2 degree counts."""

    def __init__(self, dim_in, dim_out, **kwargs):
        del dim_in, kwargs
        super().__init__(dim_out)
        self.readout = _MLP(
            5 * self.dim, self.dim, self.dim, 3, self.dropout_value
        )

    def forward(self, batch):
        batch, node_x, edge_x = self._encode_inputs(batch)
        structure = self._structure(batch, node_x)
        edge_h = self._encode_edges(
            node_x, edge_x[structure["unique_mask"]],
            structure["unique_edges"]
        )
        pair_h = self._encode_pairs(edge_h, structure)
        pair_pool = _pool_three(
            pair_h, structure["l2_batch"], structure["num_graphs"], self.dim
        )
        histogram_h = self._degree_histogram(structure)
        stats_h = self._graph_stats(structure)
        graph_h = self.readout(
            torch.cat([pair_pool, histogram_h, stats_h], dim=-1)
        )
        return self._finish(batch, graph_h)


class SLG2StaticSGC(_SLG2StructuralBase):
    """SLG2 set model with parameter-free SGC-style structural diffusion.

    Neighbor aggregation has no trainable parameters.  Learned functions are
    applied only before the diffusion and after its fixed outputs are formed.
    """

    _DIFFUSION_CHUNK_SIZE = 100000

    def __init__(self, dim_in, dim_out, **kwargs):
        del dim_in, kwargs
        super().__init__(dim_out)
        self.steps = max(2, min(4, int(getattr(cfg.gnn, "layers_mp", 3))))
        self.diffusion_mixer = _MLP(
            (self.steps + 1) * self.dim,
            self.dim,
            self.dim,
            3,
            self.dropout_value,
        )
        self.readout = _MLP(
            5 * self.dim, self.dim, self.dim, 3, self.dropout_value
        )

    @staticmethod
    def _diffuse_once(x, edge_index):
        if x.numel() == 0:
            return x
        return _ChunkedSymmetricDiffusion.apply(
            x, edge_index, SLG2StaticSGC._DIFFUSION_CHUNK_SIZE
        )

    def forward(self, batch):
        batch, node_x, edge_x = self._encode_inputs(batch)
        structure = self._structure(batch, node_x)
        edge_h = self._encode_edges(
            node_x, edge_x[structure["unique_mask"]],
            structure["unique_edges"]
        )
        pair_h = self._encode_pairs(edge_h, structure)

        states = [pair_h]
        diffused = pair_h
        for _ in range(self.steps):
            diffused = self._diffuse_once(
                diffused, structure["l2_edge_index"]
            )
            states.append(diffused)
        mixed_h = self.diffusion_mixer(torch.cat(states, dim=-1))

        pair_pool = _pool_three(
            mixed_h, structure["l2_batch"], structure["num_graphs"], self.dim
        )
        histogram_h = self._degree_histogram(structure)
        stats_h = self._graph_stats(structure)
        graph_h = self.readout(
            torch.cat([pair_pool, histogram_h, stats_h], dim=-1)
        )
        return self._finish(batch, graph_h)


register_network("slg2_degree_deepset", SLG2DegreeDeepSet)
register_network("slg2_static_sgc", SLG2StaticSGC)
