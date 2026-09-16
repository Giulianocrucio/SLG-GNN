"""Mean-max-sum graph readout followed by an FFN projection."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter

from graphgym.config import cfg
from graphgym.register import register_pooling


class MeanMaxSumMLPPooling(nn.Module):
    """Project concatenated mean, max, and sum graph statistics to ``dim_in``.

    This is the GraphGym GCN counterpart to ``mean_max_sum_mlp`` in
    ``slg_gcn.py``.  Returning an embedding with the original width keeps it
    compatible with GraphGym's standard graph-level MLP head.
    """

    def __init__(self, dim_in):
        super().__init__()
        # Keep the same two-layer FFN default as the SLG-GCN readout without
        # requiring GCN configs to define SLG-specific options.
        num_layers = getattr(cfg.model, 'mean_max_sum_mlp_num_layers', 2)
        dropout = getattr(cfg.model, 'mean_max_sum_mlp_dropout',
                          cfg.gnn.dropout)
        dims = [dim_in * 3] + [dim_in] * num_layers

        self.layers = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1]) for i in range(num_layers))
        self.batchnorms = nn.ModuleList(
            nn.BatchNorm1d(dims[i + 1]) for i in range(num_layers - 1))
        self.dropout = nn.Dropout(dropout)
        self.dim_in = dim_in

    def forward(self, x, batch, size=None):
        if size is None:
            size = batch.max().item() + 1 if batch.numel() else 0
        if x.numel() == 0:
            return x.new_zeros((size, self.dim_in))

        mean_pool = scatter(x, batch, dim=0, dim_size=size, reduce='mean')
        max_pool = scatter(x, batch, dim=0, dim_size=size, reduce='max')
        sum_pool = scatter(x, batch, dim=0, dim_size=size, reduce='sum')
        x = torch.cat([mean_pool, max_pool, sum_pool], dim=-1)

        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self.batchnorms[i](x)
                x = F.gelu(x)
                x = self.dropout(x)
        return x


register_pooling('mean_max_sum_mlp', MeanMaxSumMLPPooling)
