"""Feature encoders for the exported substructure-counting benchmarks."""

import torch.nn as nn

from graphgym.config import cfg
from graphgym.register import register_edge_encoder, register_node_encoder


class SubstructureCountingNodeEncoder(nn.Module):
    """Project the benchmark's one- or two-dimensional float node features."""

    def __init__(self, emb_dim):
        super().__init__()
        self.linear = nn.Linear(cfg.share.dim_in, emb_dim)

    def forward(self, batch):
        batch.x = self.linear(batch.x.float())
        return batch


class SubstructureCountingEdgeEncoder(nn.Module):
    """Project the loader's single constant edge feature."""

    def __init__(self, emb_dim):
        super().__init__()
        self.linear = nn.Linear(1, emb_dim)

    def forward(self, batch):
        batch.edge_attr = self.linear(batch.edge_attr.float())
        return batch


register_node_encoder('SubstructureCountingNode', SubstructureCountingNodeEncoder)
register_edge_encoder('SubstructureCountingEdge', SubstructureCountingEdgeEncoder)
