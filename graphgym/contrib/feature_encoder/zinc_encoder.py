import torch
import torch.nn as nn
from graphgym.register import register_node_encoder, register_edge_encoder

class ZINCNodeEncoder(nn.Module):
    def __init__(self, emb_dim):
        super(ZINCNodeEncoder, self).__init__()
        # ZINC subset has 21 atom types (we use 28 to cover the full set if needed)
        self.encoder = nn.Embedding(28, emb_dim)
        nn.init.xavier_uniform_(self.encoder.weight.data)

    def forward(self, batch):
        if hasattr(batch, 'x'):
            batch.x = self.encoder(batch.x.squeeze(-1).long())
        if hasattr(batch, 'node_feature'):
            batch.node_feature = self.encoder(batch.node_feature.squeeze(-1).long())
        return batch

class ZINCEdgeEncoder(nn.Module):
    def __init__(self, emb_dim):
        super(ZINCEdgeEncoder, self).__init__()
        # ZINC has 4 types of bonds
        self.encoder = nn.Embedding(4, emb_dim)
        nn.init.xavier_uniform_(self.encoder.weight.data)

    def forward(self, batch):
        if hasattr(batch, 'edge_attr'):
            batch.edge_attr = self.encoder(batch.edge_attr.squeeze(-1).long())
        if hasattr(batch, 'edge_feature'):
            batch.edge_feature = self.encoder(batch.edge_feature.squeeze(-1).long())
        return batch

register_node_encoder('ZINCNode', ZINCNodeEncoder)
register_edge_encoder('ZINCEdge', ZINCEdgeEncoder)
