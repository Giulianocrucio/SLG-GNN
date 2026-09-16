import torch
import torch.nn as nn
from graphgym.config import cfg
from graphgym.register import register_node_encoder

class EnzymesNodeEncoder(nn.Module):
    def __init__(self, emb_dim):
        super(EnzymesNodeEncoder, self).__init__()
        # Enzymes dataset has node features of dimension cfg.share.dim_in (can be 3 or 21)
        in_dim = cfg.share.dim_in
        self.linear = nn.Linear(in_dim, emb_dim)
        nn.init.xavier_uniform_(self.linear.weight.data)
        if self.linear.bias is not None:
            nn.init.zeros_(self.linear.bias.data)

    def forward(self, batch):
        if hasattr(batch, 'x') and batch.x is not None:
            x = batch.x
            if x.ndim == 1:
                x = x.unsqueeze(-1)
            x = x.float()
            batch.x = self.linear(x)
            
        if hasattr(batch, 'node_feature') and batch.node_feature is not None:
            node_feature = batch.node_feature
            if node_feature.ndim == 1:
                node_feature = node_feature.unsqueeze(-1)
            node_feature = node_feature.float()
            batch.node_feature = self.linear(node_feature)
            
        return batch

register_node_encoder('EnzymesNode', EnzymesNodeEncoder)
