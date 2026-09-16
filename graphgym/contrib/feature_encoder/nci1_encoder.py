import torch
import torch.nn as nn
from graphgym.config import cfg
from graphgym.register import register_node_encoder, register_edge_encoder

class NCI1NodeEncoder(nn.Module):
    def __init__(self, emb_dim):
        super(NCI1NodeEncoder, self).__init__()
        in_dim = cfg.share.dim_in
        self.linear = nn.Linear(in_dim, emb_dim)
        nn.init.xavier_uniform_(self.linear.weight.data)
        if self.linear.bias is not None:
            nn.init.zeros_(self.linear.bias.data)
            
        self.bn = nn.BatchNorm1d(emb_dim) if cfg.dataset.node_encoder_bn else nn.Identity()
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(getattr(cfg.model, 'slg_mod2_dropout', cfg.gnn.dropout))

    def forward(self, batch):
        if hasattr(batch, 'x') and batch.x is not None:
            x = batch.x
            if x.ndim == 1:
                x = x.unsqueeze(-1)
            x = x.float()
            h_x = self.linear(x)
            h_x = self.bn(h_x)
            h_x = self.relu(h_x)
            h_x = self.dropout(h_x)
            batch.x = h_x
            
        if hasattr(batch, 'node_feature') and batch.node_feature is not None:
            node_feature = batch.node_feature
            if node_feature.ndim == 1:
                node_feature = node_feature.unsqueeze(-1)
            node_feature = node_feature.float()
            h_node = self.linear(node_feature)
            h_node = self.bn(h_node)
            h_node = self.relu(h_node)
            h_node = self.dropout(h_node)
            batch.node_feature = h_node
            
        return batch

class NCI1EdgeEncoder(nn.Module):
    def __init__(self, emb_dim):
        super(NCI1EdgeEncoder, self).__init__()
        self.emb_dim = emb_dim
        self.linear = None
        self.bn = nn.BatchNorm1d(emb_dim) if cfg.dataset.edge_encoder_bn else nn.Identity()
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(getattr(cfg.model, 'slg_mod2_dropout', cfg.gnn.dropout))

    def forward(self, batch):
        # Determine edge_attr
        if not hasattr(batch, 'edge_attr') or batch.edge_attr is None:
            num_edges = batch.edge_index.size(1)
            edge_attr = torch.ones((num_edges, 1), dtype=torch.float, device=batch.edge_index.device)
        else:
            edge_attr = batch.edge_attr
            if edge_attr.ndim == 1:
                edge_attr = edge_attr.unsqueeze(-1)
            edge_attr = edge_attr.float()

        # Dynamically initialize or verify linear layer
        in_dim = edge_attr.size(-1)
        if self.linear is None or self.linear.weight.shape[1] != in_dim:
            self.linear = nn.Linear(in_dim, self.emb_dim).to(edge_attr.device)
            nn.init.xavier_uniform_(self.linear.weight.data)
            if self.linear.bias is not None:
                nn.init.zeros_(self.linear.bias.data)
                
        h_edge = self.linear(edge_attr)
        h_edge = self.bn(h_edge)
        h_edge = self.relu(h_edge)
        h_edge = self.dropout(h_edge)
        batch.edge_attr = h_edge

        # Also support edge_feature if present
        if hasattr(batch, 'edge_feature') and batch.edge_feature is not None:
            edge_feature = batch.edge_feature
            if edge_feature.ndim == 1:
                edge_feature = edge_feature.unsqueeze(-1)
            edge_feature = edge_feature.float()
            
            in_dim_feat = edge_feature.size(-1)
            # Create a separate linear layer if dimensions don't match, or reuse if they do
            if not hasattr(self, 'linear_feat') or self.linear_feat.weight.shape[1] != in_dim_feat:
                self.linear_feat = nn.Linear(in_dim_feat, self.emb_dim).to(edge_feature.device)
                nn.init.xavier_uniform_(self.linear_feat.weight.data)
                if self.linear_feat.bias is not None:
                    nn.init.zeros_(self.linear_feat.bias.data)
            
            h_edge_feat = self.linear_feat(edge_feature)
            h_edge_feat = self.bn(h_edge_feat)
            h_edge_feat = self.relu(h_edge_feat)
            h_edge_feat = self.dropout(h_edge_feat)
            batch.edge_feature = h_edge_feat

        return batch

register_node_encoder('NCI1Node', NCI1NodeEncoder)
register_edge_encoder('NCI1Edge', NCI1EdgeEncoder)
