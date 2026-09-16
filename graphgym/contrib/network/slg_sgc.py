import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SGConv, GraphNorm
from torch_geometric.utils import scatter, to_dense_batch
from graphgym.config import cfg
from graphgym.register import register_network
from graphgym.models.head_pyg import head_dict
from graphgym.models.feature_encoder_pyg import node_encoder_dict, edge_encoder_dict

class FFN(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, out_dim: int, num_layers: int, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList()
        self.batchnorms = nn.ModuleList()
        self.dropout = nn.Dropout(dropout)
        dims = [input_dim] + [hidden_dim] * max(0, num_layers - 1) + [out_dim]
        for i in range(num_layers):
            self.layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < num_layers - 1:
                self.batchnorms.append(nn.BatchNorm1d(dims[i + 1]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self.batchnorms[i](x)
                x = F.gelu(x)
                x = self.dropout(x)
        return x

class SetTransformerPooling(nn.Module):
    def __init__(self, dim, num_heads=4, dropout=0.0):
        super().__init__()
        self.seed = nn.Parameter(torch.Tensor(1, 1, dim))
        nn.init.xavier_uniform_(self.seed)
        self.mha = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ffn = FFN(dim, dim, dim, 2, dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, batch, num_graphs):
        x_dense, mask = to_dense_batch(x, batch, batch_size=num_graphs)
        B = x_dense.shape[0]
        seed = self.seed.expand(B, -1, -1)
        key_padding_mask = ~mask
        all_padded = key_padding_mask.all(dim=1)
        if all_padded.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_padded, 0] = False
        
        out, _ = self.mha(seed, x_dense, x_dense, key_padding_mask=key_padding_mask)
        out = out.squeeze(1)
        out[all_padded] = 0.0
        return self.norm(out + self.ffn(out))

class SLG2_Mod2_Network(nn.Module):
    def __init__(self, dim_in, dim_out, **kwargs):
        super().__init__()
        
        dim = cfg.model.slg_mod2_hidden_dim
        dropout = cfg.model.slg_mod2_dropout

        NodeEncoder = node_encoder_dict[cfg.dataset.node_encoder_name]
        self.node_encoder = NodeEncoder(dim)
        
        EdgeEncoder = edge_encoder_dict[cfg.dataset.edge_encoder_name]
        self.edge_encoder = EdgeEncoder(dim)

        self.ln0 = nn.LayerNorm(dim)
        self.dropout0 = nn.Dropout(dropout)
        
        self.bn_e = nn.BatchNorm1d(dim)
        self.dropout_e = nn.Dropout(dropout)
        
        self.ln1 = nn.LayerNorm(dim)
        self.dropout1 = nn.Dropout(dropout)

        self.ffn1 = FFN(dim * 3, dim, dim, cfg.model.slg_mod2_num_layers_ffn, dropout)
        
        self.ffn2 = FFN(dim * 2 + 1, dim, dim, cfg.model.slg_mod2_num_layers_ffn, dropout)

        self.gn2 = GraphNorm(dim)
        self.dropout2 = nn.Dropout(dropout)
        self.gcn2 = SGConv(dim, dim, K=2)

        self.gn3 = GraphNorm(dim)
        self.dropout3 = nn.Dropout(dropout)

        # Resolve pooling type (checking both slg_pool_type and graph_pooling)
        pool_type = cfg.model.slg_pool_type
        if getattr(cfg.model, 'graph_pooling', None) == 'attention':
            pool_type = 'attention'

        self.pool_type = pool_type
        if self.pool_type == 'mean_max_sum_mlp':
            self.dim_in_head = dim
            self.pool_mlp = FFN(dim * 3, dim, dim, cfg.model.slg_mod2_num_layers_ffn, dropout)
        elif self.pool_type == 'set_transformer':
            self.dim_in_head = dim
            self.set_transformer = SetTransformerPooling(dim, num_heads=4, dropout=dropout)
        elif self.pool_type == 'mean':
            self.dim_in_head = dim * 2
        elif self.pool_type == 'attention':
            self.dim_in_head = dim
        else:
            raise ValueError(f"Unknown pooling type: {self.pool_type}")

        GNNHead = head_dict[cfg.dataset.task]
        self.post_mp = GNNHead(dim_in=self.dim_in_head, dim_out=dim_out)

    def forward(self, batch):
        batch = self.node_encoder(batch)
        H0 = batch.x
        
        batch = self.edge_encoder(batch)
        H_E0 = batch.edge_attr

        H0_bar = self.dropout0(F.relu(self.ln0(H0)))
        
        HE1_bar = self.dropout_e(F.relu(self.bn_e(H_E0)))
        
        H1_bar = H0_bar

        num_graphs = getattr(batch, 'num_graphs', batch.batch.max().item() + 1 if batch.batch is not None else 1)
        num_l2 = batch.l2_node_mapping.shape[1] if hasattr(batch, 'l2_node_mapping') else 0
        
        if num_l2 > 0:
            unique_edges = batch.edge_index[:, batch.undirected_edge_mask]
            HE1_bar_undir = HE1_bar[batch.undirected_edge_mask]
            
            u_all = unique_edges[0]
            v_all = unique_edges[1]
            
            concat1 = torch.cat([H1_bar[u_all], HE1_bar_undir, H1_bar[v_all]], dim=-1)
            concat2 = torch.cat([H1_bar[v_all], HE1_bar_undir, H1_bar[u_all]], dim=-1)
            
            h_edge = 0.5 * (self.ffn1(concat1) + self.ffn1(concat2))
            
            e_idx = batch.l2_node_mapping[0]
            f_idx = batch.l2_node_mapping[1]
            
            h_e_2 = h_edge[e_idx]
            h_f_2 = h_edge[f_idx]
            
            v_ef = torch.ones((h_e_2.size(0), 1), device=h_e_2.device)
            
            concat_ef_1 = torch.cat([h_e_2, h_f_2, v_ef], dim=-1)
            concat_ef_2 = torch.cat([h_f_2, h_e_2, v_ef], dim=-1)
            
            H2 = 0.5 * (self.ffn2(concat_ef_1) + self.ffn2(concat_ef_2))
            
            l2_batch = batch.batch[u_all[e_idx]]
            l2_edges = batch.l2_edge_index
            
            H2_bar = self.dropout2(F.relu(self.gn2(H2, l2_batch)))
            
            if getattr(cfg.model, 'apply_optimization', False):
                # Graph-by-graph loop to avoid CUDA out-of-memory from huge L2 edge tensors.
                # Since graphs are disconnected, this is mathematically identical to batched execution.
                l2_node_counts = torch.bincount(l2_batch, minlength=num_graphs)
                l2_node_offsets = torch.zeros(num_graphs + 1, dtype=torch.long, device=l2_batch.device)
                torch.cumsum(l2_node_counts, dim=0, out=l2_node_offsets[1:])
                
                H3_parts = []
                for i in range(num_graphs):
                    start_node = l2_node_offsets[i].item()
                    end_node = l2_node_offsets[i+1].item()
                    if start_node == end_node:
                        continue
                    
                    H2_bar_i = H2_bar[start_node:end_node]
                    edge_mask = (l2_edges[0] >= start_node) & (l2_edges[0] < end_node)
                    l2_edges_i = l2_edges[:, edge_mask] - start_node
                    
                    if getattr(cfg.model, 'use_sparse_tensor', False):
                        from torch_sparse import SparseTensor
                        row, col = l2_edges_i[0], l2_edges_i[1]
                        adj_sparse = SparseTensor(row=row, col=col, sparse_sizes=(H2_bar_i.size(0), H2_bar_i.size(0)))
                        H3_i = H2_bar_i + self.gcn2(H2_bar_i, adj_sparse)
                    else:
                        H3_i = H2_bar_i + self.gcn2(H2_bar_i, l2_edges_i)
                    H3_parts.append(H3_i)
                
                H3 = torch.cat(H3_parts, dim=0) if len(H3_parts) > 0 else torch.empty((0, H2_bar.size(-1)), device=H2_bar.device)
            else:
                if getattr(cfg.model, 'use_sparse_tensor', False):
                    from torch_sparse import SparseTensor
                    row, col = l2_edges[0], l2_edges[1]
                    adj_sparse = SparseTensor(row=row, col=col, sparse_sizes=(H2_bar.size(0), H2_bar.size(0)))
                    H3 = H2_bar + self.gcn2(H2_bar, adj_sparse)
                else:
                    H3 = H2_bar + self.gcn2(H2_bar, l2_edges)
            
            H3_bar = self.dropout3(F.relu(self.gn3(H3, l2_batch)))
        else:
            H3_bar = torch.empty((0, H0.size(-1)), device=H0.device)
            l2_batch = torch.empty((0,), dtype=torch.long, device=H0.device)
        if self.pool_type == 'mean_max_sum_mlp':
            if H3_bar.size(0) > 0:
                mean_pool = scatter(H3_bar, l2_batch, dim=0, dim_size=num_graphs, reduce='mean')
                max_pool = scatter(H3_bar, l2_batch, dim=0, dim_size=num_graphs, reduce='max')
                sum_pool = scatter(H3_bar, l2_batch, dim=0, dim_size=num_graphs, reduce='sum')
                H_out = torch.cat([mean_pool, max_pool, sum_pool], dim=-1)
                H_out = self.pool_mlp(H_out)
            else:
                H_out = torch.zeros(num_graphs, self.dim_in_head, device=H0.device)
            batch.x = H_out
            batch.batch = torch.arange(num_graphs, device=H0.device)
        elif self.pool_type == 'set_transformer':
            if H3_bar.size(0) > 0:
                H_out = self.set_transformer(H3_bar, l2_batch, num_graphs)
            else:
                H_out = torch.zeros(num_graphs, self.dim_in_head, device=H0.device)
            batch.x = H_out
            batch.batch = torch.arange(num_graphs, device=H0.device)
        elif self.pool_type == 'mean':
            if H3_bar.size(0) > 0:
                mean_pool = scatter(H3_bar, l2_batch, dim=0, dim_size=num_graphs, reduce='mean')
                max_pool = scatter(H3_bar, l2_batch, dim=0, dim_size=num_graphs, reduce='max')
                H_out = torch.cat([mean_pool, max_pool], dim=-1)
            else:
                H_out = torch.zeros(num_graphs, self.dim_in_head, device=H0.device)
            batch.x = H_out
            batch.batch = torch.arange(num_graphs, device=H0.device)
        elif self.pool_type == 'attention':
            batch.x = H3_bar
            batch.batch = l2_batch
            
        return self.post_mp(batch)

register_network('slg_sgc', SLG2_Mod2_Network)
