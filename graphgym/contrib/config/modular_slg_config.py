from yacs.config import CfgNode as CN
from graphgym.register import register_config

def set_cfg_modular_slg(cfg):
    """
    Configuration for the highly modular SLG2 Network.
    """
    # Base model hidden dimensions
    cfg.model.slg_hidden_dim = 128
    cfg.model.slg_hidden_dim_1 = 128
    cfg.model.slg_edge_node_hidden_dim = 128
    
    # 1. Initial Encoder
    # 'zinc_enc', 'none'
    cfg.model.slg_h00_type = 'none'
    # 'linear', 'gcn', 'random_projection', 'none'
    cfg.model.slg_h0_type = 'linear'
    
    # 2. Edge Representation (h_e)
    # 'ffn', 'set_transformer', 'set_transformer_linear', 'set_transformer_weight'
    cfg.model.slg_edge_type = 'ffn'
    
    # 3. SLG Node Representation (h_{e,f})
    # 'ffn', 'set_transformer', 'sum', 'mean', 'max', 'linear'
    cfg.model.slg_node_type = 'ffn'
    cfg.model.slg_node_add_mean = False
    
    # 4. SLG Message Passing
    # 'gcn', 'sgc', 'set_transformer', 'none'
    cfg.model.slg_mp_type = 'none'
    cfg.model.slg_sgc_k = 2  # Used if slg_mp_type == 'sgc'
    
    # 5. Topological Features
    cfg.model.slg_inject_degree = False
    cfg.model.slg_inject_incidence = False
    
    # 6. Pooling/Readout
    # 'mean', 'max', 'mean_max', 'multipool', 'attention'
    cfg.model.slg_pool_type = 'mean'
    
    # General FFN/Transformer parameters for bricks
    cfg.model.slg_num_layers_ffn = 2
    cfg.model.slg_num_layers_transformer = 1
    cfg.model.slg_num_heads_transformer = 4

register_config('modular_slg', set_cfg_modular_slg)
