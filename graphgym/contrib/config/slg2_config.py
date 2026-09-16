from yacs.config import CfgNode as CN

from graphgym.register import register_config


def set_cfg_slg2(cfg):
    r'''
    This function sets the default config value for SLG2 specific options
    '''

    # SLG2 Model Specific Configurations
    cfg.model.hidden_dim = 128
    cfg.model.include_topological = False
    cfg.model.only_last_h = False
    cfg.model.num_layers_transformer = 1
    cfg.model.num_layers_ffn = 2
    
    # H(1) Layer configuration
    cfg.model.hidden_dim_1 = 128
    cfg.model.num_layers1 = 2
    cfg.model.edge_node_hidden_dim = 128
    cfg.model.n_layers_ff_ef = 2

    # Modular SLG Configurations
    cfg.model.slg_hidden_dim = 128
    cfg.model.slg_hidden_dim_1 = 128
    cfg.model.slg_edge_node_hidden_dim = 128
    
    cfg.model.slg_h00_type = 'none'
    cfg.model.slg_h0_type = 'linear'
    
    cfg.model.slg_edge_type = 'ffn'
    
    cfg.model.slg_node_type = 'ffn'
    cfg.model.slg_node_add_mean = False
    
    cfg.model.slg_mp_type = 'none'
    cfg.model.slg_sgc_k = 2
    
    cfg.model.slg_inject_degree = False
    cfg.model.slg_inject_incidence = False
    
    cfg.model.slg_pool_type = 'mean'
    
    cfg.model.slg_num_layers_ffn = 2
    cfg.model.slg_num_layers_transformer = 1
    cfg.model.slg_num_heads_transformer = 4


register_config('slg2', set_cfg_slg2)
