from yacs.config import CfgNode as CN

from graphgym.register import register_config


def set_cfg_slg2_mod_2(cfg):
    r'''
    This function sets the default config value for SLG2 Mod 2 specific options
    '''
    # SLG2 Mod 2 Configurations
    cfg.model.slg_mod2_hidden_dim = 128
    cfg.model.slg_mod2_dropout = 0.0
    cfg.model.slg_mod2_num_layers_ffn = 2
    cfg.model.apply_optimization = False
    cfg.model.use_sparse_tensor = False


register_config('slg2_mod_2', set_cfg_slg2_mod_2)
