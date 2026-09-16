from yacs.config import CfgNode as CN

from graphgym.register import register_config


def set_cfg_slg_pk(cfg):
    r'''
    This function sets the default config value for SLG Pruned K options
    '''
    # SLG Pruned K Specific Configurations
    cfg.dataset.slg_k = 2

register_config('slg_pk', set_cfg_slg_pk)
