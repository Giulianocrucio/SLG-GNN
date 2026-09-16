"""Configuration defaults for the synthetic substructure-counting datasets."""

from graphgym.register import register_config


def set_cfg_substructure_counting(cfg):
    """Add dataset selectors used by the registered PyG loader."""
    cfg.dataset.substructure_dataset = 'dataset1'
    cfg.dataset.substructure_task = 'triangle'
    cfg.dataset.substructure_use_l2 = False


register_config('substructure_counting', set_cfg_substructure_counting)
