import torch.nn as nn
from graphgym.config import cfg
from graphgym.register import register_loss

def l1_loss(pred, true):
    if cfg.model.loss_fun == 'l1':
        true = true.float()
        l1 = nn.L1Loss(reduction=cfg.model.size_average)
        return l1(pred, true), pred

register_loss('l1', l1_loss)
