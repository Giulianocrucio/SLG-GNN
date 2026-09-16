import torch
import torch.nn as nn
from torch_geometric.nn import GlobalAttention

from graphgym.register import register_pooling


class AttentionPooling(nn.Module):
    def __init__(self, dim_in):
        super(AttentionPooling, self).__init__()
        gate_nn = nn.Linear(dim_in, 1)
        self.pool = GlobalAttention(gate_nn=gate_nn)

    def forward(self, x, batch, size=None):
        return self.pool(x, batch, size=size)


register_pooling('attention', AttentionPooling)
