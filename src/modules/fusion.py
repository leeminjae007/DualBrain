import torch
from torch import nn
from torch.nn import functional as F


class PatchFusionGate(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim, 2 * dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, s2t, t2s):
        gate = F.linear(torch.cat((s2t, t2s), dim=-1), self.weight, self.bias).sigmoid()
        return gate
