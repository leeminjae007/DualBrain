import torch
from torch import nn


class MaskedAttention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.num_heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, 3 * dim)
        self.output = nn.Linear(dim, dim)
        self.attention_dropout = nn.Dropout(dropout)

    def forward(self, tokens, valid):
        batch, length, dim = tokens.shape
        qkv = self.qkv(tokens).reshape(batch, length, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(0)
        scores = (query @ key.transpose(-2, -1)) * self.scale
        key_mask = valid[:, None, None]
        scores = scores.masked_fill(~key_mask, -torch.inf)
        maximum = scores.amax(dim=-1, keepdim=True)
        maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
        weights = torch.exp(scores - maximum)
        weights = torch.where(key_mask, weights, torch.zeros_like(weights))
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
        weights = self.attention_dropout(weights)
        output = (weights @ value).transpose(1, 2).reshape(batch, length, dim)
        return self.output(output) * valid.unsqueeze(-1)


class SpatialAttention(MaskedAttention):
    @staticmethod
    def to_rows(grid, valid):
        batch, channels, patches, dim = grid.shape
        rows = grid.permute(0, 2, 1, 3).reshape(batch * patches, channels, dim)
        mask = valid.permute(0, 2, 1).reshape(batch * patches, channels)
        return rows, mask

    @staticmethod
    def to_grid(rows, shape):
        batch, channels, patches, dim = shape
        return rows.reshape(batch, patches, channels, dim).permute(0, 2, 1, 3)


class TemporalAttention(MaskedAttention):
    @staticmethod
    def to_rows(grid, valid):
        batch, channels, patches, dim = grid.shape
        return grid.reshape(batch * channels, patches, dim), valid.reshape(batch * channels, patches)

    @staticmethod
    def to_grid(rows, shape):
        return rows.reshape(shape)


class DecoderAttention(nn.Module):
    def __init__(self, dim, heads, attention_dropout, dropout):
        super().__init__()
        self.num_heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.attention_dropout = nn.Dropout(attention_dropout)
        self.output = nn.Linear(dim, dim)
        self.output_dropout = nn.Dropout(dropout)

    def forward(self, tokens):
        batch, length, dim = tokens.shape
        qkv = self.qkv(tokens).reshape(batch, length, 3, self.num_heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        logits = (query @ key.transpose(-2, -1)) * self.scale
        probabilities = logits.softmax(dim=-1)
        weights = self.attention_dropout(probabilities)
        output = (weights @ value).transpose(1, 2).reshape(batch, length, dim)
        return self.output_dropout(self.output(output))
