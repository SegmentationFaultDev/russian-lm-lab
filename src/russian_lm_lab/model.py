"""A small decoder-only Transformer with RoPE and an explicit KV cache."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as functional


@dataclass
class Config:
    vocab: int = 2048
    dim: int = 128
    heads: int = 4
    layers: int = 3
    context: int = 128


def rope(x, offset=0):
    length, dim = x.shape[-2:]
    position = torch.arange(offset, offset + length, device=x.device).float()
    frequency = 1 / (10000 ** (torch.arange(0, dim, 2, device=x.device).float() / dim))
    angle = position[:, None] * frequency
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack(
        (even * angle.cos() - odd * angle.sin(), even * angle.sin() + odd * angle.cos()), dim=-1
    ).flatten(-2)


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.heads
        self.norm1, self.norm2 = nn.LayerNorm(config.dim), nn.LayerNorm(config.dim)
        self.qkv = nn.Linear(config.dim, config.dim * 3, bias=False)
        self.output = nn.Linear(config.dim, config.dim, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(config.dim, config.dim * 4), nn.GELU(), nn.Linear(config.dim * 4, config.dim)
        )

    def forward(self, x, cache=None):
        batch, length, dim = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .reshape(batch, length, 3, self.heads, dim // self.heads)
            .permute(2, 0, 3, 1, 4)
        )
        offset = 0 if cache is None else cache[0].shape[-2]
        q, k = rope(q, offset), rope(k, offset)
        if cache is not None:
            k = torch.cat((cache[0], k), dim=-2)
            v = torch.cat((cache[1], v), dim=-2)
        if offset:
            mask = torch.arange(k.shape[-2], device=x.device)[None, :] <= (
                offset + torch.arange(length, device=x.device)[:, None]
            )
            attended = functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            attended = functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.output(attended.transpose(1, 2).reshape(batch, length, dim))
        return x + self.mlp(self.norm2(x)), (k, v)


class MiniGPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.dim % config.heads or (config.dim // config.heads) % 2:
            raise ValueError("Head dimension must be even")
        self.config = config
        self.embedding = nn.Embedding(config.vocab, config.dim)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(config.dim)
        self.head = nn.Linear(config.dim, config.vocab, bias=False)
        self.head.weight = self.embedding.weight
        self.apply(self.initialize)

    @staticmethod
    def initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, tokens, cache=None):
        offset = cache[0][0].shape[-2] if cache else 0
        if offset + tokens.shape[1] > self.config.context:
            raise ValueError("Context limit exceeded")
        x, updated = self.embedding(tokens), []
        for i, block in enumerate(self.blocks):
            x, item = block(x, cache[i] if cache else None)
            updated.append(item)
        return self.head(self.norm(x)), updated

    @torch.inference_mode()
    def generate(self, tokens, count, eos=0):
        output = tokens.clone()
        logits, cache = self(output)
        for _ in range(min(count, self.config.context - output.shape[1])):
            token = logits[:, -1].argmax(-1, keepdim=True)
            output = torch.cat((output, token), dim=1)
            if token.item() == eos:
                break
            logits, cache = self(token, cache)
        return output
