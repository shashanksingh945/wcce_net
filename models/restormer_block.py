"""
models/restormer_block.py
Restormer-style Transformer Bottleneck

Implements transposed multi-head self-attention (operates across
channels, not spatial tokens) and gated depth-wise feed-forward
network. Keeps complexity linear in resolution.

Reference: Zamir et al. "Restormer" CVPR 2022
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class LayerNorm(nn.Module):
    """Layer norm that works on (B, C, H, W) tensors."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias   = nn.Parameter(torch.zeros(dim))
        self.eps    = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W) → normalise over C
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class TransposedSelfAttention(nn.Module):
    """
    Multi-head transposed self-attention (MDTA).
    Attention computed in channel dimension: O(HW * C^2) not O((HW)^2 * C).

    Args:
        dim      : input channel count
        num_heads: number of attention heads
        bias     : use bias in projections
    """

    def __init__(self, dim: int, num_heads: int = 8, bias: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv   = nn.Conv2d(dim, dim * 3, 1, bias=bias)
        self.qkv_dw = nn.Conv2d(dim * 3, dim * 3, 3,
                                 padding=1, groups=dim * 3, bias=bias)
        self.proj  = nn.Conv2d(dim, dim, 1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        qkv = self.qkv_dw(self.qkv(x))                 # (B, 3C, H, W)

        q, k, v = qkv.chunk(3, dim=1)                  # each (B, C, H, W)

        # Reshape to heads
        head_dim = C // self.num_heads
        q = q.reshape(B, self.num_heads, head_dim, H * W)
        k = k.reshape(B, self.num_heads, head_dim, H * W)
        v = v.reshape(B, self.num_heads, head_dim, H * W)

        # Normalise
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        # Transposed attention: (B, heads, head_dim, head_dim)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v).reshape(B, C, H, W)            # (B, C, H, W)
        return self.proj(out)


class GatedFeedForward(nn.Module):
    """
    Gated depth-wise convolution feed-forward network (GDFN).

    Args:
        dim        : input channel count
        expand_fac : channel expansion factor (default 2.66 as in Restormer)
    """

    def __init__(self, dim: int, expand_fac: float = 2.66):
        super().__init__()
        hidden = int(dim * expand_fac)

        self.proj_in  = nn.Conv2d(dim, hidden * 2, 1, bias=False)
        self.dw_conv  = nn.Conv2d(hidden * 2, hidden * 2, 3,
                                   padding=1, groups=hidden * 2, bias=False)
        self.proj_out = nn.Conv2d(hidden, dim, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw_conv(self.proj_in(x))               # (B, 2*hidden, H, W)
        h1, h2 = h.chunk(2, dim=1)
        h = h1 * F.gelu(h2)                             # gating
        return self.proj_out(h)


class RestormerBlock(nn.Module):
    """
    One Restormer block: LayerNorm → MDTA → residual +
                         LayerNorm → GDFN → residual.

    Args:
        dim       : channel count
        num_heads : attention heads
        expand    : GDFN expansion factor
    """

    def __init__(self, dim: int, num_heads: int = 8, expand: float = 2.66):
        super().__init__()
        self.norm1 = LayerNorm(dim)
        self.attn  = TransposedSelfAttention(dim, num_heads)
        self.norm2 = LayerNorm(dim)
        self.ffn   = GatedFeedForward(dim, expand)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class RestormerBottleneck(nn.Module):
    """
    Stack of N Restormer blocks forming the model bottleneck.

    Args:
        dim       : channel count at bottleneck
        depth     : number of stacked blocks (default 4)
        num_heads : attention heads per block
    """

    def __init__(self, dim: int = 256, depth: int = 4, num_heads: int = 8):
        super().__init__()
        self.blocks = nn.Sequential(
            *[RestormerBlock(dim, num_heads) for _ in range(depth)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)
