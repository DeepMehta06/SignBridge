"""Mask-aware residual temporal convolution blocks applied to fused pose frames.

Each block is ``x + Dropout(GELU(Conv1d(LayerNorm(x) * keep)))`` followed by re-zeroing padded
frames. Padded frames are zeroed before every convolution, so a valid frame sees exactly the same
zeros past the end of its clip whether the batch is padded or not (the convolution's own zero
padding at the true sequence end is identical), which makes valid outputs invariant to batch
padding. Stride 1 and an odd kernel keep the sequence length and source mask unchanged. This is
symmetric (non-causal) context, suitable for offline full-clip translation only.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MaskedTemporalBlock(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 5, dropout: float = 0.1):
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError(f"kernel_size must be odd to preserve length, got {kernel_size}")
        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        h = self.norm(x) * keep
        h = self.conv(h.transpose(1, 2)).transpose(1, 2)
        h = self.dropout(self.act(h))
        return (x + h) * keep


class TemporalEncoder(nn.Module):
    def __init__(self, dim: int, num_blocks: int, kernel_size: int = 5, dropout: float = 0.1):
        super().__init__()
        self.blocks = nn.ModuleList(
            MaskedTemporalBlock(dim, kernel_size, dropout) for _ in range(num_blocks)
        )
        self.kernel_size = kernel_size

    @property
    def receptive_field(self) -> int:
        return 1 + len(self.blocks) * (self.kernel_size - 1)

    def forward(self, x: torch.Tensor, src_key_padding_mask: torch.Tensor) -> torch.Tensor:
        keep = (~src_key_padding_mask).unsqueeze(-1).to(x.dtype)
        x = x * keep
        for block in self.blocks:
            x = block(x, keep)
        return x
