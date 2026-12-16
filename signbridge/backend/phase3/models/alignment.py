"""Training-only pose-text alignment: masked pooling, projection head and InfoNCE.

``info_nce`` scores each pose embedding against a candidate text set (the batch, or a larger
frozen bank). ``positive_index[i]`` names the candidate paired with pose ``i``; ``ignore_mask``
marks candidates that must not act as negatives for pose ``i`` (e.g. identical or near-identical
references), so duplicates are not pushed apart. Requires at least two candidates.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_mean_pool(x: torch.Tensor, src_key_padding_mask: torch.Tensor) -> torch.Tensor:
    keep = (~src_key_padding_mask).unsqueeze(-1).to(x.dtype)
    return (x * keep).sum(1) / keep.sum(1).clamp(min=1.0)


class AlignmentHead(nn.Module):
    """LayerNorm + linear projection to the text space, then L2 normalisation."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(self.norm(pooled)).float(), dim=-1, eps=1e-6)


def info_nce(
    pose: torch.Tensor,
    text: torch.Tensor,
    positive_index: torch.Tensor,
    temperature: float,
    ignore_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if text.shape[0] < 2:
        raise ValueError("InfoNCE needs at least two text candidates")
    logits = (F.normalize(pose.float(), dim=-1) @ F.normalize(text.float(), dim=-1).T) / temperature
    if ignore_mask is not None:
        ignore = ignore_mask.clone()
        ignore[torch.arange(pose.shape[0], device=pose.device), positive_index] = False
        logits = logits.masked_fill(ignore, float("-inf"))
    return F.cross_entropy(logits, positive_index)
