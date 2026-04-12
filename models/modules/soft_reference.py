# models/modules/soft_reference.py

from __future__ import annotations

from typing import List, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class GlobalExposureScorer(nn.Module):
    """
    Predict a scalar q_i from the deepest feature F_i^L.

    Input:
        x: [B, N, C, H, W]
    Output:
        q: [B, N]
    """

    def __init__(self, in_channels: int, hidden_channels: int | None = None, bias: bool = True) -> None:
        super().__init__()
        if hidden_channels is None:
            hidden_channels = max(in_channels // 2, 16)

        self.body = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=bias),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 1, kernel_size=1, bias=bias),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, N, C, H, W]
        q: [B, N]
        """
        if x.ndim != 5:
            raise ValueError(f"Expected x shape [B, N, C, H, W], got {tuple(x.shape)}")

        b, n, c, h, w = x.shape
        x = x.view(b * n, c, h, w)

        q = self.body(x)                  # [B*N, 1, H, W]
        q = q.mean(dim=(-2, -1))         # [B*N, 1]
        q = q.view(b, n)                 # [B, N]
        return q


class SoftReference(nn.Module):
    """
    Build differentiable soft reference features from multi-scale features.

    Inputs:
        feats: list of multi-scale features
              [F1, F2, F3, F4], each Fl: [B, N, C_l, H_l, W_l]
        mask : [B, N] bool tensor

    Outputs:
        {
            "scores": q,            # [B, N]
            "alpha": alpha,         # [B, N]
            "ref_feats": [R1, ...]  # each Rl: [B, C_l, H_l, W_l]
        }
    """

    def __init__(self, deepest_channels: int, scorer_hidden_channels: int | None = None) -> None:
        super().__init__()
        self.scorer = GlobalExposureScorer(
            in_channels=deepest_channels,
            hidden_channels=scorer_hidden_channels,
        )
    @staticmethod
    def masked_softmax(scores: torch.Tensor, mask: torch.Tensor, dim: int = 1) -> torch.Tensor:
       """
       scores: [B, N]
       mask:   [B, N] bool
       """
       if mask.dtype != torch.bool:
           mask = mask.bool()

    # AMP 下先转 float32，避免 half 溢出
       scores_fp32 = scores.float()

    # 不要再用 -1e9
       masked_scores = scores_fp32.masked_fill(~mask, -1e4)

       alpha = torch.softmax(masked_scores, dim=dim)
       alpha = alpha * mask.float()
       alpha = alpha / (alpha.sum(dim=dim, keepdim=True) + 1e-8)

       return alpha.to(scores.dtype)




    def forward(self, feats: List[torch.Tensor], mask: torch.Tensor) -> Dict[str, torch.Tensor | List[torch.Tensor]]:
        """
        feats: [F1, F2, F3, F4]
        mask: [B, N]
        """
        if len(feats) == 0:
            raise ValueError("feats must be a non-empty list")

        deepest_feat = feats[-1]  # [B, N, C_L, H_L, W_L]

        q = self.scorer(deepest_feat)               # [B, N]
        alpha = self.masked_softmax(q, mask, dim=1) # [B, N]

        ref_feats = []
        for feat in feats:
            # feat: [B, N, C, H, W]
            alpha_l = alpha[:, :, None, None, None]
            ref_feat = (alpha_l * feat).sum(dim=1)  # [B, C, H, W]
            ref_feats.append(ref_feat)

        return {
            "scores": q,
            "alpha": alpha,
            "ref_feats": ref_feats,
        }


if __name__ == "__main__":
    feats = [
        torch.randn(2, 5, 48, 128, 128),
        torch.randn(2, 5, 96, 64, 64),
        torch.randn(2, 5, 192, 32, 32),
        torch.randn(2, 5, 384, 16, 16),
    ]
    mask = torch.tensor([
        [1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1],
    ], dtype=torch.bool)

    module = SoftReference(deepest_channels=384)
    out = module(feats, mask)

    print("scores:", out["scores"].shape)
    print("alpha:", out["alpha"].shape)
    for i, r in enumerate(out["ref_feats"], 1):
        print(f"ref level {i}: {tuple(r.shape)}")