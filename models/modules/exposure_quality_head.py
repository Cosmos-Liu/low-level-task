from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn


class ScaleExposureQualityBlock(nn.Module):
    """
    One-scale exposure quality predictor.
    """

    def __init__(
        self,
        base_channels: int,
        hidden_channels: Optional[int] = None,
        bias: bool = False,
    ) -> None:
        super().__init__()

        in_channels = base_channels + 1
        if hidden_channels is None:
            hidden_channels = max(base_channels // 2, 32)

        self.body = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=bias),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=bias),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 1, kernel_size=1, padding=0, bias=bias),
            nn.Sigmoid(),
        )

    def forward(self, b_feat: torch.Tensor, g_feat: torch.Tensor) -> torch.Tensor:
        if b_feat.ndim != 4 or g_feat.ndim != 4:
            raise ValueError("ScaleExposureQualityBlock expects 4D inputs")

        x = torch.cat([b_feat, g_feat], dim=1)
        return self.body(x)


class ExposureQualityHead(nn.Module):
    """
    Multi-scale exposure quality head.
    """

    def __init__(
        self,
        base_channels_list: List[int],
        hidden_channels_list: Optional[List[int]] = None,
        bias: bool = False,
    ) -> None:
        super().__init__()

        self.num_scales = len(base_channels_list)

        if hidden_channels_list is None:
            hidden_channels_list = [max(c // 2, 32) for c in base_channels_list]

        self.blocks = nn.ModuleList([
            ScaleExposureQualityBlock(
                base_channels=base_channels_list[i],
                hidden_channels=hidden_channels_list[i],
                bias=bias,
            )
            for i in range(self.num_scales)
        ])

    @staticmethod
    def _apply_mask(x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        if mask is None:
            return x
        if mask.dtype != torch.bool:
            mask = mask.bool()
        return x * mask[:, :, None, None, None].float()

    def forward(
        self,
        ms_out: Dict[str, List[torch.Tensor]],
        mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, List[torch.Tensor]]:
        b_list = ms_out["B"]
        g_list = ms_out["G"]

        out_q = []

        for block, b_feat_l, g_feat_l in zip(self.blocks, b_list, g_list):
            b, n, c_b, h, w = b_feat_l.shape

            b_flat = b_feat_l.view(b * n, c_b, h, w)
            g_flat = g_feat_l.view(b * n, 1, h, w)

            q_flat = block(b_flat, g_flat)
            q_l = q_flat.view(b, n, 1, h, w)

            q_l = self._apply_mask(q_l, mask)
            out_q.append(q_l)

        return {
            "Q": out_q,
        }