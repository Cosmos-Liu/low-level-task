from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaleBlurProbabilityBlock(nn.Module):
    def __init__(
        self,
        detail_channels: int,
        structure_channels: int,
        highpass_channels: int = 3,
        hidden_channels: Optional[int] = None,
        bias: bool = False,
    ) -> None:
        super().__init__()

        in_channels = detail_channels + structure_channels + highpass_channels
        if hidden_channels is None:
            hidden_channels = max(detail_channels // 2, 32)

        self.body = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=bias),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=bias),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 1, kernel_size=1, padding=0, bias=bias),
            nn.Sigmoid(),
        )

    def forward(self, d_feat: torch.Tensor, s_feat: torch.Tensor, h_feat: torch.Tensor) -> torch.Tensor:
        if d_feat.ndim != 4 or s_feat.ndim != 4 or h_feat.ndim != 4:
            raise ValueError("ScaleBlurProbabilityBlock expects 4D inputs")

        if d_feat.shape[-2:] != s_feat.shape[-2:] or d_feat.shape[-2:] != h_feat.shape[-2:]:
            raise ValueError(
                f"Spatial size mismatch: D {d_feat.shape}, S {s_feat.shape}, H {h_feat.shape}"
            )

        x = torch.cat([d_feat, s_feat, h_feat], dim=1)
        return self.body(x)


class BlurProbabilityHead(nn.Module):
    def __init__(
        self,
        detail_channels_list: List[int],
        structure_channels_list: List[int],
        highpass_channels: int = 3,
        hidden_channels_list: Optional[List[int]] = None,
        bias: bool = False,
    ) -> None:
        super().__init__()

        self.num_scales = len(detail_channels_list)
        if len(structure_channels_list) != self.num_scales:
            raise ValueError("detail_channels_list and structure_channels_list must have the same length")

        if hidden_channels_list is None:
            hidden_channels_list = [max(c // 2, 32) for c in detail_channels_list]
        if len(hidden_channels_list) != self.num_scales:
            raise ValueError("hidden_channels_list must have the same length as detail_channels_list")

        self.blocks = nn.ModuleList([
            ScaleBlurProbabilityBlock(
                detail_channels=detail_channels_list[i],
                structure_channels=structure_channels_list[i],
                highpass_channels=highpass_channels,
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

    @staticmethod
    def tv_regularization(u: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if mask is not None:
            u = u * mask[:, :, None, None, None].float()

        dx = u[:, :, :, :, 1:] - u[:, :, :, :, :-1]
        dy = u[:, :, :, 1:, :] - u[:, :, :, :-1, :]
        return dx.abs().mean() + dy.abs().mean()

    def forward(
        self,
        ms_out: Dict[str, List[torch.Tensor]],
        highpass_priors: List[torch.Tensor],
        mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, List[torch.Tensor] | torch.Tensor]:
        d_list = ms_out["D"]
        s_list = ms_out["S"]

        if len(d_list) != self.num_scales or len(s_list) != self.num_scales or len(highpass_priors) != self.num_scales:
            raise ValueError("Scale count mismatch in BlurProbabilityHead")

        out_u = []
        tv_terms = []

        for block, d_feat_l, s_feat_l, h_feat_l in zip(self.blocks, d_list, s_list, highpass_priors):
            b, n, c_d, h, w = d_feat_l.shape
            _, _, c_s, _, _ = s_feat_l.shape
            _, _, c_h, _, _ = h_feat_l.shape

            d_flat = d_feat_l.view(b * n, c_d, h, w)
            s_flat = s_feat_l.view(b * n, c_s, h, w)
            h_flat = h_feat_l.view(b * n, c_h, h, w)

            u_flat = block(d_flat, s_flat, h_flat)
            u_l = u_flat.view(b, n, 1, h, w)
            u_l = self._apply_mask(u_l, mask)

            out_u.append(u_l)
            tv_terms.append(self.tv_regularization(u_l, mask))

        tv_blur = torch.stack(tv_terms).mean()

        return {
            "U": out_u,
            "tv_blur": tv_blur,
        }