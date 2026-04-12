# models/modules/nspd.py

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.backbones.restormer_blocks import LayerNorm2d


class DepthwisePointwiseBlock(nn.Module):
    """
    Depthwise conv + pointwise conv block.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        bias: bool = False,
        activation: bool = True,
        layer_norm_type: str = "WithBias",
        use_norm: bool = True,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2

        layers = [
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=kernel_size,
                stride=1,
                padding=padding,
                groups=in_channels,
                bias=bias,
            ),
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=bias,
            ),
        ]

        if use_norm:
            layers.append(LayerNorm2d(out_channels, layer_norm_type))
        if activation:
            layers.append(nn.GELU())

        self.body = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class StructureProjector(nn.Module):
    """
    Project detail residual into a normalized structure embedding space.
    """

    def __init__(
        self,
        in_channels: int,
        structure_dim: Optional[int] = None,
        bias: bool = False,
        layer_norm_type: str = "WithBias",
    ) -> None:
        super().__init__()
        if structure_dim is None:
            structure_dim = max(in_channels // 2, 16)

        self.structure_dim = structure_dim

        self.body = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1, bias=bias),
            nn.GELU(),
            DepthwisePointwiseBlock(
                in_channels=in_channels,
                out_channels=in_channels,
                kernel_size=3,
                bias=bias,
                activation=True,
                layer_norm_type=layer_norm_type,
                use_norm=True,
            ),
            nn.Conv2d(in_channels, structure_dim, kernel_size=1, stride=1, padding=0, bias=bias),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.body(x)
        s = F.normalize(s, p=2, dim=1, eps=1e-8)
        return s


class GainBranch(nn.Module):
    """
    Predict a gain / reliability modulation map in [0, 1].
    Output is 1-channel for clean broadcasting in later aggregation.
    """

    def __init__(self, in_channels: int, hidden_channels: Optional[int] = None, bias: bool = False) -> None:
        super().__init__()
        if hidden_channels is None:
            hidden_channels = max(in_channels // 4, 16)

        self.body = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=bias),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 1, kernel_size=1, bias=bias),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class NSPDUnit(nn.Module):
    """
    Neural Structural Patch Decomposition (NSPD)

    Input:
        x: [B, C, H, W]

    Output:
        dict with
            B: [B, C, H, W]   base / luminance feature
            D: [B, C, H, W]   detail residual
            S: [B, Cs, H, W]  normalized structure embedding
            G: [B, 1, H, W]   gain / modulation map
    """

    def __init__(
        self,
        in_channels: int,
        structure_dim: Optional[int] = None,
        bias: bool = False,
        layer_norm_type: str = "WithBias",
    ) -> None:
        super().__init__()

        # Base / luminance branch
        self.base_branch = nn.Sequential(
            DepthwisePointwiseBlock(
                in_channels=in_channels,
                out_channels=in_channels,
                kernel_size=5,
                bias=bias,
                activation=True,
                layer_norm_type=layer_norm_type,
                use_norm=True,
            ),
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=bias),
        )

        # Structure branch
        self.structure_branch = StructureProjector(
            in_channels=in_channels,
            structure_dim=structure_dim,
            bias=bias,
            layer_norm_type=layer_norm_type,
        )

        # Gain branch
        self.gain_branch = GainBranch(
            in_channels=in_channels,
            hidden_channels=max(in_channels // 4, 16),
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        if x.ndim != 4:
            raise ValueError(f"NSPDUnit expects [B, C, H, W], got {tuple(x.shape)}")

        # Base / luminance component
        b_feat = self.base_branch(x)                 # [B, C, H, W]

        # Detail residual
        d_feat = x - b_feat                          # [B, C, H, W]

        # Structure embedding
        s_feat = self.structure_branch(d_feat)       # [B, Cs, H, W]

        # Gain / reliability modulation
        g_feat = self.gain_branch(x)                 # [B, 1, H, W]

        return {
            "B": b_feat,
            "D": d_feat,
            "S": s_feat,
            "G": g_feat,
        }


if __name__ == "__main__":
    x = torch.randn(2, 48, 128, 128)
    unit = NSPDUnit(in_channels=48)
    out = unit(x)
    for k, v in out.items():
        print(k, tuple(v.shape))