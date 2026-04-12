# models/backbones/shared_restormer_encoder.py

from __future__ import annotations

from typing import List, Dict

import torch
import torch.nn as nn

from .restormer_blocks import (
    OverlapPatchEmbed,
    TransformerBlock,
    Downsample,
)


class RestormerEncoder(nn.Module):
    """
    Encoder-only Restormer for a single image.
    Input : [B, C, H, W]
    Output: [f1, f2, f3, f4]
    """

    def __init__(
        self,
        inp_channels: int = 3,
        dim: int = 48,
        num_blocks: tuple[int, int, int, int] = (4, 6, 6, 8),
        heads: tuple[int, int, int, int] = (1, 2, 4, 8),
        ffn_expansion_factor: float = 2.66,
        bias: bool = False,
        layer_norm_type: str = "WithBias",
    ) -> None:
        super().__init__()

        self.patch_embed = OverlapPatchEmbed(inp_channels, dim, bias=bias)

        self.encoder_level1 = nn.Sequential(*[
            TransformerBlock(
                dim=dim,
                num_heads=heads[0],
                ffn_expansion_factor=ffn_expansion_factor,
                bias=bias,
                layer_norm_type=layer_norm_type,
            )
            for _ in range(num_blocks[0])
        ])

        self.down1_2 = Downsample(dim)
        self.encoder_level2 = nn.Sequential(*[
            TransformerBlock(
                dim=int(dim * 2**1),
                num_heads=heads[1],
                ffn_expansion_factor=ffn_expansion_factor,
                bias=bias,
                layer_norm_type=layer_norm_type,
            )
            for _ in range(num_blocks[1])
        ])

        self.down2_3 = Downsample(int(dim * 2**1))
        self.encoder_level3 = nn.Sequential(*[
            TransformerBlock(
                dim=int(dim * 2**2),
                num_heads=heads[2],
                ffn_expansion_factor=ffn_expansion_factor,
                bias=bias,
                layer_norm_type=layer_norm_type,
            )
            for _ in range(num_blocks[2])
        ])

        self.down3_4 = Downsample(int(dim * 2**2))
        self.encoder_level4 = nn.Sequential(*[
            TransformerBlock(
                dim=int(dim * 2**3),
                num_heads=heads[3],
                ffn_expansion_factor=ffn_expansion_factor,
                bias=bias,
                layer_norm_type=layer_norm_type,
            )
            for _ in range(num_blocks[3])
        ])

        self.out_channels = [
            dim,
            int(dim * 2**1),
            int(dim * 2**2),
            int(dim * 2**3),
        ]

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        x: [B, C, H, W]
        returns:
            f1: [B, C1, H,   W]
            f2: [B, C2, H/2, W/2]
            f3: [B, C3, H/4, W/4]
            f4: [B, C4, H/8, W/8]
        """
        f1 = self.patch_embed(x)
        f1 = self.encoder_level1(f1)

        f2 = self.down1_2(f1)
        f2 = self.encoder_level2(f2)

        f3 = self.down2_3(f2)
        f3 = self.encoder_level3(f3)

        f4 = self.down3_4(f3)
        f4 = self.encoder_level4(f4)

        return [f1, f2, f3, f4]


class SharedRestormerEncoder(nn.Module):
    """
    Shared encoder over variable-length exposure sets.

    Input:
        x: [B, N, C, H, W]
    Output:
        [F1, F2, F3, F4], each Fl: [B, N, C_l, H_l, W_l]
    """

    def __init__(
        self,
        inp_channels: int = 3,
        dim: int = 48,
        num_blocks: tuple[int, int, int, int] = (4, 6, 6, 8),
        heads: tuple[int, int, int, int] = (1, 2, 4, 8),
        ffn_expansion_factor: float = 2.66,
        bias: bool = False,
        layer_norm_type: str = "WithBias",
    ) -> None:
        super().__init__()

        self.encoder = RestormerEncoder(
            inp_channels=inp_channels,
            dim=dim,
            num_blocks=num_blocks,
            heads=heads,
            ffn_expansion_factor=ffn_expansion_factor,
            bias=bias,
            layer_norm_type=layer_norm_type,
        )
        self.out_channels = self.encoder.out_channels

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        x: [B, N, C, H, W]
        """
        if x.ndim != 5:
            raise ValueError(f"Expected x with shape [B, N, C, H, W], got {tuple(x.shape)}")

        b, n, c, h, w = x.shape

        # flatten exposure dimension
        x_flat = x.view(b * n, c, h, w)
        feats_flat = self.encoder(x_flat)

        feats = []
        for feat in feats_flat:
            _, c_l, h_l, w_l = feat.shape
            feat = feat.view(b, n, c_l, h_l, w_l)
            feats.append(feat)

        return feats


if __name__ == "__main__":
    model = SharedRestormerEncoder(
        inp_channels=3,
        dim=48,
        num_blocks=(2, 2, 3, 3),  # lighter debug config
        heads=(1, 2, 4, 8),
    )
    x = torch.randn(2, 5, 3, 128, 128)
    feats = model(x)
    for i, f in enumerate(feats, 1):
        print(f"Level {i}: {tuple(f.shape)}")