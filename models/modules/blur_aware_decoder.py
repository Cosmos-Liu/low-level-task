from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class BlurPool2d(nn.Module):
    """
    Lightweight blur pooling used for high-frequency residual extraction.
    """
    def __init__(self, channels: int) -> None:
        super().__init__()
        kernel = torch.tensor(
            [[1.0, 2.0, 1.0],
             [2.0, 4.0, 2.0],
             [1.0, 2.0, 1.0]],
            dtype=torch.float32,
        )
        kernel = kernel / kernel.sum()
        self.register_buffer("kernel", kernel[None, None, :, :].repeat(channels, 1, 1, 1))
        self.channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.kernel, padding=1, groups=self.channels)


class ScaleBlurAwareBlock(nn.Module):
    """
    One-scale blur-aware feature refinement block.

    Inputs:
        fused_feat : [B, C, H, W]
        fused_blur : [B, 1, H, W]

    Outputs:
        z_tilde    : [B, C, H, W]
        gate       : [B, 1, H, W]
    """

    def __init__(self, channels: int, bias: bool = False) -> None:
        super().__init__()

        self.small_branch = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=bias),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=bias),
        )

        self.large_branch = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, padding=0, bias=bias),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels, bias=bias),
            nn.Conv2d(channels, channels, kernel_size=1, padding=0, bias=bias),
        )

        self.gate_predictor = nn.Sequential(
            nn.Conv2d(1, max(channels // 4, 16), kernel_size=3, padding=1, bias=bias),
            nn.GELU(),
            nn.Conv2d(max(channels // 4, 16), 1, kernel_size=1, padding=0, bias=bias),
            nn.Sigmoid(),
        )

        self.blur_pool = BlurPool2d(channels)
        self.mu = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

    def forward(self, fused_feat: torch.Tensor, fused_blur: torch.Tensor) -> Dict[str, torch.Tensor]:
        z_small = self.small_branch(fused_feat)                     # [B, C, H, W]
        z_large = self.large_branch(fused_feat)                     # [B, C, H, W]

        gate = self.gate_predictor(fused_blur)                      # [B, 1, H, W]
        z = gate * z_small + (1.0 - gate) * z_large

        h = z - self.blur_pool(z)
        z_tilde = z + self.mu * h

        return {
            "z_small": z_small,
            "z_large": z_large,
            "gate": gate,
            "z": z,
            "h": h,
            "z_tilde": z_tilde,
        }


class TopDownFusionDecoder(nn.Module):
    """
    Simple top-down decoder over multi-scale blur-aware refined features.

    Inputs:
        z_tilde_list:
            level1 -> [B, C1, H,   W]
            level2 -> [B, C2, H/2, W/2]
            level3 -> [B, C3, H/4, W/4]
            level4 -> [B, C4, H/8, W/8]

    Output:
        pred: [B, 3, H, W]
    """

    def __init__(self, channels_list: List[int], out_channels: int = 3, bias: bool = False) -> None:
        super().__init__()
        assert len(channels_list) == 4, "Expected 4 scales"

        c1, c2, c3, c4 = channels_list

        self.proj4_to_3 = nn.Conv2d(c4, c3, kernel_size=1, bias=bias)
        self.proj3_to_2 = nn.Conv2d(c3, c2, kernel_size=1, bias=bias)
        self.proj2_to_1 = nn.Conv2d(c2, c1, kernel_size=1, bias=bias)

        self.refine3 = nn.Sequential(
            nn.Conv2d(c3, c3, kernel_size=3, padding=1, bias=bias),
            nn.GELU(),
            nn.Conv2d(c3, c3, kernel_size=3, padding=1, bias=bias),
        )
        self.refine2 = nn.Sequential(
            nn.Conv2d(c2, c2, kernel_size=3, padding=1, bias=bias),
            nn.GELU(),
            nn.Conv2d(c2, c2, kernel_size=3, padding=1, bias=bias),
        )
        self.refine1 = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, padding=1, bias=bias),
            nn.GELU(),
            nn.Conv2d(c1, c1, kernel_size=3, padding=1, bias=bias),
        )

        self.output_head = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, padding=1, bias=bias),
            nn.GELU(),
            nn.Conv2d(c1, out_channels, kernel_size=3, padding=1, bias=bias),
        )

    def forward(self, z_tilde_list: List[torch.Tensor]) -> torch.Tensor:
        z1, z2, z3, z4 = z_tilde_list  # shallow -> deep

        x = z4
        x = F.interpolate(x, size=z3.shape[-2:], mode="bilinear", align_corners=False)
        x = self.proj4_to_3(x)
        x = self.refine3(x + z3)

        x = F.interpolate(x, size=z2.shape[-2:], mode="bilinear", align_corners=False)
        x = self.proj3_to_2(x)
        x = self.refine2(x + z2)

        x = F.interpolate(x, size=z1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.proj2_to_1(x)
        x = self.refine1(x + z1)

        pred = self.output_head(x)
        return pred


class BlurAwareMultiScaleDecoder(nn.Module):
    """
    Full decoder:
      1) build reliability score S_i^l
      2) masked softmax over exposure dimension -> W_i^l
      3) fuse P_i^l and U_i^l
      4) blur-aware refinement at each scale
      5) top-down image reconstruction

    Inputs:
        ms_out["P"]     : list of [B, N, C_l, H_l, W_l]
        ms_out["R_ms"]  : list of [B, N, 1, H_l, W_l]
        blur_out["U"]   : list of [B, N, 1, H_l, W_l]
        quality_out["Q"]: list of [B, N, 1, H_l, W_l]
        mask            : [B, N]

    Outputs:
        {
            "pred": [B, 3, H, W],
            "W": list of [B, N, 1, H_l, W_l],
            "S": list of [B, N, 1, H_l, W_l],
            "F_fuse": list of [B, C_l, H_l, W_l],
            "U_fuse": list of [B, 1, H_l, W_l],
            "gate": list of [B, 1, H_l, W_l],
            "z_tilde": list of [B, C_l, H_l, W_l],
        }
    """

    def __init__(
        self,
        channels_list: List[int],
        alpha: float = 1.0,
        beta: float = 1.0,
        gamma: float = 1.0,
        out_channels: int = 3,
        bias: bool = False,
    ) -> None:
        super().__init__()

        self.num_scales = len(channels_list)
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        self.scale_blocks = nn.ModuleList([
            ScaleBlurAwareBlock(channels=c, bias=bias) for c in channels_list
        ])
        self.decoder = TopDownFusionDecoder(
            channels_list=channels_list,
            out_channels=out_channels,
            bias=bias,
        )

    @staticmethod
    def masked_softmax(scores: torch.Tensor, mask: torch.Tensor, dim: int = 1) -> torch.Tensor:
        """
        scores: [B, N, 1, H, W]
        mask:   [B, N]
        """
        if mask.dtype != torch.bool:
            mask = mask.bool()

        scores = scores.masked_fill(~mask[:, :, None, None, None], -1e9)
        weights = torch.softmax(scores, dim=dim)
        weights = weights * mask[:, :, None, None, None].float()
        weights = weights / (weights.sum(dim=dim, keepdim=True) + 1e-8)
        return weights

    def forward(
        self,
        ms_out: Dict[str, List[torch.Tensor]],
        blur_out: Dict[str, List[torch.Tensor] | torch.Tensor],
        quality_out: Dict[str, List[torch.Tensor]],
        mask: torch.Tensor,
    ) -> Dict[str, List[torch.Tensor] | torch.Tensor]:
        p_list = ms_out["P"]
        r_list = ms_out["R_ms"]
        u_list = blur_out["U"]
        q_list = quality_out["Q"]

        if not (len(p_list) == len(r_list) == len(u_list) == len(q_list) == self.num_scales):
            raise ValueError("Scale count mismatch in BlurAwareMultiScaleDecoder")

        out_w = []
        out_s = []
        out_f_fuse = []
        out_u_fuse = []
        out_gate = []
        out_z_tilde = []

        for block, p_l, r_l, u_l, q_l in zip(self.scale_blocks, p_list, r_list, u_list, q_list):
            s_l = self.alpha * r_l + self.beta * (1.0 - u_l) + self.gamma * q_l
            w_l = self.masked_softmax(s_l, mask, dim=1)

            f_fuse_l = (w_l * p_l).sum(dim=1)
            u_fuse_l = (w_l * u_l).sum(dim=1)

            refine_out = block(f_fuse_l, u_fuse_l)

            out_s.append(s_l)
            out_w.append(w_l)
            out_f_fuse.append(f_fuse_l)
            out_u_fuse.append(u_fuse_l)
            out_gate.append(refine_out["gate"])
            out_z_tilde.append(refine_out["z_tilde"])

        pred = self.decoder(out_z_tilde)

        return {
            "pred": pred,
            "W": out_w,
            "S": out_s,
            "F_fuse": out_f_fuse,
            "U_fuse": out_u_fuse,
            "gate": out_gate,
            "z_tilde": out_z_tilde,
        }


if __name__ == "__main__":
    ms_out = {
        "P": [
            torch.randn(2, 5, 48, 128, 128),
            torch.randn(2, 5, 96, 64, 64),
            torch.randn(2, 5, 192, 32, 32),
            torch.randn(2, 5, 384, 16, 16),
        ],
        "R_ms": [
            torch.rand(2, 5, 1, 128, 128),
            torch.rand(2, 5, 1, 64, 64),
            torch.rand(2, 5, 1, 32, 32),
            torch.rand(2, 5, 1, 16, 16),
        ],
    }
    blur_out = {
        "U": [
            torch.rand(2, 5, 1, 128, 128),
            torch.rand(2, 5, 1, 64, 64),
            torch.rand(2, 5, 1, 32, 32),
            torch.rand(2, 5, 1, 16, 16),
        ]
    }
    quality_out = {
        "Q": [
            torch.rand(2, 5, 1, 128, 128),
            torch.rand(2, 5, 1, 64, 64),
            torch.rand(2, 5, 1, 32, 32),
            torch.rand(2, 5, 1, 16, 16),
        ]
    }
    mask = torch.tensor([
        [1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1],
    ], dtype=torch.bool)

    decoder = BlurAwareMultiScaleDecoder(channels_list=[48, 96, 192, 384])
    out = decoder(ms_out, blur_out, quality_out, mask)
    print("pred:", out["pred"].shape)
    print("W level1:", out["W"][0].shape)
    print("F_fuse level4:", out["F_fuse"][3].shape)