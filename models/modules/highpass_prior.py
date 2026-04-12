from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import kornia


class HighPassPrior(nn.Module):
    """
    Image-domain high-pass prior for BRR-MEF.

    Input:
        x: [B, C, H, W]

    Output:
        y: [B, C, H, W]

    Modes:
        - laplacian: recommended for the first version
        - sobel: optional edge-magnitude alternative
    """

    def __init__(
        self,
        mode: str = "laplacian",
        kernel_size: int = 3,
        normalized: bool = True,
        border_type: str = "reflect",
    ) -> None:
        super().__init__()
        if mode not in {"laplacian", "sobel"}:
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode
        self.kernel_size = kernel_size
        self.normalized = normalized
        self.border_type = border_type

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected x with shape [B, C, H, W], got {tuple(x.shape)}")

        if self.mode == "laplacian":
            y = kornia.filters.laplacian(
                x,
                kernel_size=self.kernel_size,
                border_type=self.border_type,
                normalized=self.normalized,
            )
        else:
            y = kornia.filters.sobel(x, normalized=self.normalized)

        return y


class MultiScaleHighPassPrior(nn.Module):
    """
    Build multi-scale high-pass priors for all exposure images.

    Input:
        images: [B, N, 3, H, W]
        target_sizes: list of (H_l, W_l)

    Output:
        priors: list of tensors
                each prior_l: [B, N, 3, H_l, W_l]
    """

    def __init__(
        self,
        mode: str = "laplacian",
        kernel_size: int = 3,
        normalized: bool = True,
        border_type: str = "reflect",
    ) -> None:
        super().__init__()
        self.highpass = HighPassPrior(
            mode=mode,
            kernel_size=kernel_size,
            normalized=normalized,
            border_type=border_type,
        )

    def forward(self, images: torch.Tensor, target_sizes: List[Tuple[int, int]]) -> List[torch.Tensor]:
        if images.ndim != 5:
            raise ValueError(f"Expected images with shape [B, N, C, H, W], got {tuple(images.shape)}")

        b, n, c, h, w = images.shape
        flat = images.view(b * n, c, h, w)   # [B*N, 3, H, W]
        hp = self.highpass(flat)              # [B*N, 3, H, W]

        priors = []
        for (h_l, w_l) in target_sizes:
            hp_l = F.interpolate(hp, size=(h_l, w_l), mode="bilinear", align_corners=False)
            hp_l = hp_l.view(b, n, c, h_l, w_l)   # [B, N, 3, H_l, W_l]
            priors.append(hp_l)

        return priors


if __name__ == "__main__":
    x = torch.randn(2, 5, 3, 128, 128)
    module = MultiScaleHighPassPrior(mode="laplacian", kernel_size=3)
    out = module(x, target_sizes=[(128, 128), (64, 64), (32, 32), (16, 16)])
    for i, t in enumerate(out, 1):
        print(f"level {i}: {tuple(t.shape)}")