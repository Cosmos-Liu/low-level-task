from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure


def _gaussian_window(window_size: int, sigma: float, channels: int, device, dtype):
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / (g.sum() + 1e-12)
    w2d = torch.outer(g, g)
    w2d = w2d / (w2d.sum() + 1e-12)
    w = w2d.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1)
    return w


def _rgb_to_gray(x: torch.Tensor) -> torch.Tensor:
    # x: [B,3,H,W]
    r = x[:, 0:1]
    g = x[:, 1:2]
    b = x[:, 2:3]
    return 0.299 * r + 0.587 * g + 0.114 * b


class MEFSSIM(nn.Module):
    """
    Practical MEF-SSIM monitor for multi-exposure fusion.

    Inputs:
      fused:   [B,3,H,W]
      sources: [B,N,3,H,W]
    """

    def __init__(
        self,
        data_range: float = 1.0,
        window_size: int = 11,
        sigma: float = 1.5,
        exposure_sigma: float = 0.2,
        c1: Optional[float] = None,
        c2: Optional[float] = None,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.data_range = data_range
        self.window_size = window_size
        self.sigma = sigma
        self.exposure_sigma = exposure_sigma
        self.c1 = c1 if c1 is not None else (0.01 * data_range) ** 2
        self.c2 = c2 if c2 is not None else (0.03 * data_range) ** 2
        self.eps = eps

    def _filter(self, x: torch.Tensor) -> torch.Tensor:
        ch = x.shape[1]
        w = _gaussian_window(
            self.window_size, self.sigma, ch,
            device=x.device, dtype=x.dtype
        )
        return F.conv2d(x, w, padding=self.window_size // 2, groups=ch)

    def _local_stats(self, x: torch.Tensor):
        mu = self._filter(x)
        mu_sq = mu * mu
        sigma_sq = self._filter(x * x) - mu_sq
        sigma_sq = sigma_sq.clamp_min(0.0)
        sigma = torch.sqrt(sigma_sq + self.eps)
        return mu, sigma_sq, sigma

    def _ssim_map(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        mu_x = self._filter(x)
        mu_y = self._filter(y)

        mu_x_sq = mu_x * mu_x
        mu_y_sq = mu_y * mu_y
        mu_xy = mu_x * mu_y

        sigma_x_sq = self._filter(x * x) - mu_x_sq
        sigma_y_sq = self._filter(y * y) - mu_y_sq
        sigma_xy = self._filter(x * y) - mu_xy

        sigma_x_sq = sigma_x_sq.clamp_min(0.0)
        sigma_y_sq = sigma_y_sq.clamp_min(0.0)

        num = (2 * mu_xy + self.c1) * (2 * sigma_xy + self.c2)
        den = (mu_x_sq + mu_y_sq + self.c1) * (sigma_x_sq + sigma_y_sq + self.c2)

        return num / (den + self.eps)

    def forward(self, fused: torch.Tensor, sources: torch.Tensor) -> torch.Tensor:
        fused = fused.clamp(0.0, 1.0)
        sources = sources.clamp(0.0, 1.0)

        if fused.ndim != 4:
            raise ValueError(f"fused must be [B,3,H,W], got {tuple(fused.shape)}")
        if sources.ndim != 5:
            raise ValueError(f"sources must be [B,N,3,H,W], got {tuple(sources.shape)}")

        b, n, c, h, w = sources.shape

        fused_gray = _rgb_to_gray(fused)
        src_gray = _rgb_to_gray(sources.view(b * n, c, h, w))
        src_gray = src_gray.view(b, n, 1, h, w)

        src_gray_flat = src_gray.view(b * n, 1, h, w)
        mu_i, _, sigma_i = self._local_stats(src_gray_flat)

        well_exp = torch.exp(-((mu_i - 0.5) ** 2) / (2 * self.exposure_sigma ** 2))
        contrast = sigma_i

        weight = well_exp * (contrast + self.eps)
        weight = weight.view(b, n, 1, h, w)
        weight = weight / (weight.sum(dim=1, keepdim=True) + self.eps)

        fused_rep = fused_gray.unsqueeze(1).repeat(1, n, 1, 1, 1).view(b * n, 1, h, w)
        ssim_map = self._ssim_map(fused_rep, src_gray_flat)
        ssim_map = ssim_map.view(b, n, 1, h, w)

        mef_ssim_map = (weight * ssim_map).sum(dim=1)
        mef_ssim = mef_ssim_map.mean()
        return mef_ssim


class ImageQualityMeter:
    """
    Accumulator for:
      - PSNR
      - SSIM
      - MEF-SSIM

    Usage:
      meter.update(pred, target=gt)
      meter.update(pred, sources=images)
      meter.update(pred, target=gt, sources=images)
    """

    def __init__(self, device: torch.device, data_range: float = 1.0) -> None:
        self.device = device
        self.psnr = PeakSignalNoiseRatio(data_range=data_range).to(device)
        self.ssim = StructuralSimilarityIndexMeasure(data_range=data_range).to(device)

        self.mef_ssim_metric = MEFSSIM(data_range=data_range).to(device)
        self._mef_ssim_sum = 0.0
        self._mef_ssim_count = 0

    def reset(self) -> None:
        self.psnr.reset()
        self.ssim.reset()
        self._mef_ssim_sum = 0.0
        self._mef_ssim_count = 0

    def update(
        self,
        pred: torch.Tensor,
        target: Optional[torch.Tensor] = None,
        sources: Optional[torch.Tensor] = None,
    ) -> None:
        pred = pred.clamp(0.0, 1.0)

        if target is not None:
            target = target.clamp(0.0, 1.0)
            self.psnr.update(pred, target)
            self.ssim.update(pred, target)

        if sources is not None:
            sources = sources.clamp(0.0, 1.0)
            mef_ssim_val = self.mef_ssim_metric(pred, sources)
            self._mef_ssim_sum += float(mef_ssim_val.detach().cpu().item())
            self._mef_ssim_count += 1

    def compute(self) -> Dict[str, float]:
        out: Dict[str, float] = {}

        try:
            out["psnr"] = float(self.psnr.compute().item())
        except Exception:
            out["psnr"] = 0.0

        try:
            out["ssim"] = float(self.ssim.compute().item())
        except Exception:
            out["ssim"] = 0.0

        if self._mef_ssim_count > 0:
            out["mef_ssim"] = self._mef_ssim_sum / self._mef_ssim_count
        else:
            out["mef_ssim"] = 0.0

        return out