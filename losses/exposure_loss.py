#/losses/exposure_loss.py

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ExposureLoss(nn.Module):
    """
    Strong color-aware self-supervised exposure loss.

    Components:
      1) local luminance mean target
      2) under-exposure penalty
      3) over-exposure penalty
      4) stronger color constancy regularization
      5) stronger saturation preservation
      6) stronger pseudo-target color alignment
    """

    def __init__(
        self,
        weight: float = 1.0,
        patch_size: int = 16,
        target_mean: float = 0.58,
        under_exposure_thresh: float = 0.18,
        over_exposure_thresh: float = 0.92,
        lambda_mean: float = 1.2,
        lambda_under: float = 1.2,
        lambda_over: float = 0.5,
        lambda_color: float = 0.35,
        lambda_sat: float = 0.45,
        sat_target: float = 0.18,
        use_pseudo_color_align: bool = True,
        lambda_pseudo_color: float = 0.30,
        lambda_pseudo_sat: float = 0.25,
    ) -> None:
        super().__init__()
        self.weight = weight
        self.patch_size = patch_size
        self.target_mean = target_mean
        self.under_exposure_thresh = under_exposure_thresh
        self.over_exposure_thresh = over_exposure_thresh

        self.lambda_mean = lambda_mean
        self.lambda_under = lambda_under
        self.lambda_over = lambda_over
        self.lambda_color = lambda_color
        self.lambda_sat = lambda_sat

        self.sat_target = sat_target
        self.use_pseudo_color_align = use_pseudo_color_align
        self.lambda_pseudo_color = lambda_pseudo_color
        self.lambda_pseudo_sat = lambda_pseudo_sat

    @staticmethod
    def rgb_to_gray(x: torch.Tensor) -> torch.Tensor:
        # x: [B,3,H,W]
        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        return 0.299 * r + 0.587 * g + 0.114 * b

    @staticmethod
    def rgb_channel_means(x: torch.Tensor):
        r = x[:, 0:1].mean(dim=(2, 3), keepdim=True)
        g = x[:, 1:2].mean(dim=(2, 3), keepdim=True)
        b = x[:, 2:3].mean(dim=(2, 3), keepdim=True)
        return r, g, b

    @staticmethod
    def saturation_map(x: torch.Tensor) -> torch.Tensor:
        # x: [B,3,H,W]
        return x.std(dim=1, keepdim=True)

    @staticmethod
    def chroma_features(x: torch.Tensor):
        r = x[:, 0:1]
        g = x[:, 1:2]
        b = x[:, 2:3]
        c_rg = r - g
        c_yb = 0.5 * (r + g) - b
        return c_rg, c_yb

    def forward(
        self,
        pred: torch.Tensor,
        pseudo_target: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        pred: [B,3,H,W]
        pseudo_target: [B,3,H,W] or None
        """
        pred_gray = self.rgb_to_gray(pred)

        # 1) local exposure mean
        local_mean = F.avg_pool2d(
            pred_gray,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )
        target_map = torch.full_like(local_mean, self.target_mean)
        loss_mean = F.l1_loss(local_mean, target_map)

        # 2) under / over exposure penalty
        under_penalty = F.relu(self.under_exposure_thresh - pred_gray)
        loss_under = under_penalty.mean()

        over_penalty = F.relu(pred_gray - self.over_exposure_thresh)
        loss_over = over_penalty.mean()

        # 3) stronger color constancy
        mr, mg, mb = self.rgb_channel_means(pred)
        loss_color_mean = (
            (mr - mg).abs().mean() +
            (mr - mb).abs().mean() +
            (mg - mb).abs().mean()
        )

        c_rg, c_yb = self.chroma_features(pred)
        c_rg_pool = F.avg_pool2d(c_rg, kernel_size=self.patch_size, stride=self.patch_size)
        c_yb_pool = F.avg_pool2d(c_yb, kernel_size=self.patch_size, stride=self.patch_size)
        loss_color_chroma = c_rg_pool.abs().mean() + c_yb_pool.abs().mean()

        loss_color = 0.5 * loss_color_mean + 0.5 * loss_color_chroma

        # 4) stronger saturation preservation
        sat_map = self.saturation_map(pred)
        loss_sat_floor = F.relu(self.sat_target - sat_map).mean()
        sat_pool = F.avg_pool2d(sat_map, kernel_size=self.patch_size, stride=self.patch_size)
        loss_sat_local = F.relu((self.sat_target * 0.8) - sat_pool).mean()
        loss_sat = 0.6 * loss_sat_floor + 0.4 * loss_sat_local

        # 5) pseudo-target color alignment
        loss_pseudo_color = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
        loss_pseudo_sat = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)

        if self.use_pseudo_color_align and pseudo_target is not None:
            pr, pg, pb = self.rgb_channel_means(pred)
            tr, tg, tb = self.rgb_channel_means(pseudo_target)

            loss_pseudo_mean = (
                (pr - tr).abs().mean() +
                (pg - tg).abs().mean() +
                (pb - tb).abs().mean()
            )

            pred_rg, pred_yb = self.chroma_features(pred)
            tgt_rg, tgt_yb = self.chroma_features(pseudo_target)

            loss_pseudo_chroma = (
                F.l1_loss(
                    F.avg_pool2d(pred_rg, kernel_size=self.patch_size, stride=self.patch_size),
                    F.avg_pool2d(tgt_rg, kernel_size=self.patch_size, stride=self.patch_size),
                ) +
                F.l1_loss(
                    F.avg_pool2d(pred_yb, kernel_size=self.patch_size, stride=self.patch_size),
                    F.avg_pool2d(tgt_yb, kernel_size=self.patch_size, stride=self.patch_size),
                )
            )

            loss_pseudo_color = 0.5 * loss_pseudo_mean + 0.5 * loss_pseudo_chroma

            pred_sat = self.saturation_map(pred)
            tgt_sat = self.saturation_map(pseudo_target)
            loss_pseudo_sat = F.l1_loss(
                F.avg_pool2d(pred_sat, kernel_size=self.patch_size, stride=self.patch_size),
                F.avg_pool2d(tgt_sat, kernel_size=self.patch_size, stride=self.patch_size),
            )

        loss_exp = (
            self.lambda_mean * loss_mean +
            self.lambda_under * loss_under +
            self.lambda_over * loss_over +
            self.lambda_color * loss_color +
            self.lambda_sat * loss_sat +
            self.lambda_pseudo_color * loss_pseudo_color +
            self.lambda_pseudo_sat * loss_pseudo_sat
        ) * self.weight

        return {
            "loss_exp": loss_exp,
            "loss_exp_mean": loss_mean.detach(),
            "loss_exp_under": loss_under.detach(),
            "loss_exp_over": loss_over.detach(),
            "loss_exp_color": loss_color.detach(),
            "loss_exp_sat": loss_sat.detach(),
            "loss_exp_pseudo_color": loss_pseudo_color.detach(),
            "loss_exp_pseudo_sat": loss_pseudo_sat.detach(),
        }