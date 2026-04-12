#losses/regularization_loss.py


from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class RegularizationLoss(nn.Module):
    """
    Self-supervised regularization for dynamic MEF:
      - static-region smoothness on W
      - include model-provided tv_blur

    If ghost_mask is not provided:
      - fallback to global TV smoothness on W
    """

    def __init__(
        self,
        w_smooth_weight: float = 1.0,
        blur_tv_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.w_smooth_weight = w_smooth_weight
        self.blur_tv_weight = blur_tv_weight

    @staticmethod
    def _to_list(x):
        if isinstance(x, (list, tuple)):
            return list(x)
        return [x]

    @staticmethod
    def _upsample_mask(mask: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """
        mask:
          [B,1,H,W] or [B,H,W]
        return:
          [B,1,H,W]
        """
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        if mask.ndim != 4:
            raise ValueError(f"ghost_mask must be 3D/4D, got {tuple(mask.shape)}")
        if mask.shape[-2:] == (h, w):
            return mask
        return F.interpolate(mask, size=(h, w), mode="bilinear", align_corners=False)

    @staticmethod
    def tv_map(x: torch.Tensor) -> torch.Tensor:
        dx = x[..., :, 1:] - x[..., :, :-1]
        dy = x[..., 1:, :] - x[..., :-1, :]
        return dx.abs().mean() + dy.abs().mean()

    @staticmethod
    def weighted_tv_map(x: torch.Tensor, weight_2d: torch.Tensor) -> torch.Tensor:
        """
        x:
          [B,N,1,H,W] or [B,C,H,W]
        weight_2d:
          [B,1,H,W], larger means stronger regularization
        """
        if x.ndim == 5:
            # [B,N,1,H,W]
            w = weight_2d.unsqueeze(1)  # [B,1,1,H,W]
        elif x.ndim == 4:
            # [B,C,H,W]
            w = weight_2d
        else:
            raise ValueError(f"Unsupported x ndim={x.ndim}")

        dx = x[..., :, 1:] - x[..., :, :-1]
        dy = x[..., 1:, :] - x[..., :-1, :]

        wx = w[..., :, 1:] * w[..., :, :-1]
        wy = w[..., 1:, :] * w[..., :-1, :]

        loss_x = (dx.abs() * wx).sum() / (wx.sum() + 1e-8)
        loss_y = (dy.abs() * wy).sum() / (wy.sum() + 1e-8)
        return loss_x + loss_y

    def forward(self, outputs: Dict) -> Dict[str, torch.Tensor]:
        if "W" not in outputs:
            zero = torch.tensor(0.0, device=next(iter(outputs.values())).device if len(outputs) > 0 else "cpu")
            return {
                "loss_w_smooth": zero,
                "loss_tv_blur": zero,
                "loss_rel": zero,
            }

        w_list: List[torch.Tensor] = self._to_list(outputs["W"])
        tv_blur: torch.Tensor = outputs["tv_blur"]

        ghost_mask = outputs.get("ghost_mask", None)

        if ghost_mask is None:
            loss_w_smooth = torch.stack([self.tv_map(w) for w in w_list]).mean()
        else:
            static_losses = []
            for w in w_list:
                h, ww = w.shape[-2], w.shape[-1]
                g = self._upsample_mask(ghost_mask, h, ww)  # [B,1,h,w]
                static_mask = (1.0 - g).clamp(0.0, 1.0)
                static_losses.append(self.weighted_tv_map(w, static_mask))
            loss_w_smooth = torch.stack(static_losses).mean()

        loss_rel = self.w_smooth_weight * loss_w_smooth + self.blur_tv_weight * tv_blur

        return {
            "loss_w_smooth": loss_w_smooth,
            "loss_tv_blur": tv_blur,
            "loss_rel": loss_rel,
        }