#losses/structure_loss.py

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import kornia


class StructureLoss(nn.Module):
    """
    Structure-preserving loss.
    Uses SSIM loss + gradient consistency.
    """

    def __init__(self, ssim_weight: float = 1.0, grad_weight: float = 1.0, window_size: int = 11) -> None:
        super().__init__()
        self.ssim_weight = ssim_weight
        self.grad_weight = grad_weight
        self.window_size = window_size
        self.l1 = nn.L1Loss()

    def image_gradients(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gx = x[:, :, :, 1:] - x[:, :, :, :-1]
        gy = x[:, :, 1:, :] - x[:, :, :-1, :]
        return gx, gy

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        # kornia returns [B] or scalar depending on version; normalize to scalar
        loss_ssim = kornia.losses.ssim_loss(pred, target, window_size=self.window_size, reduction="mean")

        pred_gx, pred_gy = self.image_gradients(pred)
        tgt_gx, tgt_gy = self.image_gradients(target)
        loss_grad = self.l1(pred_gx, tgt_gx) + self.l1(pred_gy, tgt_gy)

        total = self.ssim_weight * loss_ssim + self.grad_weight * loss_grad

        return {
            "loss_ssim": loss_ssim,
            "loss_grad_struct": loss_grad,
            "loss_str": total,
        }