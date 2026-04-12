#losses/reconstruction_loss.py

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


class CharbonnierLoss(nn.Module):
    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        loss = torch.sqrt(diff * diff + self.eps * self.eps).mean()
        return loss


class ReconstructionLoss(nn.Module):
    """
    Reconstruction loss for fused output.
    Uses Charbonnier + L1.
    """

    def __init__(self, charbonnier_weight: float = 1.0, l1_weight: float = 1.0) -> None:
        super().__init__()
        self.charbonnier = CharbonnierLoss()
        self.l1 = nn.L1Loss()
        self.charbonnier_weight = charbonnier_weight
        self.l1_weight = l1_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        loss_char = self.charbonnier(pred, target)
        loss_l1 = self.l1(pred, target)
        total = self.charbonnier_weight * loss_char + self.l1_weight * loss_l1

        return {
            "loss_rec_charbonnier": loss_char,
            "loss_rec_l1": loss_l1,
            "loss_rec": total,
        }