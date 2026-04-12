#/losses/highfreq_loss.py

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import kornia


class HighFrequencyLoss(nn.Module):
    """
    High-frequency fidelity loss using Laplacian responses.
    """

    def __init__(self, kernel_size: int = 3, l1_weight: float = 1.0) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.l1_weight = l1_weight
        self.l1 = nn.L1Loss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        pred_hf = kornia.filters.laplacian(pred, kernel_size=self.kernel_size, border_type="reflect", normalized=True)
        tgt_hf = kornia.filters.laplacian(target, kernel_size=self.kernel_size, border_type="reflect", normalized=True)

        loss_hf = self.l1(pred_hf, tgt_hf) * self.l1_weight

        return {
            "loss_hf": loss_hf,
        }