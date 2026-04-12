from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from losses.exposure_loss import ExposureLoss
from utils.metrics import MEFSSIM


def _rgb_to_gray_5d(x: torch.Tensor) -> torch.Tensor:
    r = x[:, :, 0:1]
    g = x[:, :, 1:2]
    b = x[:, :, 2:3]
    return 0.299 * r + 0.587 * g + 0.114 * b


def _rgb_to_gray_4d(x: torch.Tensor) -> torch.Tensor:
    r = x[:, 0:1]
    g = x[:, 1:2]
    b = x[:, 2:3]
    return 0.299 * r + 0.587 * g + 0.114 * b


def _laplacian_abs_5d(x: torch.Tensor) -> torch.Tensor:
    kernel = torch.tensor(
        [[0, -1, 0],
         [-1, 4, -1],
         [0, -1, 0]],
        dtype=x.dtype,
        device=x.device,
    ).view(1, 1, 3, 3)

    b, n, c, h, w = x.shape
    x_ = x.view(b * n, c, h, w)
    y_ = F.conv2d(x_, kernel, padding=1)
    return y_.abs().view(b, n, c, h, w)


def _image_gradients_4d(x: torch.Tensor):
    gx = x[:, :, :, 1:] - x[:, :, :, :-1]
    gy = x[:, :, 1:, :] - x[:, :, :-1, :]
    return gx, gy


def _rgb_to_ycbcr(x: torch.Tensor) -> torch.Tensor:
    r = x[:, 0:1]
    g = x[:, 1:2]
    b = x[:, 2:3]

    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5
    return torch.cat([y, cb, cr], dim=1)


def _saturation_map(x: torch.Tensor) -> torch.Tensor:
    return x.std(dim=1, keepdim=True)


class Blur(nn.Module):
    def __init__(self, channels: int = 3, ksize: int = 15) -> None:
        super().__init__()
        self.channels = int(channels)
        self.ksize = int(ksize)

        if self.ksize < 1:
            raise ValueError(f"ksize must be >= 1, got {self.ksize}")
        if self.ksize % 2 == 0:
            self.ksize += 1

        kernel = torch.ones(1, 1, self.ksize, self.ksize, dtype=torch.float32)
        kernel = kernel / float(self.ksize * self.ksize)
        self.register_buffer("kernel", kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        kernel = self.kernel.to(dtype=x.dtype, device=x.device).repeat(c, 1, 1, 1)
        return F.conv2d(x, kernel, padding=self.ksize // 2, groups=c)


class UnsupervisedMEFLoss(nn.Module):
    """
    Unsupervised dynamic MEF loss.
    Focus:
      - keep structure
      - keep low-frequency color
      - explicitly prevent color collapse / desaturation
    """

    def __init__(
        self,
        lambda_mef: float = 0.35,
        lambda_grad: float = 0.35,
        lambda_color: float = 0.60,
        lambda_exp: float = 0.08,
        lambda_dark: float = 0.03,
        lambda_sat: float = 0.35,
        lambda_rgb: float = 0.25,
        source_tau: float = 0.15,
        blur_ksize: int = 15,
    ) -> None:
        super().__init__()
        self.lambda_mef = float(lambda_mef)
        self.lambda_grad = float(lambda_grad)
        self.lambda_color = float(lambda_color)
        self.lambda_exp = float(lambda_exp)
        self.lambda_dark = float(lambda_dark)
        self.lambda_sat = float(lambda_sat)
        self.lambda_rgb = float(lambda_rgb)
        self.source_tau = float(source_tau)
        self.blur_ksize = int(blur_ksize)

        self.blur = Blur(channels=3, ksize=self.blur_ksize)
        self.mef_ssim = MEFSSIM(data_range=1.0)
        self.exp_loss = ExposureLoss()

    def _make_source_weights(
        self,
        images: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        gray = _rgb_to_gray_5d(images)
        contrast = _laplacian_abs_5d(gray)

        exp_score = torch.exp(-((gray - 0.55) ** 2) / (2 * 0.18 * 0.18))
        saturation = images.std(dim=2, keepdim=True)

        dark_penalty = F.relu(0.30 - gray)
        bright_penalty = F.relu(gray - 0.92)

        score = (
            1.2 * contrast +
            1.8 * exp_score +
            0.5 * saturation -
            1.2 * dark_penalty -
            0.2 * bright_penalty
        )

        invalid = ~mask[:, :, None, None, None]
        score = score.masked_fill(invalid, -1e6)

        w = torch.softmax(score / self.source_tau, dim=1)
        valid = mask[:, :, None, None, None].float()
        w = w * valid
        w = w / (w.sum(dim=1, keepdim=True) + 1e-8)
        return w

    def forward(
        self,
        pred: torch.Tensor,
        images: torch.Tensor,
        mask: torch.Tensor,
        outputs: Dict | None = None,
    ) -> Dict[str, torch.Tensor]:
        pred = pred.clamp(0.0, 1.0)
        images = images.clamp(0.0, 1.0)

        src_w = self._make_source_weights(images, mask)
        src_ref = (src_w * images).sum(dim=1)

        # 1) MEF-SSIM
        loss_mef = 1.0 - self.mef_ssim(pred, images)

        # 2) gradient consistency
        pred_gray = _rgb_to_gray_4d(pred)
        src_ref_gray = _rgb_to_gray_4d(src_ref)

        pred_gx, pred_gy = _image_gradients_4d(pred_gray)
        ref_gx, ref_gy = _image_gradients_4d(src_ref_gray)

        loss_grad = F.l1_loss(pred_gx, ref_gx) + F.l1_loss(pred_gy, ref_gy)

        # 3) low-frequency color consistency
        pred_blur = self.blur(pred)
        ref_blur = self.blur(src_ref)

        # 3.1 direct RGB low-frequency consistency
        loss_rgb = F.l1_loss(pred_blur, ref_blur)

        # 3.2 chroma consistency in YCbCr
        pred_ycc = _rgb_to_ycbcr(pred_blur)
        ref_ycc = _rgb_to_ycbcr(ref_blur)
        loss_chroma = F.l1_loss(pred_ycc[:, 1:], ref_ycc[:, 1:])

        loss_color = 0.4 * loss_rgb + 0.6 * loss_chroma

        # 4) saturation preservation
        pred_sat = _saturation_map(pred)
        ref_sat = _saturation_map(src_ref)

        # 只惩罚“比参考更灰”
        loss_sat_under = F.relu(ref_sat - pred_sat).mean()

        # 再加一个最低彩度下界，防止整体塌成灰图
        loss_sat_floor = F.relu(0.08 - pred_sat).mean()

        loss_sat = 0.8 * loss_sat_under + 0.2 * loss_sat_floor

        # 5) exposure
        exp_dict = self.exp_loss(pred, src_ref)
        loss_exp = exp_dict["loss_exp"]

        # 6) avoid dark collapse
        pred_local = F.avg_pool2d(pred_gray, kernel_size=16, stride=16)
        ref_local = F.avg_pool2d(src_ref_gray, kernel_size=16, stride=16)
        loss_dark = F.relu(ref_local - pred_local).mean()

        loss_total = (
            self.lambda_mef * loss_mef +
            self.lambda_grad * loss_grad +
            self.lambda_color * loss_color +
            self.lambda_exp * loss_exp +
            self.lambda_dark * loss_dark +
            self.lambda_sat * loss_sat +
            self.lambda_rgb * loss_rgb
        )

        return {
            "loss_total": loss_total,
            "loss_mef": loss_mef,
            "loss_grad": loss_grad,
            "loss_color": loss_color,
            "loss_exp": loss_exp,
            "loss_dark": loss_dark,
            "loss_sat": loss_sat,
            "loss_rgb": loss_rgb,
            "src_ref": src_ref.detach(),
            "src_w": src_w.detach(),
        }