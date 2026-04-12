from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from tqdm import tqdm

from utils.metrics import ImageQualityMeter


def _crop_to_orig_size(x: torch.Tensor, orig_size):
    if x.ndim != 4:
        raise ValueError(f"Expected [B,C,H,W], got {tuple(x.shape)}")
    b = x.shape[0]
    if b != len(orig_size):
        raise ValueError("orig_size length mismatch")

    cropped = []
    for i in range(b):
        h, w = orig_size[i]
        cropped.append(x[i:i + 1, :, :h, :w])
    return cropped


def _pick_finest(x):
    if torch.is_tensor(x):
        return x
    if isinstance(x, (list, tuple)):
        areas = [t.shape[-2] * t.shape[-1] for t in x]
        idx = int(torch.tensor(areas).argmax().item())
        return x[idx]
    raise TypeError(type(x))


def _to_5d(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 5:
        return x
    if x.ndim == 4:
        return x.unsqueeze(2)
    raise ValueError(f"Expected 4D/5D tensor, got {tuple(x.shape)}")


def _upsample_5d(x: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    x = _to_5d(x)
    b, n, c, h, w = x.shape
    if (h, w) == (target_h, target_w):
        return x
    x_ = x.view(b * n, c, h, w)
    x_ = F.interpolate(x_, size=(target_h, target_w), mode="bilinear", align_corners=False)
    return x_.view(b, n, c, target_h, target_w)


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


def _tensor_to_uint8_rgb(x: torch.Tensor) -> np.ndarray:
    x = x.detach().float().cpu().clamp(0, 1)
    x = x.permute(1, 2, 0).numpy()
    x = (x * 255.0 + 0.5).astype(np.uint8)
    return x


def _save_rgb_tensor(x: torch.Tensor, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = _tensor_to_uint8_rgb(x)
    Image.fromarray(img).save(path)


def _normalize_map(x: torch.Tensor) -> torch.Tensor:
    x = x.detach().float().cpu()
    if x.ndim == 2:
        x = x.unsqueeze(0)
    if x.ndim == 3 and x.shape[0] != 1:
        x = x.mean(dim=0, keepdim=True)
    mn = x.min()
    mx = x.max()
    if (mx - mn) < 1e-8:
        return torch.zeros_like(x)
    return (x - mn) / (mx - mn + 1e-8)


def _save_gray_map(x: torch.Tensor, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = _normalize_map(x)
    arr = (x.squeeze(0).numpy() * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(arr, mode="L").save(path)


def _save_preview_batch(
    epoch_dir: Path,
    batch_idx: int,
    images: torch.Tensor,
    pred: torch.Tensor,
    pseudo_target: torch.Tensor,
    ghost_mask: torch.Tensor,
    w_pred: Optional[torch.Tensor],
    orig_sizes,
    target: Optional[torch.Tensor] = None,
) -> None:
    h, w = orig_sizes[0]

    pred0 = pred[0, :, :h, :w]
    pseudo0 = pseudo_target[0, :, :h, :w]
    ghost0 = ghost_mask[0, :, :h, :w]

    _save_rgb_tensor(pred0, epoch_dir / f"b{batch_idx:04d}_pred.png")
    _save_rgb_tensor(pseudo0, epoch_dir / f"b{batch_idx:04d}_pseudo.png")
    _save_gray_map(ghost0, epoch_dir / f"b{batch_idx:04d}_ghost.png")

    if target is not None:
        gt0 = target[0, :, :h, :w]
        _save_rgb_tensor(gt0, epoch_dir / f"b{batch_idx:04d}_gt.png")

    inputs0 = images[0, :, :, :h, :w].detach().cpu().clamp(0, 1)
    strip = torch.cat([inputs0[i] for i in range(inputs0.shape[0])], dim=2)
    _save_rgb_tensor(strip, epoch_dir / f"b{batch_idx:04d}_inputs.png")

    if w_pred is not None:
        wmax = w_pred[0, :, :, :h, :w].max(dim=0).values
        _save_gray_map(wmax, epoch_dir / f"b{batch_idx:04d}_wmax.png")


def _make_handcrafted_score(images: torch.Tensor):
    """
    images: [B,N,3,H,W]
    return:
      score: [B,N,1,H,W]
      motion_proxy: [B,N,1,H,W]
    """
    Y = _rgb_to_gray_5d(images)
    contrast = _laplacian_abs_5d(Y)

    exp_score = torch.exp(-((Y - 0.55) ** 2) / (2 * 0.18 * 0.18))
    saturation = images.std(dim=2, keepdim=True)

    median_img = images.median(dim=1, keepdim=True).values
    motion_proxy = (images - median_img).abs().mean(dim=2, keepdim=True)

    dark_penalty = F.relu(0.30 - Y)
    bright_penalty = F.relu(Y - 0.90)

    score = (
        1.2 * contrast +
        2.0 * exp_score +
        0.6 * saturation -
        0.6 * motion_proxy -
        1.5 * dark_penalty -
        0.3 * bright_penalty
    )
    return score, motion_proxy


def _normalize_weights(w: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = mask[:, :, None, None, None].float()
    w = w * valid
    w = w / (w.sum(dim=1, keepdim=True) + 1e-8)
    return w


def _build_pseudo_target(
    images: torch.Tensor,
    mask: torch.Tensor,
    outputs: Dict,
    epoch: int,
    warmup_epochs: int = 20,
    score_tau: float = 0.12,
    lambda_u: float = 0.5,
    lambda_m: float = 0.5,
    ghost_k: float = 4.0,
    ghost_thresh: float = 0.2,
):
    b, n, c, h, w = images.shape

    M = _upsample_5d(_pick_finest(outputs["M"]), h, w)
    U = _upsample_5d(_pick_finest(outputs["U"]), h, w)
    Q = _upsample_5d(_pick_finest(outputs["Q"]), h, w)

    score_hand, motion_proxy = _make_handcrafted_score(images)
    score_model = Q - lambda_u * U - lambda_m * M

    if warmup_epochs <= 0:
        eta = 0.0
    else:
        eta = max(0.0, 1.0 - float(epoch - 1) / float(warmup_epochs))

    score = eta * score_hand + (1.0 - eta) * score_model.detach()

    invalid_mask = ~mask[:, :, None, None, None]
    score = score.masked_fill(invalid_mask, -1e6)

    w_soft = torch.softmax(score / score_tau, dim=1)
    w_soft = _normalize_weights(w_soft, mask)

    idx = score.argmax(dim=1, keepdim=True)
    w_hard = torch.zeros_like(score).scatter_(1, idx, 1.0)
    w_hard = _normalize_weights(w_hard, mask)

    pseudo_soft = (w_soft * images).sum(dim=1)
    pseudo_hard = (w_hard * images).sum(dim=1)

    ghost_hand = torch.sigmoid(8.0 * (motion_proxy.max(dim=1).values - 0.06))
    ghost_model = torch.sigmoid(ghost_k * (M + U - Q - ghost_thresh))
    ghost_model = ghost_model.max(dim=1).values

    if epoch <= warmup_epochs:
        G = ghost_hand.detach()
    else:
        blend = min(1.0, max(0.0, float(epoch - warmup_epochs) / float(warmup_epochs)))
        G = ((1.0 - blend) * ghost_hand + blend * ghost_model).detach()

    G = G.clamp(0.0, 1.0)
    pseudo_target = ((1.0 - G) * pseudo_soft + G * pseudo_hard).detach()

    aux = {
        "M": M,
        "U": U,
        "Q": Q,
        "motion_proxy": motion_proxy.detach(),
        "w_soft": w_soft.detach(),
        "w_hard": w_hard.detach(),
        "ghost_mask": G,
        "ghost_hand": ghost_hand.detach(),
        "ghost_model": ghost_model.detach(),
    }
    return pseudo_target, aux


def train_one_epoch_selfsup(
    model,
    loader,
    optimizer,
    device,
    loss_rec_fn,
    loss_str_fn,
    loss_hf_fn,
    loss_exp_fn=None,
    loss_reg_fn=None,
    weights: Dict[str, float] | None = None,
    use_amp: bool = False,
    selfsup_cfg: Dict | None = None,
    epoch: int = 1,
    preview_root: Optional[str | Path] = None,
    preview_num_batches: int = 1,
):
    if weights is None:
        weights = {
            "rec": 1.0,
            "str": 1.0,
            "hf": 0.3,
            "exp": 0.12,
            "rel": 0.05,
        }

    if selfsup_cfg is None:
        selfsup_cfg = {}

    warmup_epochs = selfsup_cfg.get("warmup_epochs", 20)
    score_tau = selfsup_cfg.get("score_tau", 0.12)
    lambda_u = selfsup_cfg.get("lambda_u", 0.5)
    lambda_m = selfsup_cfg.get("lambda_m", 0.5)
    ghost_k = selfsup_cfg.get("ghost_k", 4.0)
    ghost_thresh = selfsup_cfg.get("ghost_thresh", 0.2)

    model.train()

    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda" and use_amp))
    metric_meter = ImageQualityMeter(device=device, data_range=1.0)
    metric_meter.reset()

    running = {
        "loss_total": 0.0,
        "loss_rec": 0.0,
        "loss_str": 0.0,
        "loss_hf": 0.0,
        "loss_exp": 0.0,
        "loss_rel": 0.0,
        "ghost_ratio": 0.0,
        "w_entropy": 0.0,
        "loss_exp_color": 0.0,
        "loss_exp_sat": 0.0,
        "mef_ssim": 0.0,
    }

    epoch_dir = None
    if preview_root is not None:
        epoch_dir = Path(preview_root) / f"epoch_{epoch:03d}"
        epoch_dir.mkdir(parents=True, exist_ok=True)

    num_batches = 0
    num_saved_preview = 0
    pbar = tqdm(loader, desc="train-selfsup", leave=False)

    for batch_idx, batch in enumerate(pbar, start=1):
        images = batch["images"].to(device)
        mask = batch["mask"].to(device)
        target = batch["target"]
        if target is not None:
            target = target.to(device)
        orig_sizes = batch["orig_sizes"]

        optimizer.zero_grad()

        with torch.cuda.amp.autocast(enabled=(device.type == "cuda" and use_amp)):
            outputs = model(images, mask)
            pred = outputs["pred"]

            pseudo_target, aux = _build_pseudo_target(
                images=images,
                mask=mask,
                outputs=outputs,
                epoch=epoch,
                warmup_epochs=warmup_epochs,
                score_tau=score_tau,
                lambda_u=lambda_u,
                lambda_m=lambda_m,
                ghost_k=ghost_k,
                ghost_thresh=ghost_thresh,
            )

            pred_list = _crop_to_orig_size(pred, orig_sizes)
            pseudo_list = _crop_to_orig_size(pseudo_target, orig_sizes)

            pred_crop = torch.cat(pred_list, dim=0)
            pseudo_crop = torch.cat(pseudo_list, dim=0)

            rec_dict = loss_rec_fn(pred_crop, pseudo_crop)
            str_dict = loss_str_fn(pred_crop, pseudo_crop)
            hf_dict = loss_hf_fn(pred_crop, pseudo_crop)

            # anti-dark-collapse loss
            input_gray = _rgb_to_gray_5d(images).mean(dim=1)
            pred_gray_full = _rgb_to_gray_4d(pred)

            input_gray_list = _crop_to_orig_size(input_gray, orig_sizes)
            pred_gray_list = _crop_to_orig_size(pred_gray_full, orig_sizes)

            input_gray_crop = torch.cat(input_gray_list, dim=0)
            pred_gray_crop = torch.cat(pred_gray_list, dim=0)

            loss_avoid_dark = F.relu(input_gray_crop - pred_gray_crop).mean()

            loss_total = (
                weights["rec"] * rec_dict["loss_rec"] +
                weights["str"] * str_dict["loss_str"] +
                weights["hf"] * hf_dict["loss_hf"] +
                0.08 * loss_avoid_dark
            )

            exp_loss_value = torch.tensor(0.0, device=device)
            exp_dict = {
                "loss_exp_color": torch.tensor(0.0, device=device),
                "loss_exp_sat": torch.tensor(0.0, device=device),
            }
            if loss_exp_fn is not None and weights.get("exp", 0.0) > 0:
                exp_dict = loss_exp_fn(pred_crop, pseudo_crop)
                exp_loss_value = exp_dict["loss_exp"]
                loss_total = loss_total + weights["exp"] * exp_loss_value

            rel_loss_value = torch.tensor(0.0, device=device)
            W_pred = None
            if "W" in outputs:
                W_pred = _upsample_5d(_pick_finest(outputs["W"]), images.shape[-2], images.shape[-1])
                W_pred = _normalize_weights(W_pred, mask)

                G = aux["ghost_mask"]
                w_soft = aux["w_soft"]
                w_hard = aux["w_hard"]

                W_max = W_pred.max(dim=1).values
                loss_excl = (G * (1.0 - W_max)).mean()

                loss_align_soft = ((1.0 - G) * (W_pred - w_soft).abs().sum(dim=1, keepdim=True)).mean()
                loss_align_hard = (G * (W_pred - w_hard).abs().sum(dim=1, keepdim=True)).mean()
                loss_align = loss_align_soft + loss_align_hard

                loss_alpha = torch.tensor(0.0, device=device)
                if "alpha" in outputs and torch.is_tensor(outputs["alpha"]):
                    alpha = outputs["alpha"].float()
                    if alpha.ndim == 2:
                        alpha_max = alpha.max(dim=1).values
                        loss_alpha = (1.0 - alpha_max).mean()

                rel_loss_value = loss_excl + 0.5 * loss_align + 0.1 * loss_alpha

            if loss_reg_fn is not None and weights.get("rel", 0.0) > 0:
                try:
                    outputs_for_reg = dict(outputs)
                    outputs_for_reg["ghost_mask"] = aux["ghost_mask"]
                    extra_reg = loss_reg_fn(outputs_for_reg)["loss_rel"]
                    rel_loss_value = rel_loss_value + extra_reg
                except Exception:
                    pass

            if weights.get("rel", 0.0) > 0:
                loss_total = loss_total + weights["rel"] * rel_loss_value

        scaler.scale(loss_total).backward()
        scaler.step(optimizer)
        scaler.update()

        # metrics
        if target is not None:
            target_list = _crop_to_orig_size(target, orig_sizes)
            target_crop = torch.cat(target_list, dim=0)
            metric_meter.update(
                pred_crop.detach(),
                target=target_crop.detach(),
            )

        metric_meter.update(
            pred.detach(),
            sources=images.detach(),
        )

        metric_stats_now = metric_meter.compute()

        ghost_ratio = aux["ghost_mask"].mean().detach()

        if W_pred is not None:
            W_safe = W_pred.clamp_min(1e-8)
            w_entropy = (-(W_safe * W_safe.log()).sum(dim=1).mean()).detach()
        else:
            w_entropy = torch.tensor(0.0, device=device)

        if epoch_dir is not None and num_saved_preview < preview_num_batches:
            _save_preview_batch(
                epoch_dir=epoch_dir,
                batch_idx=batch_idx,
                images=images.detach(),
                pred=pred.detach(),
                pseudo_target=pseudo_target.detach(),
                ghost_mask=aux["ghost_mask"].detach(),
                w_pred=W_pred.detach() if W_pred is not None else None,
                orig_sizes=orig_sizes,
                target=target.detach() if target is not None else None,
            )
            num_saved_preview += 1

        running["loss_total"] += loss_total.item()
        running["loss_rec"] += rec_dict["loss_rec"].item()
        running["loss_str"] += str_dict["loss_str"].item()
        running["loss_hf"] += hf_dict["loss_hf"].item()
        running["loss_exp"] += exp_loss_value.item()
        running["loss_rel"] += rel_loss_value.item()
        running["ghost_ratio"] += ghost_ratio.item()
        running["w_entropy"] += w_entropy.item()
        running["loss_exp_color"] += exp_dict["loss_exp_color"].item()
        running["loss_exp_sat"] += exp_dict["loss_exp_sat"].item()
        num_batches += 1

        pbar.set_postfix({
            "total": f"{loss_total.item():.4f}",
            "rec": f"{rec_dict['loss_rec'].item():.4f}",
            "str": f"{str_dict['loss_str'].item():.4f}",
            "hf": f"{hf_dict['loss_hf'].item():.4f}",
            "ghost": f"{ghost_ratio.item():.4f}",
        })

    for k in [
        "loss_total", "loss_rec", "loss_str", "loss_hf",
        "loss_exp", "loss_rel", "ghost_ratio", "w_entropy",
        "loss_exp_color", "loss_exp_sat"
    ]:
        running[k] /= max(num_batches, 1)

    metric_stats = metric_meter.compute()
    running["psnr"] = metric_stats["psnr"]
    running["ssim"] = metric_stats["ssim"]
    running["mef_ssim"] = metric_stats["mef_ssim"]

    return running