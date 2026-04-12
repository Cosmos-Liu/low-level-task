from __future__ import annotations

from typing import Dict

import torch
from tqdm import tqdm

from utils.metrics import ImageQualityMeter


def _crop_to_orig_size(x: torch.Tensor, orig_size):
    """
    x: [B, C, H, W]
    orig_size: list of (h, w), currently assume batch_size=1 for simplicity
    """
    if x.ndim != 4:
        raise ValueError(f"Expected [B,C,H,W], got {tuple(x.shape)}")
    b = x.shape[0]
    if b != len(orig_size):
        raise ValueError("orig_size length mismatch")

    cropped = []
    for i in range(b):
        h, w = orig_size[i]
        cropped.append(x[i:i+1, :, :h, :w])
    return cropped


def train_one_epoch(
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
):
    if weights is None:
        weights = {
            "rec": 1.0,
            "str": 1.0,
            "hf": 1.0,
            "exp": 0.0,
            "rel": 0.0,
        }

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
    }

    num_batches = 0

    pbar = tqdm(loader, desc="train", leave=False)
    for batch in pbar:
        images = batch["images"].to(device)
        mask = batch["mask"].to(device)
        target = batch["target"]
        if target is None:
            raise ValueError("Training requires target fused image, but batch['target'] is None.")
        target = target.to(device)
        orig_sizes = batch["orig_sizes"]

        optimizer.zero_grad()

        with torch.cuda.amp.autocast(enabled=(device.type == "cuda" and use_amp)):
            outputs = model(images, mask)
            pred = outputs["pred"]

            pred_list = _crop_to_orig_size(pred, orig_sizes)
            target_list = _crop_to_orig_size(target, orig_sizes)

            # batch_size=1 时最简单，后面再扩展 batch>1
            pred_crop = torch.cat(pred_list, dim=0)
            target_crop = torch.cat(target_list, dim=0)

            rec_dict = loss_rec_fn(pred_crop, target_crop)
            str_dict = loss_str_fn(pred_crop, target_crop)
            hf_dict = loss_hf_fn(pred_crop, target_crop)

            loss_total = (
                weights["rec"] * rec_dict["loss_rec"] +
                weights["str"] * str_dict["loss_str"] +
                weights["hf"] * hf_dict["loss_hf"]
            )

            exp_loss_value = torch.tensor(0.0, device=device)
            if loss_exp_fn is not None and weights.get("exp", 0.0) > 0:
                exp_dict = loss_exp_fn(pred_crop, target_crop)
                exp_loss_value = exp_dict["loss_exp"]
                loss_total = loss_total + weights["exp"] * exp_loss_value

            rel_loss_value = torch.tensor(0.0, device=device)
            if loss_reg_fn is not None and weights.get("rel", 0.0) > 0:
                reg_dict = loss_reg_fn(outputs)
                rel_loss_value = reg_dict["loss_rel"]
                loss_total = loss_total + weights["rel"] * rel_loss_value

        scaler.scale(loss_total).backward()
        scaler.step(optimizer)
        scaler.update()

        metric_meter.update(pred_crop.detach(), target_crop.detach())

        running["loss_total"] += loss_total.item()
        running["loss_rec"] += rec_dict["loss_rec"].item()
        running["loss_str"] += str_dict["loss_str"].item()
        running["loss_hf"] += hf_dict["loss_hf"].item()
        running["loss_exp"] += exp_loss_value.item()
        running["loss_rel"] += rel_loss_value.item()
        num_batches += 1

        pbar.set_postfix({
            "total": f"{loss_total.item():.4f}",
            "rec": f"{rec_dict['loss_rec'].item():.4f}",
            "str": f"{str_dict['loss_str'].item():.4f}",
            "hf": f"{hf_dict['loss_hf'].item():.4f}",
        })

    for k in running:
        running[k] /= max(num_batches, 1)

    metric_stats = metric_meter.compute()
    running["psnr"] = metric_stats["psnr"]
    running["ssim"] = metric_stats["ssim"]

    return running