from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from tqdm import tqdm

from utils.metrics import MEFSSIM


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


def _tensor_to_uint8_rgb(x: torch.Tensor) -> np.ndarray:
    x = x.detach().float().cpu()
    x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
    x = x.clamp(0, 1)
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
    x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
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
    src_ref: torch.Tensor,
    src_w: torch.Tensor,
    orig_sizes,
) -> None:
    h, w = orig_sizes[0]

    pred0 = pred[0, :, :h, :w]
    ref0 = src_ref[0, :, :h, :w]
    wmax0 = src_w[0, :, :, :h, :w].max(dim=0).values

    _save_rgb_tensor(pred0, epoch_dir / f"b{batch_idx:04d}_pred.png")
    _save_rgb_tensor(ref0, epoch_dir / f"b{batch_idx:04d}_src_ref.png")
    _save_gray_map(wmax0, epoch_dir / f"b{batch_idx:04d}_src_wmax.png")

    inputs0 = images[0, :, :, :h, :w].detach().cpu().float()
    inputs0 = torch.nan_to_num(inputs0, nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1)
    strip = torch.cat([inputs0[i] for i in range(inputs0.shape[0])], dim=2)
    _save_rgb_tensor(strip, epoch_dir / f"b{batch_idx:04d}_inputs.png")


def train_one_epoch_unsup(
    model,
    loader,
    optimizer,
    device,
    unsup_loss_fn,
    use_amp: bool = False,
    epoch: int = 1,
    preview_root: Optional[str | Path] = None,
    preview_num_batches: int = 1,
    grad_clip: float = 1.0,
):
    model.train()

    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda" and use_amp))
    mef_metric = MEFSSIM(data_range=1.0).to(device)

    running = {
        "loss_total": 0.0,
        "loss_mef": 0.0,
        "loss_grad": 0.0,
        "loss_color": 0.0,
        "loss_exp": 0.0,
        "loss_dark": 0.0,
        "loss_sat": 0.0,
        "loss_rgb": 0.0,
        "w_entropy": 0.0,
        "mef_ssim": 0.0,
    }

    epoch_dir = None
    if preview_root is not None:
        epoch_dir = Path(preview_root) / f"epoch_{epoch:03d}"
        epoch_dir.mkdir(parents=True, exist_ok=True)

    num_batches = 0
    num_saved_preview = 0
    num_skipped = 0
    pbar = tqdm(loader, desc="train-unsup", leave=False)

    for batch_idx, batch in enumerate(pbar, start=1):
        images = batch["images"].to(device)      # [B,N,3,H,W]
        mask = batch["mask"].to(device)          # [B,N]
        orig_sizes = batch["orig_sizes"]

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=(device.type == "cuda" and use_amp)):
            outputs = model(images, mask)
            pred = outputs["pred"]

        if not torch.isfinite(pred).all():
            print(f"[warn] epoch {epoch} batch {batch_idx}: pred has NaN/Inf, skip batch")
            num_skipped += 1
            continue

        pred_f32 = pred.float()
        images_f32 = images.float()

        loss_dict = unsup_loss_fn(
            pred=pred_f32,
            images=images_f32,
            mask=mask,
            outputs=outputs,
        )
        loss_total = loss_dict["loss_total"]

        if not torch.isfinite(loss_total):
            print(f"[warn] epoch {epoch} batch {batch_idx}: loss is NaN/Inf, skip batch")
            num_skipped += 1
            continue

        if use_amp and device.type == "cuda":
            scaler.scale(loss_total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

        pred_safe = torch.nan_to_num(pred_f32.detach(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1)
        images_safe = torch.nan_to_num(images_f32.detach(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1)

        try:
            mef_ssim_val = float(mef_metric(pred_safe, images_safe).detach().cpu().item())
        except Exception:
            mef_ssim_val = 0.0

        if "W" in outputs:
            W_pred = _upsample_5d(_pick_finest(outputs["W"]), images.shape[-2], images.shape[-1]).float()
            W_pred = torch.nan_to_num(W_pred, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(1e-8)
            W_pred = W_pred / (W_pred.sum(dim=1, keepdim=True) + 1e-8)
            w_entropy = (-(W_pred * W_pred.log()).sum(dim=1).mean()).detach()
        else:
            w_entropy = torch.tensor(0.0, device=device)

        if epoch_dir is not None and num_saved_preview < preview_num_batches:
            _save_preview_batch(
                epoch_dir=epoch_dir,
                batch_idx=batch_idx,
                images=images_safe,
                pred=pred_safe,
                src_ref=loss_dict["src_ref"].detach(),
                src_w=loss_dict["src_w"].detach(),
                orig_sizes=orig_sizes,
            )
            num_saved_preview += 1

        running["loss_total"] += loss_total.item()
        running["loss_mef"] += loss_dict["loss_mef"].item()
        running["loss_grad"] += loss_dict["loss_grad"].item()
        running["loss_color"] += loss_dict["loss_color"].item()
        running["loss_exp"] += loss_dict["loss_exp"].item()
        running["loss_dark"] += loss_dict["loss_dark"].item()
        running["loss_sat"] += loss_dict["loss_sat"].item()
        running["loss_rgb"] += loss_dict["loss_rgb"].item()
        running["w_entropy"] += w_entropy.item()
        running["mef_ssim"] += mef_ssim_val

        num_batches += 1

        pbar.set_postfix({
            "total": f"{loss_total.item():.4f}",
            "mef_loss": f"{loss_dict['loss_mef'].item():.4f}",
            "mef_ssim": f"{mef_ssim_val:.4f}",
            "color": f"{loss_dict['loss_color'].item():.4f}",
            "skip": num_skipped,
        })

    if num_batches == 0:
        raise RuntimeError("All batches became invalid (NaN/Inf). Training aborted.")

    for k in running:
        running[k] /= max(num_batches, 1)

    running["num_skipped"] = num_skipped

    return running