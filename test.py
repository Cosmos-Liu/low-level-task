from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image
import yaml

from datasets.mef_dataset import MEFDataset
from datasets.transforms import GroupTransform, TransformConfig
from datasets.collate_fn import mef_collate_fn

from models.brr_mef import BRRMEF
from utils.metrics import ImageQualityMeter


def load_config(path: str):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_tensor_image(tensor: torch.Tensor, save_path: Path) -> None:
    ensure_dir(save_path.parent)
    save_image(tensor.clamp(0, 1), save_path)


def save_exposure_group(images: torch.Tensor, mask: torch.Tensor, save_dir: Path) -> None:
    ensure_dir(save_dir)
    n = images.shape[0]
    for i in range(n):
        if not bool(mask[i].item()):
            continue
        save_image(images[i].clamp(0, 1), save_dir / f"exposure_{i:03d}.png")


def build_model(cfg, device: torch.device) -> BRRMEF:
    model = BRRMEF(
        inp_channels=3,
        out_channels=3,
        dim=cfg["model"].get("dim", 48),
        num_blocks=tuple(cfg["model"].get("num_blocks", [2, 2, 3, 3])),
        heads=tuple(cfg["model"].get("heads", [1, 2, 4, 8])),
        reliability_alpha=cfg["model"].get("reliability_alpha", 1.0),
        reliability_beta=cfg["model"].get("reliability_beta", 1.0),
        reliability_gamma=cfg["model"].get("reliability_gamma", 1.0),
    ).to(device)
    return model


def load_checkpoint(model: torch.nn.Module, ckpt_path: str, device: torch.device) -> None:
    ckpt = torch.load(ckpt_path, map_location=device)

    if isinstance(ckpt, dict) and "model" in ckpt:
        state_dict = ckpt["model"]
    else:
        state_dict = ckpt

    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    print(f"Loaded checkpoint: {ckpt_path}")
    print(f"Missing keys: {len(missing)}")
    print(f"Unexpected keys: {len(unexpected)}")

    if len(missing) > 0:
        print("First few missing keys:", missing[:10])
    if len(unexpected) > 0:
        print("First few unexpected keys:", unexpected[:10])


@torch.no_grad()
def main():
    cfg = load_config("configs/test_brr_mef.yaml")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    if torch.cuda.is_available():
        print("Visible GPU count:", torch.cuda.device_count())
        print("Current GPU index:", torch.cuda.current_device())
        print("Current GPU name:", torch.cuda.get_device_name(torch.cuda.current_device()))

    img_size = cfg["data"].get("image_size", None)
    tf_cfg = TransformConfig(
        image_size=tuple(img_size) if img_size is not None else None,
        random_crop=False,
        hflip_prob=0.0,
        normalize=cfg["data"].get("normalize", False),
    )

    gt_root = cfg["data"].get("gt_root", None)
    has_gt = gt_root is not None and str(gt_root).strip() != ""

    test_set = MEFDataset(
        inputs_root=cfg["data"]["inputs_root"],
        gt_root=gt_root if has_gt else None,
        transform=GroupTransform(tf_cfg),
        require_target=has_gt,
    )

    test_loader = DataLoader(
        test_set,
        batch_size=1,
        shuffle=False,
        num_workers=cfg["test"].get("num_workers", 0),
        collate_fn=mef_collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(cfg, device)
    load_checkpoint(model, cfg["test"]["checkpoint"], device)
    model.eval()

    save_root = Path(cfg["test"].get("save_dir", "outputs/test_run"))
    ensure_dir(save_root)

    metric_meter = ImageQualityMeter(device=device, data_range=1.0) if has_gt else None
    if metric_meter is not None:
        metric_meter.reset()

    print(f"Test samples: {len(test_set)}")
    print(f"Has GT: {has_gt}")

    for idx, batch in enumerate(test_loader):
        images = batch["images"].to(device)
        mask = batch["mask"].to(device)
        target = batch["target"]
        if target is not None:
            target = target.to(device)

        sample_name = batch["names"][0]
        input_paths = batch["paths"][0]

        print("=" * 60)
        print("sample:", sample_name)
        print("input paths:", input_paths)

        outputs = model(images, mask)
        raw_pred = outputs["pred"]
        print(
            f"{sample_name} | raw pred min={raw_pred.min().item():.6f}, "
            f"max={raw_pred.max().item():.6f}, mean={raw_pred.mean().item():.6f}"
        )

        pred = raw_pred.clamp(0, 1)

        if "orig_sizes" in batch:
            orig_h, orig_w = batch["orig_sizes"][0]
            pred = pred[:, :, :orig_h, :orig_w]
            images = images[:, :, :, :orig_h, :orig_w]
            if target is not None:
                target = target[:, :, :orig_h, :orig_w]

        sample_dir = save_root / sample_name
        ensure_dir(sample_dir)

        pred_vis = raw_pred.detach().clone()
        pred_vis = pred_vis - pred_vis.min()
        pred_vis = pred_vis / (pred_vis.max() + 1e-8)
        if "orig_sizes" in batch:
            pred_vis = pred_vis[:, :, :orig_h, :orig_w]

        save_tensor_image(pred[0].cpu(), sample_dir / "pred.png")
        save_tensor_image(pred_vis[0].cpu(), sample_dir / "pred_vis.png")
        save_exposure_group(images[0].cpu(), mask[0].cpu(), sample_dir / "inputs")

        if target is not None:
            save_tensor_image(target[0].cpu(), sample_dir / "gt.png")

            diff = (pred - target).abs().mean().item()
            print(f"mean_abs_diff(pred, gt) = {diff:.8f}")

            metric_meter.update(pred, target)

            sample_meter = ImageQualityMeter(device=device, data_range=1.0)
            sample_meter.reset()
            sample_meter.update(pred, target)
            sample_stats = sample_meter.compute()

            with open(sample_dir / "metrics.txt", "w") as f:
                f.write(f"PSNR: {sample_stats['psnr']:.6f}\n")
                f.write(f"SSIM: {sample_stats['ssim']:.6f}\n")
                f.write(f"MeanAbsDiff: {diff:.8f}\n")

            print(
                f"[{idx+1:03d}/{len(test_loader):03d}] "
                f"{sample_name} | PSNR={sample_stats['psnr']:.4f} | SSIM={sample_stats['ssim']:.4f}"
            )
        else:
            print(f"[{idx+1:03d}/{len(test_loader):03d}] {sample_name} | saved pred only")

    if has_gt:
        total_stats = metric_meter.compute()
        print("=" * 60)
        print(f"Average PSNR: {total_stats['psnr']:.4f}")
        print(f"Average SSIM: {total_stats['ssim']:.4f}")

        with open(save_root / "summary_metrics.txt", "w") as f:
            f.write(f"Average PSNR: {total_stats['psnr']:.6f}\n")
            f.write(f"Average SSIM: {total_stats['ssim']:.6f}\n")


if __name__ == "__main__":
    main()