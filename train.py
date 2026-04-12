#train.py

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader
import yaml

from datasets.mef_dataset import MEFDataset
from datasets.transforms import GroupTransform, TransformConfig
from datasets.collate_fn import mef_collate_fn

from models.brr_mef import BRRMEF

from losses.unsupervised_mef_loss import UnsupervisedMEFLoss
from trainers.train_one_epoch_unsup import train_one_epoch_unsup
from utils.checkpoint import save_checkpoint

try:
    import swanlab
except ImportError:
    swanlab = None


def load_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    cfg = load_config("configs/train_brr_mef.yaml")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Using device:", device)
    if torch.cuda.is_available():
        print("Visible GPU count:", torch.cuda.device_count())
        print("Current GPU index:", torch.cuda.current_device())
        print("Current GPU name:", torch.cuda.get_device_name(torch.cuda.current_device()))

    use_swanlab = cfg.get("swanlab", {}).get("enable", False)
    swanlab_run = None
    if use_swanlab:
        if swanlab is None:
            raise ImportError("swanlab is not installed. Please install it first.")
        swanlab_run = swanlab.init(
            project=cfg["swanlab"].get("project", "brr-mef"),
            experiment_name=cfg["swanlab"].get("run_name", None),
            description=cfg["swanlab"].get("description", ""),
            config=cfg,
            logdir=cfg["swanlab"].get("logdir", "swanlog"),
        )

    img_size = cfg["data"].get("image_size", None)
    tf_cfg = TransformConfig(
        image_size=tuple(img_size) if img_size is not None else None,
        random_crop=cfg["data"].get("random_crop", False),
        hflip_prob=cfg["data"].get("hflip_prob", 0.0),
        normalize=cfg["data"].get("normalize", False),
    )

    # 完全无 GT 训练：require_target=False，gt_root 可以是 null
    train_set = MEFDataset(
        inputs_root=cfg["data"]["inputs_root"],
        gt_root=cfg["data"].get("gt_root", None),
        transform=GroupTransform(tf_cfg),
        require_target=False,
    )

    num_workers = cfg["train"].get("num_workers", 0)

    train_loader = DataLoader(
    train_set,
    batch_size=cfg["train"]["batch_size"],
    shuffle=True,
    num_workers=num_workers,
    collate_fn=mef_collate_fn,
    pin_memory=False,
    drop_last=False,
    persistent_workers=False,
)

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

    unsup_loss_fn = UnsupervisedMEFLoss(
        lambda_mef=cfg["unsup_loss"].get("lambda_mef", 0.35),
        lambda_grad=cfg["unsup_loss"].get("lambda_grad", 0.35),
        lambda_color=cfg["unsup_loss"].get("lambda_color", 0.60),
        lambda_exp=cfg["unsup_loss"].get("lambda_exp", 0.08),
        lambda_dark=cfg["unsup_loss"].get("lambda_dark", 0.03),
        lambda_sat=cfg["unsup_loss"].get("lambda_sat", 0.35),
        lambda_rgb=cfg["unsup_loss"].get("lambda_rgb", 0.25),
        source_tau=cfg["unsup_loss"].get("source_tau", 0.15),
        blur_ksize=cfg["unsup_loss"].get("blur_ksize", 15),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["train"].get("lr", 5e-5),
        weight_decay=cfg["train"].get("weight_decay", 1e-4),
    )

    save_dir = Path(cfg["train"].get("save_dir", "outputs"))
    save_dir.mkdir(parents=True, exist_ok=True)

    preview_root = save_dir / "train_vis"
    preview_root.mkdir(parents=True, exist_ok=True)

    num_epochs = cfg["train"]["epochs"]

    best_mef_ssim = -1.0
    best_epoch = -1

    for epoch in range(1, num_epochs + 1):
        stats = train_one_epoch_unsup(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            unsup_loss_fn=unsup_loss_fn,
            use_amp=cfg["train"].get("use_amp", False),
            epoch=epoch,
            preview_root=preview_root,
            preview_num_batches=1,
            grad_clip=cfg["train"].get("grad_clip", 1.0),
        )

        print(
            f"[Epoch {epoch:03d}] "
            f"loss_total={stats['loss_total']:.4f} "
            f"loss_mef={stats['loss_mef']:.4f} "
            f"loss_grad={stats['loss_grad']:.4f} "
            f"loss_color={stats['loss_color']:.4f} "
            f"loss_rgb={stats['loss_rgb']:.4f} "
            f"loss_sat={stats['loss_sat']:.4f} "
            f"loss_exp={stats['loss_exp']:.4f} "
            f"loss_dark={stats['loss_dark']:.4f} "
            f"w_entropy={stats['w_entropy']:.4f} "
            f"MEF-SSIM={stats['mef_ssim']:.4f} "
            f"skipped={stats['num_skipped']}"
        )

        if stats["mef_ssim"] > best_mef_ssim:
            best_mef_ssim = stats["mef_ssim"]
            best_epoch = epoch

        print(f"[Best so far] epoch={best_epoch:03d}, MEF-SSIM={best_mef_ssim:.4f}")

        if use_swanlab:
            swanlab.log({
                "epoch": epoch,
                "train/loss_total": stats["loss_total"],
                "train/loss_mef": stats["loss_mef"],
                "train/loss_grad": stats["loss_grad"],
                "train/loss_color": stats["loss_color"],
                "train/loss_rgb": stats["loss_rgb"],
                "train/loss_sat": stats["loss_sat"],
                "train/loss_exp": stats["loss_exp"],
                "train/loss_dark": stats["loss_dark"],
                "train/w_entropy": stats["w_entropy"],
                "train/mef_ssim": stats["mef_ssim"],
                "train/num_skipped": stats["num_skipped"],
                "train/lr": optimizer.param_groups[0]["lr"],
                "train/best_mef_ssim": best_mef_ssim,
            })

        ckpt_path = save_dir / f"epoch_{epoch:03d}.pth"
        save_checkpoint(
            save_path=ckpt_path,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            stats=stats,
            extra={
                "config": cfg,
                "training_mode": "unsupervised_dynamic_mef_no_gt",
            },
        )

    if swanlab_run is not None:
        swanlab.finish()


if __name__ == "__main__":
    main()