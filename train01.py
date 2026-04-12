from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader
import yaml

from datasets.mef_dataset import MEFDataset
from datasets.transforms import GroupTransform, TransformConfig
from datasets.collate_fn import mef_collate_fn

from models.brr_mef import BRRMEF

from losses.reconstruction_loss import ReconstructionLoss
from losses.structure_loss import StructureLoss
from losses.highfreq_loss import HighFrequencyLoss
from losses.exposure_loss import ExposureLoss
from losses.regularization_loss import RegularizationLoss

from trainers.train_one_epoch import train_one_epoch

try:
    import swanlab
except ImportError:
    swanlab = None


def load_config(path: str):
    with open(path, "r") as f:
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

    train_set = MEFDataset(
        inputs_root=cfg["data"]["inputs_root"],
        gt_root=cfg["data"]["gt_root"],
        transform=GroupTransform(tf_cfg),
        require_target=True,
    )

    train_loader = DataLoader(
        train_set,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        num_workers=cfg["train"].get("num_workers", 4),
        collate_fn=mef_collate_fn,
        pin_memory=(device.type == "cuda"),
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

    loss_rec_fn = ReconstructionLoss()
    loss_str_fn = StructureLoss()
    loss_hf_fn = HighFrequencyLoss()
    loss_exp_fn = ExposureLoss()
    loss_reg_fn = RegularizationLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["train"].get("lr", 2e-4),
        weight_decay=cfg["train"].get("weight_decay", 1e-4),
    )

    save_dir = Path(cfg["train"].get("save_dir", "outputs"))
    save_dir.mkdir(parents=True, exist_ok=True)

    num_epochs = cfg["train"]["epochs"]
    loss_weights = cfg["loss_weights"]

    for epoch in range(1, num_epochs + 1):
        stats = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            loss_rec_fn=loss_rec_fn,
            loss_str_fn=loss_str_fn,
            loss_hf_fn=loss_hf_fn,
            loss_exp_fn=loss_exp_fn,
            loss_reg_fn=loss_reg_fn,
            weights=loss_weights,
            use_amp=cfg["train"].get("use_amp", True),
        )

        print(
            f"[Epoch {epoch:03d}] "
            f"loss_total={stats['loss_total']:.4f} "
            f"loss_rec={stats['loss_rec']:.4f} "
            f"loss_str={stats['loss_str']:.4f} "
            f"loss_hf={stats['loss_hf']:.4f} "
            f"loss_exp={stats['loss_exp']:.4f} "
            f"loss_rel={stats['loss_rel']:.4f} "
            f"PSNR={stats['psnr']:.4f} "
            f"SSIM={stats['ssim']:.4f}"
        )

        if use_swanlab:
            swanlab.log({
                "epoch": epoch,
                "train/loss_total": stats["loss_total"],
                "train/loss_rec": stats["loss_rec"],
                "train/loss_str": stats["loss_str"],
                "train/loss_hf": stats["loss_hf"],
                "train/loss_exp": stats["loss_exp"],
                "train/loss_rel": stats["loss_rel"],
                "train/psnr": stats["psnr"],
                "train/ssim": stats["ssim"],
                "train/lr": optimizer.param_groups[0]["lr"],
            })

        ckpt_path = save_dir / f"epoch_{epoch:03d}.pth"
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "stats": stats,
                "config": cfg,
            },
            ckpt_path,
        )

    if swanlab_run is not None:
        swanlab.finish()


if __name__ == "__main__":
    main()