from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from torchvision.utils import save_image


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def minmax_norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    x: [H, W] or [1, H, W] or [C, H, W]
    """
    x_min = x.min()
    x_max = x.max()
    return (x - x_min) / (x_max - x_min + eps)


def save_gray_map(x: torch.Tensor, save_path: str | Path) -> None:
    """
    Save a single-channel map as image.

    Accepted shapes:
        [H, W]
        [1, H, W]
    """
    save_path = Path(save_path)
    ensure_dir(save_path.parent)

    if x.ndim == 2:
        x = x.unsqueeze(0)
    elif x.ndim == 3 and x.shape[0] == 1:
        pass
    else:
        raise ValueError(f"save_gray_map expects [H,W] or [1,H,W], got {tuple(x.shape)}")

    x = minmax_norm(x).clamp(0, 1)
    save_image(x, save_path)


def save_feature_map_mean(x: torch.Tensor, save_path: str | Path) -> None:
    """
    Save channel-mean feature map.

    Accepted shapes:
        [C, H, W]
    """
    save_path = Path(save_path)
    ensure_dir(save_path.parent)

    if x.ndim != 3:
        raise ValueError(f"save_feature_map_mean expects [C,H,W], got {tuple(x.shape)}")

    feat = x.mean(dim=0, keepdim=True)   # [1,H,W]
    feat = minmax_norm(feat).clamp(0, 1)
    save_image(feat, save_path)


def save_exposure_weights(
    w: torch.Tensor,
    save_dir: str | Path,
    prefix: str = "weight",
) -> None:
    """
    Save exposure-wise weight maps.

    w: [N, 1, H, W] or [N, H, W]
    """
    save_dir = ensure_dir(save_dir)

    if w.ndim == 4 and w.shape[1] == 1:
        pass
    elif w.ndim == 3:
        w = w.unsqueeze(1)
    else:
        raise ValueError(f"save_exposure_weights expects [N,1,H,W] or [N,H,W], got {tuple(w.shape)}")

    for i in range(w.shape[0]):
        wi = minmax_norm(w[i]).clamp(0, 1)
        save_image(wi, save_dir / f"{prefix}_{i:03d}.png")


def save_reliability_bundle(
    sample_dir: str | Path,
    r_ms: Optional[torch.Tensor] = None,
    u: Optional[torch.Tensor] = None,
    q: Optional[torch.Tensor] = None,
    w: Optional[torch.Tensor] = None,
) -> None:
    """
    Convenience function for saving one sample's reliability maps.

    r_ms/u/q:
        [N, 1, H, W] or [N, H, W]
    w:
        [N, 1, H, W] or [N, H, W]
    """
    sample_dir = ensure_dir(sample_dir)

    if r_ms is not None:
        save_exposure_weights(r_ms, sample_dir / "R_ms", prefix="rms")
    if u is not None:
        save_exposure_weights(u, sample_dir / "U", prefix="blur")
    if q is not None:
        save_exposure_weights(q, sample_dir / "Q", prefix="quality")
    if w is not None:
        save_exposure_weights(w, sample_dir / "W", prefix="weight")