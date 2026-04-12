from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    # 兼容 DataParallel / DDP
    return model.module if hasattr(model, "module") else model


def _strip_module_prefix(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    clean = {}
    for k, v in state_dict.items():
        nk = k[7:] if k.startswith("module.") else k
        clean[nk] = v
    return clean


def save_checkpoint(
    save_path: str | Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: Optional[int] = None,
    stats: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    save_path = Path(save_path)
    ensure_dir(save_path.parent)

    raw_model = _unwrap_model(model)

    model_cfg = None
    if hasattr(raw_model, "get_config") and callable(raw_model.get_config):
        model_cfg = raw_model.get_config()
    elif hasattr(raw_model, "cfg"):
        model_cfg = raw_model.cfg

    payload = {
        "model": model.state_dict(),  # 这里保持原样，兼容你当前训练保存方式
        "model_class": raw_model.__class__.__name__,
        "model_module": raw_model.__class__.__module__,
    }

    if model_cfg is not None:
        payload["model_cfg"] = model_cfg
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if epoch is not None:
        payload["epoch"] = epoch
    if stats is not None:
        payload["stats"] = stats
    if extra is not None:
        payload["extra"] = extra

    torch.save(payload, save_path)


def load_checkpoint(
    ckpt_path: str | Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str | torch.device = "cpu",
    strict: bool = False,
) -> Dict[str, Any]:
    ckpt_path = Path(ckpt_path)
    checkpoint = torch.load(ckpt_path, map_location=device)

    if isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
    else:
        state_dict = checkpoint

    state_dict = _strip_module_prefix(state_dict)
    incompatible = model.load_state_dict(state_dict, strict=strict)

    if optimizer is not None and isinstance(checkpoint, dict) and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])

    return {
        "checkpoint": checkpoint,
        "missing_keys": incompatible.missing_keys,
        "unexpected_keys": incompatible.unexpected_keys,
        "epoch": checkpoint.get("epoch", None) if isinstance(checkpoint, dict) else None,
        "stats": checkpoint.get("stats", None) if isinstance(checkpoint, dict) else None,
        "model_cfg": checkpoint.get("model_cfg", None) if isinstance(checkpoint, dict) else None,
        "model_class": checkpoint.get("model_class", None) if isinstance(checkpoint, dict) else None,
        "model_module": checkpoint.get("model_module", None) if isinstance(checkpoint, dict) else None,
    }