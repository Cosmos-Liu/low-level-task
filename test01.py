from __future__ import annotations

import argparse
import gc
import importlib
import inspect
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from utils.metrics import ImageQualityMeter


IMG_EXTS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff",
    ".JPG", ".JPEG", ".PNG", ".BMP", ".TIF", ".TIFF"
}


# =========================================================
# 基础工具
# =========================================================
def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


def is_image_file(path: str | Path) -> bool:
    return Path(path).suffix in IMG_EXTS


def mem_str() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    alloc = torch.cuda.memory_allocated() / 1024 ** 3
    reserv = torch.cuda.memory_reserved() / 1024 ** 3
    max_alloc = torch.cuda.max_memory_allocated() / 1024 ** 3
    return f"alloc={alloc:.2f}GB reserved={reserv:.2f}GB max_alloc={max_alloc:.2f}GB"


def read_rgb(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    return img


def np_to_tensor(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(img).permute(2, 0, 1).contiguous()


def tensor_to_uint8_rgb(x: torch.Tensor) -> np.ndarray:
    x = x.detach().float().cpu()
    x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
    x = x.clamp(0, 1)
    x = x.permute(1, 2, 0).numpy()
    x = (x * 255.0 + 0.5).astype(np.uint8)
    return x


def save_rgb_tensor(x: torch.Tensor, path: str | Path) -> None:
    img = tensor_to_uint8_rgb(x)
    Image.fromarray(img).save(path)


def normalize_map(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 3 and x.shape[0] not in [1, 3]:
        x = x.mean(dim=0, keepdim=True)
    elif x.ndim == 2:
        x = x.unsqueeze(0)

    x = x.detach().float().cpu()
    x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
    mn = x.min()
    mx = x.max()
    if (mx - mn) < 1e-8:
        return torch.zeros_like(x)
    return (x - mn) / (mx - mn + 1e-8)


def save_map_tensor(x: torch.Tensor, path: str | Path) -> None:
    x = normalize_map(x)
    if x.shape[0] == 1:
        arr = (x.squeeze(0).numpy() * 255.0 + 0.5).astype(np.uint8)
        Image.fromarray(arr, mode="L").save(path)
    else:
        if x.shape[0] != 3:
            x = x.mean(dim=0, keepdim=True).repeat(3, 1, 1)
        save_rgb_tensor(x, path)


def resize_5d(images: torch.Tensor, size_hw: Tuple[int, int]) -> torch.Tensor:
    b, n, c, h, w = images.shape
    x = images.view(b * n, c, h, w)
    x = F.interpolate(x, size=size_hw, mode="bilinear", align_corners=False)
    x = x.view(b, n, c, size_hw[0], size_hw[1])
    return x


def resize_if_needed(
    images: torch.Tensor,
    max_long_side: int = 0,
    align: int = 32,
) -> Tuple[torch.Tensor, Tuple[int, int], Tuple[int, int], bool]:
    b, n, c, h, w = images.shape
    orig_hw = (h, w)

    if max_long_side <= 0:
        return images, orig_hw, orig_hw, False

    long_side = max(h, w)
    if long_side <= max_long_side:
        return images, orig_hw, orig_hw, False

    scale = float(max_long_side) / float(long_side)
    new_h = max(align, int(round(h * scale / align) * align))
    new_w = max(align, int(round(w * scale / align) * align))
    images = resize_5d(images, (new_h, new_w))
    return images, orig_hw, (new_h, new_w), True


def pad_to_multiple(x: torch.Tensor, multiple: int = 32, mode: str = "reflect"):
    if x.ndim == 5:
        b, n, c, h, w = x.shape
        pad_h = (multiple - h % multiple) % multiple
        pad_w = (multiple - w % multiple) % multiple
        if pad_h == 0 and pad_w == 0:
            return x, (0, 0)
        x_ = x.view(b * n, c, h, w)
        x_ = F.pad(x_, (0, pad_w, 0, pad_h), mode=mode)
        x = x_.view(b, n, c, h + pad_h, w + pad_w)
        return x, (pad_h, pad_w)

    raise ValueError(f"Unsupported ndim={x.ndim}")


def unpad_tensor(x: torch.Tensor, pad_hw: Tuple[int, int]) -> torch.Tensor:
    pad_h, pad_w = pad_hw
    if pad_h == 0 and pad_w == 0:
        return x
    return x[..., : x.shape[-2] - pad_h, : x.shape[-1] - pad_w]


def recover_to_original(pred: torch.Tensor, orig_hw: Tuple[int, int]) -> torch.Tensor:
    if pred.ndim == 4:
        return F.interpolate(pred, size=orig_hw, mode="bilinear", align_corners=False)
    if pred.ndim == 3:
        pred = pred.unsqueeze(0)
        pred = F.interpolate(pred, size=orig_hw, mode="bilinear", align_corners=False)
        return pred.squeeze(0)
    raise ValueError(f"Unsupported pred ndim={pred.ndim}")


def prefix5(name: str) -> str:
    return name[:5]


def find_matching_gt(gt_root: Path, sample_name: str) -> Optional[Path]:
    key = prefix5(sample_name)
    candidates = []
    for p in gt_root.iterdir():
        if not p.is_file():
            continue
        if not is_image_file(p):
            continue
        if prefix5(p.stem) == key:
            candidates.append(p)
    if len(candidates) == 0:
        return None
    candidates = sorted(candidates, key=lambda x: x.name)
    return candidates[0]


# =========================================================
# 无监督参考图构造（和 train 的 unsup loss 保持一致）
# =========================================================
def _rgb_to_gray_5d(x: torch.Tensor) -> torch.Tensor:
    r = x[:, :, 0:1]
    g = x[:, :, 1:2]
    b = x[:, :, 2:3]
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


def make_unsup_source_weights(
    images: torch.Tensor,
    mask: torch.Tensor,
    source_tau: float = 0.15,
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

    w = torch.softmax(score / source_tau, dim=1)
    valid = mask[:, :, None, None, None].float()
    w = w * valid
    w = w / (w.sum(dim=1, keepdim=True) + 1e-8)
    return w


def make_unsup_source_ref(
    images: torch.Tensor,
    mask: torch.Tensor,
    source_tau: float = 0.15,
):
    w = make_unsup_source_weights(images, mask, source_tau=source_tau)
    src_ref = (w * images).sum(dim=1)
    return src_ref, w


# =========================================================
# 数据集
# =========================================================
class MEFTestFolderDataset(Dataset):
    """
    目录结构：
    data/test/
      a4993/
        a4993_1.JPG
        ...
    gt_root/
      a4993.jpg   (按前5字符匹配)
    """

    def __init__(
        self,
        root: str | Path,
        gt_root: Optional[str | Path] = None,
        num_inputs: int = 5,
        strict_num_inputs: bool = False,
    ):
        self.root = Path(root)
        self.gt_root = Path(gt_root) if gt_root is not None else None
        self.num_inputs = num_inputs
        self.strict_num_inputs = strict_num_inputs

        if not self.root.exists():
            raise FileNotFoundError(f"Test root not found: {self.root}")
        if self.gt_root is not None and not self.gt_root.exists():
            raise FileNotFoundError(f"GT root not found: {self.gt_root}")

        self.samples: List[Dict[str, Any]] = []
        subdirs = sorted([p for p in self.root.iterdir() if p.is_dir()], key=natural_key)

        for sd in subdirs:
            imgs = sorted(
                [p for p in sd.iterdir() if p.is_file() and is_image_file(p)],
                key=natural_key
            )
            if len(imgs) == 0:
                continue

            if self.strict_num_inputs and len(imgs) != self.num_inputs:
                print(f"[skip] {sd.name}: expected {self.num_inputs}, got {len(imgs)}")
                continue
            if len(imgs) < self.num_inputs:
                print(f"[skip] {sd.name}: expected >= {self.num_inputs}, got {len(imgs)}")
                continue

            gt_path = None
            if self.gt_root is not None:
                gt_path = find_matching_gt(self.gt_root, sd.name)

            self.samples.append({
                "name": sd.name,
                "paths": imgs[:self.num_inputs],
                "gt_path": gt_path,
            })

        if len(self.samples) == 0:
            raise RuntimeError(f"No valid samples found under {self.root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        name = item["name"]
        paths = item["paths"]
        gt_path = item["gt_path"]

        imgs = [np_to_tensor(read_rgb(p)) for p in paths]
        hws = [(x.shape[1], x.shape[2]) for x in imgs]
        if len(set(hws)) != 1:
            raise ValueError(f"Input images in sample {name} have different sizes: {hws}")

        images = torch.stack(imgs, dim=0)  # [N,C,H,W]
        gt = np_to_tensor(read_rgb(gt_path)) if gt_path is not None else None

        return {
            "name": name,
            "paths": [str(p) for p in paths],
            "images": images,
            "gt": gt,
            "gt_path": str(gt_path) if gt_path is not None else None,
        }


def test_collate_fn(batch):
    assert len(batch) == 1, "test_collate_fn currently assumes batch_size=1"
    item = batch[0]

    images = item["images"].unsqueeze(0)  # [1,N,C,H,W]
    gt = item["gt"]
    if gt is not None:
        gt = gt.unsqueeze(0)

    return {
        "name": item["name"],
        "paths": item["paths"],
        "images": images,
        "gt": gt,
        "gt_path": item["gt_path"],
    }


# =========================================================
# checkpoint 驱动建模
# =========================================================
def strip_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    clean = {}
    for k, v in state_dict.items():
        nk = k[7:] if k.startswith("module.") else k
        clean[nk] = v
    return clean


def load_raw_ckpt_payload(ckpt_path: str | Path, device: str | torch.device = "cpu") -> Dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location=device)
    if not isinstance(ckpt, dict):
        ckpt = {"model": ckpt}
    return ckpt


def get_state_dict_from_ckpt(ckpt: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    if "model" in ckpt and isinstance(ckpt["model"], dict):
        sd = ckpt["model"]
    elif "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
        sd = ckpt["state_dict"]
    else:
        sd = ckpt
    return strip_module_prefix(sd)


def infer_model_cfg_from_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {}

    patch_key = "encoder.encoder.patch_embed.proj.weight"
    if patch_key in state_dict:
        w = state_dict[patch_key]
        dim = int(w.shape[0])
        inp_channels = int(w.shape[1])
        cfg["dim"] = dim
        cfg["inp_channels"] = inp_channels

    num_blocks = []
    for lvl in [1, 2, 3, 4]:
        prefix = f"encoder.encoder.encoder_level{lvl}."
        block_ids = set()
        for k in state_dict.keys():
            if k.startswith(prefix):
                rest = k[len(prefix):]
                m = re.match(r"(\d+)\.", rest)
                if m:
                    block_ids.add(int(m.group(1)))
        if len(block_ids) > 0:
            num_blocks.append(max(block_ids) + 1)

    if len(num_blocks) == 4:
        cfg["num_blocks"] = num_blocks

    out_head_key = "decoder.decoder.output_head.2.weight"
    if out_head_key in state_dict:
        cfg["out_channels"] = int(state_dict[out_head_key].shape[0])

    return cfg


def auto_find_model_class(module, preferred: str = ""):
    if preferred and hasattr(module, preferred):
        return getattr(module, preferred)

    candidates = ["BRRMEF", "BRR_MEF", "BRMEF", "BR_MEF", "Net", "Model", "FusionNet"]
    for name in candidates:
        if hasattr(module, name):
            return getattr(module, name)

    for name in dir(module):
        obj = getattr(module, name)
        try:
            if inspect.isclass(obj) and issubclass(obj, nn.Module):
                return obj
        except Exception:
            pass

    raise RuntimeError("Cannot find model class in module.")


def build_model_from_ckpt(args):
    ckpt = load_raw_ckpt_payload(args.checkpoint, device="cpu")
    raw_sd = get_state_dict_from_ckpt(ckpt)

    ckpt_module = ckpt.get("model_module", "")
    ckpt_class = ckpt.get("model_class", "")
    ckpt_cfg = ckpt.get("model_cfg", None)

    model_module = args.model_module if args.model_module else ckpt_module
    model_class = args.model_class if args.model_class else ckpt_class

    if not model_module:
        model_module = "models.brr_mef"

    if ckpt_cfg is None:
        ckpt_cfg = infer_model_cfg_from_state_dict(raw_sd)

    module = importlib.import_module(model_module)
    model_cls = auto_find_model_class(module, model_class)

    sig = inspect.signature(model_cls.__init__)
    kwargs = {}

    alias_groups = {
        "inp_channels": ["inp_channels", "in_channels", "img_channels", "in_chans", "channels"],
        "out_channels": ["out_channels"],
        "dim": ["dim", "embed_dim", "base_dim"],
        "num_blocks": ["num_blocks", "depths", "encoder_blocks"],
        "heads": ["heads"],
        "ffn_expansion_factor": ["ffn_expansion_factor"],
        "bias": ["bias"],
        "layer_norm_type": ["layer_norm_type", "LayerNorm_type"],
        "structure_dim_list": ["structure_dim_list"],
        "reliability_alpha": ["reliability_alpha", "alpha"],
        "reliability_beta": ["reliability_beta", "beta"],
        "reliability_gamma": ["reliability_gamma", "gamma"],
        "highpass_mode": ["highpass_mode"],
        "highpass_kernel_size": ["highpass_kernel_size"],
    }

    for param_name in sig.parameters.keys():
        if param_name == "self":
            continue

        if param_name in ["num_inputs", "n_inputs", "num_exposures"]:
            kwargs[param_name] = args.num_inputs
            continue

        for canonical_name, aliases in alias_groups.items():
            if param_name in aliases and canonical_name in ckpt_cfg:
                kwargs[param_name] = ckpt_cfg[canonical_name]
                break

    print("[info] model_module:", model_module)
    print("[info] model_class :", model_cls.__name__)
    print("[info] inferred cfg :", ckpt_cfg)
    print("[info] build kwargs :", kwargs)

    try:
        model = model_cls(**kwargs)
    except Exception as e:
        print(f"[warn] constructor with inferred kwargs failed: {e}")
        print("[warn] fallback to no-arg constructor")
        model = model_cls()

    return model, raw_sd


def load_matched_state_dict(model: nn.Module, raw_sd: Dict[str, torch.Tensor]) -> nn.Module:
    model_sd = model.state_dict()
    loadable = {}
    skipped = []

    for k, v in raw_sd.items():
        if k not in model_sd:
            skipped.append((k, tuple(v.shape), None, "missing_in_model"))
            continue
        if tuple(model_sd[k].shape) != tuple(v.shape):
            skipped.append((k, tuple(v.shape), tuple(model_sd[k].shape), "shape_mismatch"))
            continue
        loadable[k] = v

    msg = model.load_state_dict(loadable, strict=False)

    print(f"Loaded matched params: {len(loadable)}")
    print(f"Skipped params      : {len(skipped)}")
    if len(skipped) > 0:
        print("First 20 skipped keys:")
        for item in skipped[:20]:
            print("  ", item)

    print(f"Missing keys    : {len(msg.missing_keys)}")
    if len(msg.missing_keys) > 0:
        print("  ", msg.missing_keys[:20])

    print(f"Unexpected keys : {len(msg.unexpected_keys)}")
    if len(msg.unexpected_keys) > 0:
        print("  ", msg.unexpected_keys[:20])

    return model


# =========================================================
# forward / save
# =========================================================
def make_mask(images: torch.Tensor, use_mask: bool = True):
    b, n, _, _, _ = images.shape
    if not use_mask:
        return torch.ones((b, n), dtype=torch.bool, device=images.device)
    return torch.ones((b, n), dtype=torch.bool, device=images.device)


def parse_pred_from_outputs(outputs):
    if torch.is_tensor(outputs):
        return outputs

    if isinstance(outputs, dict):
        for key in ["pred", "fused", "out", "output", "image"]:
            if key in outputs and torch.is_tensor(outputs[key]):
                return outputs[key]

    raise RuntimeError("Cannot parse prediction tensor from model outputs.")


def save_intermediate_outputs(outputs, save_dir: str | Path, stem: str):
    if not isinstance(outputs, dict):
        return

    save_dir = Path(save_dir)
    for k, v in outputs.items():
        if not torch.is_tensor(v):
            continue

        if v.ndim == 5:
            x = v[0, 0].detach().cpu()
        elif v.ndim == 4:
            x = v[0].detach().cpu()
        elif v.ndim == 3:
            x = v.detach().cpu()
        else:
            continue

        if k in ["pred", "fused", "out", "output", "image"]:
            continue

        out_path = save_dir / f"{stem}_{k}.png"
        try:
            save_map_tensor(x, out_path)
        except Exception as e:
            print(f"[warn] failed to save intermediate map {k}: {e}")


def run_one_sample(model, images, mask, amp_dtype=torch.float16):
    if torch.cuda.is_available():
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            outputs = model(images, mask)
    else:
        outputs = model(images, mask)

    pred = parse_pred_from_outputs(outputs)
    return outputs, pred


# =========================================================
# main
# =========================================================
@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data/test")
    parser.add_argument("--gt_root", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs/test_results")
    parser.add_argument("--num_inputs", type=int, default=5)
    parser.add_argument("--strict_num_inputs", action="store_true")

    parser.add_argument("--model_module", type=str, default="")
    parser.add_argument("--model_class", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num_workers", type=int, default=2)

    parser.add_argument("--pad_multiple", type=int, default=32)
    parser.add_argument("--max_long_side", type=int, default=0)
    parser.add_argument("--oom_retry_long_side", type=int, default=1024)
    parser.add_argument("--use_mask", action="store_true")
    parser.add_argument("--save_intermediates", action="store_true")
    parser.add_argument("--save_inputs_strip", action="store_true")
    parser.add_argument("--save_npy", action="store_true")
    parser.add_argument("--save_src_ref", action="store_true")
    parser.add_argument("--source_tau", type=float, default=0.15)
    parser.add_argument("--amp_dtype", type=str, default="fp16", choices=["fp16", "bf16"])

    args = parser.parse_args()

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if args.amp_dtype == "fp16" else torch.bfloat16

    output_dir = ensure_dir(args.output_dir)
    pred_dir = ensure_dir(output_dir / "pred")
    vis_dir = ensure_dir(output_dir / "vis")
    npy_dir = ensure_dir(output_dir / "npy") if args.save_npy else None

    dataset = MEFTestFolderDataset(
        root=args.data_root,
        gt_root=args.gt_root,
        num_inputs=args.num_inputs,
        strict_num_inputs=args.strict_num_inputs,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=test_collate_fn,
    )

    model, raw_sd = build_model_from_ckpt(args)
    model = load_matched_state_dict(model, raw_sd)
    model = model.to(device)
    model.eval()

    metric_meter = ImageQualityMeter(device=device, data_range=1.0)
    metric_meter.reset()

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    first_key = "encoder.encoder.patch_embed.proj.weight"
    if first_key in model.state_dict() and first_key in raw_sd:
        print("[check] model patch_embed:", tuple(model.state_dict()[first_key].shape))
        print("[check] ckpt  patch_embed:", tuple(raw_sd[first_key].shape))

    print(f"Test samples: {len(dataset)}")
    print(f"Has GT: {args.gt_root is not None}")

    success = 0
    failed = []

    for idx, batch in enumerate(loader, start=1):
        sample_name = batch["name"]
        input_paths = batch["paths"]

        images = batch["images"].to(device, non_blocking=True)
        gt = batch["gt"]
        if gt is not None:
            gt = gt.to(device, non_blocking=True)

        print("=" * 60)
        print(f"sample: {sample_name}")
        print(f"input paths: {input_paths}")
        if batch["gt_path"] is not None:
            print(f"gt path: {batch['gt_path']}")

        if args.save_inputs_strip:
            strip = images[0].detach().cpu().clamp(0, 1)
            strip = torch.cat([strip[i] for i in range(strip.shape[0])], dim=2)
            save_rgb_tensor(strip, vis_dir / f"{sample_name}_inputs.png")

        images_proc, orig_hw, resized_hw, did_resize = resize_if_needed(
            images, max_long_side=args.max_long_side, align=args.pad_multiple
        )
        mask = make_mask(images_proc, use_mask=args.use_mask)

        images_proc, pad_hw = pad_to_multiple(images_proc, multiple=args.pad_multiple, mode="reflect")

        print(
            f"{sample_name} | input={tuple(images.shape)} "
            f"| proc={tuple(images_proc.shape)} "
            f"| resize={did_resize} {orig_hw}->{resized_hw} "
            f"| pad={pad_hw} | {mem_str()}"
        )

        outputs = None
        pred = None

        try:
            outputs, pred = run_one_sample(model, images_proc, mask, amp_dtype=amp_dtype)

        except torch.cuda.OutOfMemoryError as e:
            print(f"[OOM] first try failed on {sample_name}: {e}")
            torch.cuda.empty_cache()
            gc.collect()

            if args.oom_retry_long_side > 0:
                print(f"[retry] resize long side to {args.oom_retry_long_side}")
                images_retry = batch["images"].to(device, non_blocking=True)
                images_retry, orig_hw, resized_hw, did_resize = resize_if_needed(
                    images_retry,
                    max_long_side=args.oom_retry_long_side,
                    align=args.pad_multiple
                )
                mask_retry = make_mask(images_retry, use_mask=args.use_mask)
                images_retry, pad_hw = pad_to_multiple(images_retry, multiple=args.pad_multiple, mode="reflect")

                try:
                    outputs, pred = run_one_sample(model, images_retry, mask_retry, amp_dtype=amp_dtype)
                    images_proc = images_retry
                    mask = mask_retry
                except torch.cuda.OutOfMemoryError as e2:
                    print(f"[OOM] retry failed on {sample_name}: {e2}")
                    failed.append(sample_name)
                    del images, images_proc, mask
                    torch.cuda.empty_cache()
                    gc.collect()
                    continue
            else:
                failed.append(sample_name)
                del images, images_proc, mask
                torch.cuda.empty_cache()
                gc.collect()
                continue

        if pred.ndim == 3:
            pred = pred.unsqueeze(0)

        pred = pred.float()
        pred = torch.nan_to_num(pred, nan=0.0, posinf=1.0, neginf=0.0)

        raw_min = float(pred.min().detach().cpu())
        raw_max = float(pred.max().detach().cpu())
        raw_mean = float(pred.mean().detach().cpu())
        print(f"{sample_name} | raw pred min={raw_min:.6f}, max={raw_max:.6f}, mean={raw_mean:.6f}")

        pred = unpad_tensor(pred, pad_hw)

        if pred.shape[-2:] != orig_hw:
            pred = recover_to_original(pred, orig_hw)

        pred = pred.clamp(0, 1)

        pred_path = pred_dir / f"{sample_name}.png"
        save_rgb_tensor(pred[0], pred_path)

        if args.save_intermediates and outputs is not None:
            save_intermediate_outputs(outputs, vis_dir, sample_name)

        if args.save_npy and npy_dir is not None:
            np.save(str(npy_dir / f"{sample_name}.npy"), pred[0].detach().cpu().numpy())

        # save unsupervised reference visualization
        if args.save_src_ref:
            src_ref, src_w = make_unsup_source_ref(
                images=images.detach(),
                mask=make_mask(images.detach(), use_mask=args.use_mask),
                source_tau=args.source_tau,
            )
            save_rgb_tensor(src_ref[0].detach().cpu(), vis_dir / f"{sample_name}_src_ref.png")
            src_wmax = src_w[0].max(dim=0).values
            save_map_tensor(src_wmax.detach().cpu(), vis_dir / f"{sample_name}_src_wmax.png")

        # metrics
        metric_meter.update(
            pred.detach(),
            sources=images.detach(),
        )

        if gt is not None:
            if gt.ndim == 3:
                gt = gt.unsqueeze(0)
            metric_meter.update(
                pred.detach(),
                target=gt.detach(),
            )

            per_stats = ImageQualityMeter(device=device, data_range=1.0)
            per_stats.reset()
            per_stats.update(pred.detach(), target=gt.detach(), sources=images.detach())
            one = per_stats.compute()
            print(
                f"[{idx:03d}/{len(dataset):03d}] {sample_name} | "
                f"PSNR={one['psnr']:.4f} SSIM={one['ssim']:.4f} MEF-SSIM={one['mef_ssim']:.4f}"
            )
        else:
            per_stats = ImageQualityMeter(device=device, data_range=1.0)
            per_stats.reset()
            per_stats.update(pred.detach(), sources=images.detach())
            one = per_stats.compute()
            print(
                f"[{idx:03d}/{len(dataset):03d}] {sample_name} | "
                f"MEF-SSIM={one['mef_ssim']:.4f} | saved pred only"
            )

        success += 1

        del outputs, pred, images, images_proc, mask
        if gt is not None:
            del gt
        torch.cuda.empty_cache()
        gc.collect()

    print("=" * 60)
    print(f"Done. success={success}, failed={len(failed)}")
    if len(failed) > 0:
        print("Failed samples:", failed)

    stats = metric_meter.compute()
    print(
        f"[Average] PSNR={stats['psnr']:.4f} "
        f"SSIM={stats['ssim']:.4f} "
        f"MEF-SSIM={stats['mef_ssim']:.4f}"
    )


if __name__ == "__main__":
    main()