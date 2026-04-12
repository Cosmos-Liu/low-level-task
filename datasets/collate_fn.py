#dataset/collate_fn.py
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F


def _pad_to_size(x: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    _, h, w = x.shape
    pad_h = target_h - h
    pad_w = target_w - w
    return F.pad(x, (0, pad_w, 0, pad_h), mode="constant", value=0.0)


def _ceil_to_multiple(x: int, base: int) -> int:
    return ((x + base - 1) // base) * base


def mef_collate_fn(batch: List[Dict]) -> Dict:
    batch_size = len(batch)
    max_exposures = max(item["num_exposures"] for item in batch)

    sample_hws: List[Tuple[int, int]] = []
    for item in batch:
        h, w = item["images"][0].shape[-2:]
        sample_hws.append((h, w))

    max_h = max(h for h, _ in sample_hws)
    max_w = max(w for _, w in sample_hws)

    pad_h = _ceil_to_multiple(max_h, 8)
    pad_w = _ceil_to_multiple(max_w, 8)

    c = batch[0]["images"][0].shape[0]
    images = torch.zeros(batch_size, max_exposures, c, pad_h, pad_w, dtype=batch[0]["images"][0].dtype)
    mask = torch.zeros(batch_size, max_exposures, dtype=torch.bool)

    has_target = all(item["target"] is not None for item in batch)
    target = None
    if has_target:
        target = torch.zeros(batch_size, c, pad_h, pad_w, dtype=batch[0]["target"].dtype)

    names = []
    num_exposures = []
    paths = []
    orig_sizes = []

    for b, item in enumerate(batch):
        n = item["num_exposures"]
        h, w = item["images"][0].shape[-2:]
        orig_sizes.append((h, w))

        padded_imgs = [_pad_to_size(img, pad_h, pad_w) for img in item["images"]]
        img_stack = torch.stack(padded_imgs, dim=0)

        images[b, :n] = img_stack
        mask[b, :n] = True

        if has_target:
            target[b] = _pad_to_size(item["target"], pad_h, pad_w)

        names.append(item["name"])
        num_exposures.append(n)
        paths.append(item["paths"])

    num_exposures = torch.tensor(num_exposures, dtype=torch.long)

    return {
        "images": images,
        "mask": mask,
        "target": target,
        "names": names,
        "num_exposures": num_exposures,
        "paths": paths,
        "orig_sizes": orig_sizes,
    }