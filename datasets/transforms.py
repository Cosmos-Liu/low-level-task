#dataset/transforms.py

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple, Optional
import random

from torchvision import transforms as T
from PIL import Image


@dataclass
class TransformConfig:
    image_size: Optional[Tuple[int, int]] = None
    random_crop: bool = False
    hflip_prob: float = 0.0
    normalize: bool = False
    mean: Sequence[float] = (0.5, 0.5, 0.5)
    std: Sequence[float] = (0.5, 0.5, 0.5)


class GroupTransform:
    """
    If image_size is None:
      - no resize
      - no crop
      - optional shared horizontal flip
      - to tensor
    """

    def __init__(self, cfg: TransformConfig) -> None:
        self.cfg = cfg
        self.to_tensor = T.ToTensor()
        self.normalize = T.Normalize(mean=cfg.mean, std=cfg.std) if cfg.normalize else None

    def _resize(self, img: Image.Image) -> Image.Image:
        if self.cfg.image_size is None:
            return img
        return img.resize((self.cfg.image_size[1], self.cfg.image_size[0]), Image.BILINEAR)

    def _random_crop_params(self, w: int, h: int):
        if self.cfg.image_size is None:
            return 0, 0, h, w
        th, tw = self.cfg.image_size
        if w == tw and h == th:
            return 0, 0, h, w
        i = random.randint(0, max(0, h - th))
        j = random.randint(0, max(0, w - tw))
        return i, j, th, tw

    def __call__(self, images: List[Image.Image], target: Optional[Image.Image] = None):
        if self.cfg.image_size is not None:
            if not self.cfg.random_crop:
                images = [self._resize(img) for img in images]
                if target is not None:
                    target = self._resize(target)
            else:
                w, h = images[0].size
                i, j, th, tw = self._random_crop_params(w, h)
                images = [T.functional.crop(img, i, j, th, tw) for img in images]
                if target is not None:
                    target = T.functional.crop(target, i, j, th, tw)

        if self.cfg.hflip_prob > 0.0 and random.random() < self.cfg.hflip_prob:
            images = [T.functional.hflip(img) for img in images]
            if target is not None:
                target = T.functional.hflip(target)

        images = [self.to_tensor(img) for img in images]
        if self.normalize is not None:
            images = [self.normalize(img) for img in images]

        if target is not None:
            target = self.to_tensor(target)
            if self.normalize is not None:
                target = self.normalize(target)

        return images, target