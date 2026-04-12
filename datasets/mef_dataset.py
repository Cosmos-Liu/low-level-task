#datasets/mef_dataset.py


from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image
from torch.utils.data import Dataset


IMG_EXTENSIONS = {".png", ".jpg", ".JPG", ".bmp", ".tif", ".tiff"}


def _is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMG_EXTENSIONS


def _prefix5(name: str) -> str:
    return name[:5]


def _find_matching_gt(gt_root: Path, sample_name: str) -> Optional[Path]:
    """
    Match GT by first 5 characters:
        input folder name[:5] == gt file stem[:5]

    Example:
        input folder: 12345_sceneA
        gt file:      12345.jpg
    """
    key = _prefix5(sample_name)

    candidates = []
    for p in gt_root.iterdir():
        if not p.is_file():
            continue
        if not _is_image_file(p):
            continue
        if _prefix5(p.stem) == key:
            candidates.append(p)

    if len(candidates) == 0:
        return None

    # if multiple GT files share the same 5-char prefix, pick the first by name
    candidates = sorted(candidates, key=lambda x: x.name)
    return candidates[0]


class MEFDataset(Dataset):
    """
    Dataset for:
      - inputs stored by sample folders
      - GT stored separately in another root
      - matching rule: first 5 characters of folder name == first 5 characters of GT filename stem

    Example:
        inputs_root/
            12345_sceneA/
                000.jpg
                001.JPG
                002.png
            67890_sceneB/
                000.png
                001.jpg

        gt_root/
            12345.jpg
            67890.PNG
    """

    def __init__(
        self,
        inputs_root: str,
        gt_root: Optional[str] = None,
        transform=None,
        require_target: bool = True,
        min_exposures: int = 2,
        max_exposures: Optional[int] = None,
        input_sort_key: str = "name",
    ) -> None:
        super().__init__()

        self.inputs_root = Path(inputs_root)
        self.gt_root = Path(gt_root) if gt_root is not None else None
        self.transform = transform
        self.require_target = require_target
        self.min_exposures = min_exposures
        self.max_exposures = max_exposures
        self.input_sort_key = input_sort_key

        if not self.inputs_root.exists():
            raise FileNotFoundError(f"inputs_root not found: {self.inputs_root}")
        if self.require_target and self.gt_root is None:
            raise ValueError("gt_root must be provided when require_target=True")
        if self.gt_root is not None and not self.gt_root.exists():
            raise FileNotFoundError(f"gt_root not found: {self.gt_root}")

        self.samples = self._scan_samples()
        if len(self.samples) == 0:
            raise RuntimeError("No valid samples found.")

    def _scan_samples(self) -> List[Dict]:
        samples = []

        for sample_dir in sorted([p for p in self.inputs_root.iterdir() if p.is_dir()]):
            image_paths = [p for p in sample_dir.iterdir() if p.is_file() and _is_image_file(p)]
            if len(image_paths) < self.min_exposures:
                continue

            if self.input_sort_key == "name":
                image_paths = sorted(image_paths, key=lambda x: x.name)
            else:
                image_paths = sorted(image_paths)

            if self.max_exposures is not None:
                image_paths = image_paths[: self.max_exposures]

            sample_name = sample_dir.name
            target_path = None

            if self.gt_root is not None:
                target_path = _find_matching_gt(self.gt_root, sample_name)

            if self.require_target and target_path is None:
                continue

            samples.append(
                {
                    "name": sample_name,
                    "image_paths": image_paths,
                    "target_path": target_path,
                }
            )

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def _load_image(self, path: Path) -> Image.Image:
        return Image.open(path).convert("RGB")

    def __getitem__(self, index: int) -> Dict:
        sample = self.samples[index]

        images = [self._load_image(p) for p in sample["image_paths"]]
        target = self._load_image(sample["target_path"]) if sample["target_path"] is not None else None

        if self.transform is not None:
            images, target = self.transform(images, target)

        return {
            "images": images,
            "target": target,
            "name": sample["name"],
            "num_exposures": len(images),
            "paths": [str(p) for p in sample["image_paths"]],
            "target_path": str(sample["target_path"]) if sample["target_path"] is not None else None,
        }