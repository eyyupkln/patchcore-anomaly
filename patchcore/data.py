"""MVTec AD dataset loader.

Expected layout (the official archive extracted as-is)::

    data/mvtec/<category>/train/good/*.png
    data/mvtec/<category>/test/<defect_type>/*.png
    data/mvtec/<category>/ground_truth/<defect_type>/*_mask.png
"""
from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
    "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def image_transform(image_size: int = 256, crop_size: int = 224) -> T.Compose:
    return T.Compose([
        T.Resize(image_size),
        T.CenterCrop(crop_size),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def mask_transform(image_size: int = 256, crop_size: int = 224) -> T.Compose:
    return T.Compose([
        T.Resize(image_size, interpolation=T.InterpolationMode.NEAREST),
        T.CenterCrop(crop_size),
        T.ToTensor(),
    ])


def denormalize(image: torch.Tensor) -> torch.Tensor:
    """(3, H, W) normalised tensor -> (H, W, 3) uint8 tensor."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = (image.cpu() * std + mean).clamp(0, 1)
    return (img.permute(1, 2, 0) * 255).to(torch.uint8)


class MVTecDataset(Dataset):
    def __init__(self, root: str | Path, category: str, split: str = "train",
                 image_size: int = 256, crop_size: int = 224):
        self.category_dir = Path(root) / category
        split_dir = self.category_dir / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"{split_dir} not found. See README for dataset setup.")

        self.samples: list[tuple[Path, int, Path | None, str]] = []
        for defect_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            defect = defect_dir.name
            for img_path in sorted(defect_dir.glob("*.png")):
                if defect == "good":
                    self.samples.append((img_path, 0, None, defect))
                else:
                    mask = self.category_dir / "ground_truth" / defect / f"{img_path.stem}_mask.png"
                    self.samples.append((img_path, 1, mask if mask.exists() else None, defect))

        self.img_tf = image_transform(image_size, crop_size)
        self.mask_tf = mask_transform(image_size, crop_size)
        self.crop_size = crop_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        img_path, label, mask_path, defect = self.samples[idx]
        image = self.img_tf(Image.open(img_path).convert("RGB"))
        if mask_path is not None:
            mask = (self.mask_tf(Image.open(mask_path).convert("L")) > 0.5).float()
        else:
            mask = torch.zeros(1, self.crop_size, self.crop_size)
        return {"image": image, "label": label, "mask": mask, "path": str(img_path), "defect": defect}
