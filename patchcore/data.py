"""MVTec AD dataset loader and image conversion shared by training and inference.

Expected layout (the official archive extracted as-is)::

    data/mvtec/<category>/train/good/*.png
    data/mvtec/<category>/test/<defect_type>/*.png
    data/mvtec/<category>/ground_truth/<defect_type>/*_mask.png

For your own product, train/good is enough to train a model and to use it with predict.py or the API.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms as T

from .perturb import perturb

CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
    "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
]

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def to_rgb(image: Image.Image) -> Image.Image:
    """8-bit RGB version of any PIL image, as the model expects it.

    - Applies the EXIF orientation, so phone photos are not processed sideways.
    - Rescales 16-bit and float images. Pillow's own ``convert("RGB")`` clips 16-bit values
      at 255 (a 16-bit camera frame turns almost white) and truncates 0..1 floats to 0 (black).
    """
    image = ImageOps.exif_transpose(image)
    if image.mode.startswith("I"):  # I;16, I;16B, I;16L, I (32-bit int)
        arr = np.asarray(image, dtype=np.float64)
        top = 255.0 if image.mode == "I" and arr.max() <= 255 else 65535.0
        image = Image.fromarray(np.clip(arr / top * 255.0 + 0.5, 0, 255).astype(np.uint8))
    elif image.mode == "F":
        arr = np.asarray(image, dtype=np.float64)
        if arr.max() <= 1.0:
            arr = arr * 255.0
        image = Image.fromarray(np.clip(arr + 0.5, 0, 255).astype(np.uint8))
    return image.convert("RGB")


def resize_transform(image_size: int, crop_size: int, full_image: bool = False,
                     interpolation: T.InterpolationMode = T.InterpolationMode.BILINEAR) -> T.Resize:
    """First half of the image geometry, shared by training, evaluation and inference; a centre crop follows.

    Default (the paper's protocol): the shorter side becomes ``image_size``, so the crop removes the border and
    everything outside the central square: 23 % of a square image, 57 % of a 16:9 one. ``full_image`` squeezes
    the whole picture into ``crop_size`` x ``crop_size`` instead, which leaves the crop nothing to remove.
    """
    return T.Resize((crop_size, crop_size) if full_image else image_size, interpolation=interpolation)


def model_view(image: Image.Image, image_size: int, crop_size: int, full_image: bool = False, scale: float = 1
               ) -> Image.Image:
    """The part of a picture that the model gets to see, as RGB; ``scale`` 2 gives a sharper version for people."""
    side = round(scale * crop_size)
    return T.CenterCrop(side)(resize_transform(round(scale * image_size), side, full_image)(to_rgb(image)))


def denormalize(image: torch.Tensor) -> torch.Tensor:
    """(3, H, W) normalised tensor -> (H, W, 3) uint8 tensor."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = (image.cpu() * std + mean).clamp(0, 1)
    return (img.permute(1, 2, 0) * 255).to(torch.uint8)


class MVTecDataset(Dataset):
    def __init__(self, root: str | Path, category: str, split: str = "train",
                 image_size: int = 256, crop_size: int = 224,
                 perturbation: tuple[str, float] | None = None, full_image: bool = False):
        """``perturbation=(kind, level)`` corrupts every image, see :mod:`patchcore.perturb`.

        Corruptions are applied after the resize, i.e. at the resolution the model sees, so a
        level means the same thing for every category (MVTec images are 700-1024 px; blur or
        noise added at full size would be mostly averaged away by the resize).

        ``full_image`` inspects the whole picture instead of the central crop, see :func:`resize_transform`.
        """
        self.category_dir = Path(root) / category
        split_dir = self.category_dir / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"{split_dir} not found. See README for dataset setup.")

        self.samples: list[tuple[Path, int, Path | None, str]] = []
        for defect_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            defect = defect_dir.name
            if split == "train" and defect != "good":
                continue  # whatever else lies in train/, the model must never learn that a defect is normal
            for img_path in sorted(p for p in defect_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
                if defect == "good":
                    self.samples.append((img_path, 0, None, defect))
                    continue
                mask = self.category_dir / "ground_truth" / defect / f"{img_path.stem}_mask.png"
                if not mask.exists():
                    # Silently treating the image as defect-free at pixel level would corrupt the
                    # pixel metrics, so an incomplete dataset is an error.
                    raise FileNotFoundError(f"missing ground-truth mask {mask}; is the dataset fully extracted?")
                self.samples.append((img_path, 1, mask, defect))
        if not self.samples:
            raise FileNotFoundError(f"no images in the sub-folders of {split_dir}, e.g. {split_dir / 'good'}")

        self.resize = resize_transform(image_size, crop_size, full_image)
        self.mask_resize = resize_transform(image_size, crop_size, full_image, T.InterpolationMode.NEAREST)
        self.crop = T.CenterCrop(crop_size)
        self.to_tensor = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
        self.crop_size = crop_size
        self.perturbation = perturbation

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        img_path, label, mask_path, _ = self.samples[idx]
        with Image.open(img_path) as raw:
            image = self.resize(to_rgb(raw))
        mask = None
        if mask_path is not None:
            with Image.open(mask_path) as raw_mask:
                mask = self.mask_resize(raw_mask.convert("L"))
        if self.perturbation is not None:
            image, mask = perturb(image, mask, *self.perturbation, seed=idx)

        sample_mask = torch.zeros(1, self.crop_size, self.crop_size)
        if mask is not None:
            sample_mask = (T.functional.to_tensor(self.crop(mask)) > 0.5).float()
        return {"image": self.to_tensor(self.crop(image)), "label": label, "mask": sample_mask}
