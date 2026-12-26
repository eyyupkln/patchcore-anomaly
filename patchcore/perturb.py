"""Image corruptions for the robustness study.

Each corruption mimics something that changes on a real production line after the
normal reference images were taken. Applied to *test* images only (normal and
defective alike); the model and its threshold stay as they were trained.

Levels are defined at the model's input resolution: MVTecDataset resizes every image
(to 256 px on the shorter side by default) *before* corrupting it, so e.g. a blur of 2 px
means 2 px in what the network sees, for every category.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

# kind -> (mild, strong) level and what it simulates
PERTURBATIONS: dict[str, tuple[tuple[float, float], str]] = {
    "brightness": ((1.2, 1.5), "brighter lighting (factor)"),
    "blur": ((1.0, 2.0), "camera out of focus (Gaussian sigma, px)"),
    "noise": ((0.02, 0.05), "sensor noise (std, fraction of 255)"),
    "rotation": ((3.0, 10.0), "part misaligned (degrees)"),
    "jpeg": ((50.0, 20.0), "image compression (JPEG quality)"),
}


def perturb(image: Image.Image, mask: Image.Image | None, kind: str, level: float,
            seed: int = 0) -> tuple[Image.Image, Image.Image | None]:
    """Apply one corruption. Geometric ones (rotation) move the ground-truth mask too."""
    image = image.convert("RGB")
    if kind == "brightness":
        return ImageEnhance.Brightness(image).enhance(level), mask
    if kind == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=level)), mask
    if kind == "noise":
        rng = np.random.default_rng(seed)
        arr = np.asarray(image, dtype=np.float32) + rng.normal(0, 255 * level, (image.height, image.width, 3))
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), mask
    if kind == "rotation":
        # Fill the uncovered corners with the median border colour instead of black.
        arr = np.asarray(image)
        border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
        fill = tuple(int(v) for v in np.median(border, axis=0))
        rotated = image.rotate(level, resample=Image.Resampling.BILINEAR, fillcolor=fill)
        rotated_mask = None if mask is None else mask.rotate(level, resample=Image.Resampling.NEAREST, fillcolor=0)
        return rotated, rotated_mask
    if kind == "jpeg":
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=int(level))
        buf.seek(0)
        return Image.open(buf).convert("RGB"), mask
    raise ValueError(f"unknown perturbation {kind!r}; choose from {sorted(PERTURBATIONS)}")
