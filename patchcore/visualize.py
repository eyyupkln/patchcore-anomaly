"""Draw a result on the photo of a part.

The photo keeps its own colours. An orange glow marks what is farther from the memory than a typical normal pixel, and
a red line surrounds everything that is farther than 99 % of the normal training pictures get anywhere.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation

GLOW = [(255, 190, 0), (255, 120, 0), (225, 20, 40)]  # at 0, 50 and 100 % of the colour range
LINE = (205, 20, 30)


def normalize_map(amap: np.ndarray, vmin: float | None = None, vmax: float | None = None) -> np.ndarray:
    vmin = float(amap.min()) if vmin is None else vmin
    vmax = float(amap.max()) if vmax is None else vmax
    return np.clip((amap - vmin) / max(vmax - vmin, 1e-8), 0, 1)


def grey_map(amap: np.ndarray, vmin: float, vmax: float) -> Image.Image:
    """The anomaly map as a grey picture for the web page: 0 is a typical normal pixel, 100 lies on the red line."""
    return Image.fromarray(np.clip(100 * (amap - vmin) / (vmax - vmin), 0, 255).round().astype(np.uint8))


def overlay(photo: np.ndarray, amap: np.ndarray, vmin: float | None = None, vmax: float | None = None) -> np.ndarray:
    """Mark the anomaly map on an (H, W, 3) uint8 photo of the same area, which may have more pixels than the map.

    ``vmin`` and ``vmax`` are the ends of the colour range (config.map_min and map_max). Models without calibration
    have none: there the glow is relative to the picture itself, and no line is drawn.
    """
    height, width = photo.shape[:2]
    amap = np.asarray(Image.fromarray(amap.astype(np.float32)).resize((width, height), Image.Resampling.BILINEAR))
    level = normalize_map(amap, vmin, vmax)
    marked = np.zeros(level.shape, bool) if vmax is None else amap >= vmax
    strength = np.where(marked, 0.28, 0.55 * level**2)[..., None]  # weaker inside the line: the defect stays visible
    glow = np.stack([np.interp(level, [0, 0.5, 1], channel) for channel in zip(*GLOW, strict=True)], axis=-1)
    drawing = photo * (1 - strength) + glow * strength
    if marked.any():
        thickness = max(1, round(width / 150))
        line = binary_dilation(marked, iterations=thickness) & ~marked
        rim = binary_dilation(marked, iterations=2 * thickness) & ~line & ~marked
        drawing[rim] = 0.45 * drawing[rim] + 0.55 * 255  # a white rim keeps the line visible on red parts
        drawing[line] = LINE
    return drawing.round().astype(np.uint8)


def save_panel(path: str | Path, photo: np.ndarray, mask: np.ndarray, amap: np.ndarray, score: float,
               threshold: float | None, vmin: float | None = None, vmax: float | None = None, side: int = 336) -> None:
    """Save photo | ground truth | result side by side, with the score and the verdict as a caption."""
    verdict = "" if threshold is None else (" (defect)" if score >= threshold else " (ok)")
    columns = [("input", photo), ("ground truth", (255 * mask).astype(np.uint8)),
               (f"score {score:.2f}{verdict}", overlay(photo, amap, vmin, vmax))]
    gap, top = 12, 40
    panel = Image.new("RGB", (len(columns) * (side + gap) - gap, top + side), "white")
    draw, font = ImageDraw.Draw(panel), ImageFont.load_default(26)
    for i, (caption, picture) in enumerate(columns):
        left = i * (side + gap)
        panel.paste(Image.fromarray(picture).resize((side, side), Image.Resampling.LANCZOS), (left, top))
        draw.text((left, 2), caption, fill="#4d4d4d", font=font)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    panel.save(path, quality=88)
