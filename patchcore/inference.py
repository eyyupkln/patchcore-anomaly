"""Single-image inference shared by the demo, the API and predict.py (no UI code, so it can be tested)."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from PIL import Image
from torchvision import transforms as T

from .data import IMAGENET_MEAN, IMAGENET_STD, to_rgb
from .model import PatchCore
from .visualize import overlay

# The shorter side is scaled to 256 px, so the longer one grows with the aspect ratio: a 60000 x 4 px file
# of 1 KB would become a 2.7 GB image. No photo of a part looks like that, and only the central square is
# analysed anyway.
MAX_ASPECT_RATIO = 20


class UnsupportedImage(ValueError):
    """The image is damaged, or cannot be analysed."""


@dataclass
class Analysis:
    score: float
    is_defect: bool | None       # None when the model has no calibrated threshold
    anomaly_map: np.ndarray      # (crop, crop) float32
    image: np.ndarray            # (crop, crop, 3) uint8: exactly what the model saw
    heatmap: np.ndarray          # (crop, crop, 3) uint8 overlay
    seconds: float


def analyze(model: PatchCore, image: Image.Image) -> Analysis:
    cfg = model.config
    if max(image.size) > MAX_ASPECT_RATIO * min(image.size):
        raise UnsupportedImage(f"the image is {image.width} x {image.height} px; its longer side may be at most "
                               f"{MAX_ASPECT_RATIO} times the shorter one")
    try:
        # EXIF orientation and 16-bit / float images are handled like in the training data loader.
        rgb = to_rgb(image)  # also decodes the file, if that has not happened yet
    except Exception as exc:  # damaged files make Pillow raise almost any type, e.g. SyntaxError or struct.error
        raise UnsupportedImage(f"the image file is damaged ({exc})") from exc
    # Same geometry as training (resize shorter side, centre crop), so the map lines up with the pixels.
    cropped = T.Compose([T.Resize(cfg.image_size), T.CenterCrop(cfg.crop_size)])(rgb)
    x = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])(cropped).unsqueeze(0)

    start = time.perf_counter()
    scores, maps = model.predict(x)
    seconds = time.perf_counter() - start

    score = float(scores[0])
    amap = maps[0].numpy()
    shown = np.asarray(cropped)
    return Analysis(
        score=score,
        is_defect=None if cfg.threshold is None else score >= cfg.threshold,
        anomaly_map=amap,
        image=shown,
        heatmap=overlay(shown, amap, cfg.map_min, cfg.map_max),
        seconds=seconds,
    )
