"""Single-image inference shared by the API and predict.py."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from PIL import Image
from torchvision import transforms as T

from .data import IMAGENET_MEAN, IMAGENET_STD, model_view, to_rgb
from .model import PatchCore, PatchCoreConfig
from .visualize import overlay

# The shorter side is scaled to 256 px, so the longer one grows with the aspect ratio: a 60000 x 4 px file
# of 1 KB would become a 2.7 GB image. No photo of a part looks like that.
MAX_ASPECT_RATIO = 20
# The share of its overall distance that a picture is forgiven, see overall_distance. Not all of it, because a defect
# lifts the median a little itself. Between 0.8 and 1.1, little changes.
FORGIVEN = 0.9


class UnsupportedImage(ValueError):
    """The image is damaged, or cannot be analysed."""


@dataclass
class Analysis:
    score: float
    is_defect: bool | None       # None when the model has no calibrated threshold
    anomaly_map: np.ndarray      # (crop, crop) float32
    heatmap: np.ndarray | None   # (2 crop, 2 crop, 3) uint8: the result on a sharper version of the same picture
    seconds: float
    drift_warning: bool | None   # the picture as a whole looks unfamiliar; None for models without this check
    raw_score: float             # the score without the correction that ``relative`` makes


def overall_distance(anomaly_map: np.ndarray, cfg: PatchCoreConfig) -> float:
    """How far the picture as a whole is from the memory, beyond what is normal for good parts.

    A picture with too few pixels is soft everywhere once it is enlarged. Then every patch is far from the memory, which
    comes from sharp pictures, and good parts are rejected. A defect still stands out from the rest of its picture.
    """
    if not cfg.is_calibrated:
        return 0.0  # without a calibration, nobody knows what is normal
    excess = float(np.median(anomaly_map)) ** 2 - cfg.map_min ** 2  # map_min: the median of good pictures
    return math.sqrt(FORGIVEN * max(0.0, excess))


def remove_overall(distances: np.ndarray | float, overall: float) -> np.ndarray | float:
    """What stands out from the rest of the picture. A defect moves a patch in another direction than missing detail
    does, so the two add up like the sides of a right-angled triangle: the squares are subtracted, not the distances."""
    return np.sqrt(np.maximum(0.0, np.square(distances) - overall ** 2))


def analyze(model: PatchCore, image: Image.Image, draw: bool = True, cropped: bool = False,
            relative: bool = False) -> Analysis:
    """Inspect one picture. Without ``draw`` there is no heatmap, which saves time, above all on large pictures.
    ``cropped``: the picture already shows only the area that the model inspects, so nothing more is cut off.
    ``relative``: judge only what stands out from the rest of the picture. This is for pictures with too few pixels, and
    only if they surely show the product: anything else could pass as well."""
    cfg = model.config
    whole = cfg.full_image or cropped
    if max(image.size) > MAX_ASPECT_RATIO * min(image.size):
        raise UnsupportedImage(f"the image is {image.width} x {image.height} px; its longer side may be at most "
                               f"{MAX_ASPECT_RATIO} times the shorter one")
    try:
        # EXIF orientation and 16-bit / float images are handled like in the training data loader.
        rgb = to_rgb(image)  # also decodes the file, if that has not happened yet
    except Exception as exc:  # damaged files make Pillow raise almost any type, e.g. SyntaxError or struct.error
        raise UnsupportedImage(f"the image file is damaged ({exc})") from exc
    # Same geometry as training, so the map lines up with the pixels.
    to_tensor = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    x = to_tensor(model_view(rgb, cfg.image_size, cfg.crop_size, whole)).unsqueeze(0)

    start = time.perf_counter()
    pred = model.predict_detailed(x)
    seconds = time.perf_counter() - start

    amap = pred.anomaly_maps[0].numpy()
    score = raw_score = float(pred.scores[0])
    overall = overall_distance(amap, cfg) if relative else 0.0
    if overall:
        score, amap = float(remove_overall(raw_score, overall)), remove_overall(amap, overall)
    heatmap = None
    if draw:
        sharper = np.asarray(model_view(rgb, cfg.image_size, cfg.crop_size, whole, scale=2))
        heatmap = overlay(sharper, amap, cfg.map_min, cfg.map_max)
    return Analysis(
        score=score,
        is_defect=None if cfg.threshold is None else score >= cfg.threshold,
        anomaly_map=amap,
        heatmap=heatmap,
        seconds=seconds,
        drift_warning=None if cfg.drift_limit is None else float(pred.drift[0]) > cfg.drift_limit,
        raw_score=raw_score,
    )
