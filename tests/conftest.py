"""Builds a tiny fake MVTec category so tests run on CPU without the real dataset."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SIZE = 96


def texture(rng: np.random.Generator) -> np.ndarray:
    """A regular stripe pattern with mild noise — the 'normal' product."""
    x = np.arange(SIZE)
    stripes = (np.sin(x / 3.0)[None, :] * 60 + 128).repeat(SIZE, 0)
    img = stripes[..., None].repeat(3, -1) + rng.normal(0, 4, (SIZE, SIZE, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


def add_defect(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    img = img.copy()
    mask = np.zeros((SIZE, SIZE), np.uint8)
    img[30:50, 40:60] = (255, 0, 0)
    mask[30:50, 40:60] = 255
    return img, mask


@pytest.fixture(scope="session")
def fake_mvtec(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("mvtec")
    cat = root / "widget"
    rng = np.random.default_rng(0)
    for split, defect, n in [("train", "good", 8), ("test", "good", 4), ("test", "scratch", 4)]:
        d = cat / split / defect
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            img = texture(rng)
            if defect != "good":
                img, mask = add_defect(img)
                gt = cat / "ground_truth" / defect
                gt.mkdir(parents=True, exist_ok=True)
                Image.fromarray(mask).save(gt / f"{i:03d}_mask.png")
            Image.fromarray(img).save(d / f"{i:03d}.png")
    return root
