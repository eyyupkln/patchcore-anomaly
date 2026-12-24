"""Shared fixtures: a tiny synthetic MVTec category and a model fitted on it (CPU, seconds)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from patchcore import MVTecDataset, PatchCore, PatchCoreConfig  # noqa: E402

SIZE = 96          # synthetic image size; also used as resize/crop size in the tests
N_TRAIN = 10


def run(*args: str) -> subprocess.CompletedProcess:
    """Run a script of this repo under the conditions of a Turkish Windows console.

    Output is encoded as cp1254, so printing a character that code page lacks fails, and so does reading
    or writing a text file without an explicit encoding (PEP 597), whose default differs per system.
    """
    env = {**os.environ, "PYTHONIOENCODING": "cp1254", "PYTHONWARNDEFAULTENCODING": "1",
           "PYTHONWARNINGS": "error::EncodingWarning:__main__"}
    return subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True, encoding="cp1254")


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


def damaged_png(path: Path) -> bytes:
    """The PNG with a wrong chunk length, as after a bad copy: it opens, but decoding it fails."""
    data = bytearray(path.read_bytes())
    i = data.index(b"IDAT") - 4
    data[i:i + 4] = (int.from_bytes(data[i:i + 4], "big") // 2).to_bytes(4, "big")
    return bytes(data)


@pytest.fixture(scope="session")
def fake_mvtec(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("mvtec")
    cat = root / "widget"
    rng = np.random.default_rng(0)
    for split, defect, n in [("train", "good", N_TRAIN), ("test", "good", 4), ("test", "scratch", 4)]:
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


def small_model(**kwargs) -> PatchCore:
    cfg = PatchCoreConfig(backbone="resnet18", pretrained=False, coreset_ratio=0.25,
                          image_size=SIZE, crop_size=SIZE, blur_sigma=2.0, **kwargs)
    return PatchCore(cfg, device="cpu")


@pytest.fixture(scope="session")
def fitted(fake_mvtec) -> PatchCore:
    model = small_model()
    model.fit(DataLoader(MVTecDataset(fake_mvtec, "widget", "train", SIZE, SIZE), batch_size=4), progress=False)
    return model


@pytest.fixture(scope="session")
def test_batch(fake_mvtec) -> dict:
    test = MVTecDataset(fake_mvtec, "widget", "test", SIZE, SIZE)
    return next(iter(DataLoader(test, batch_size=len(test))))


@pytest.fixture(scope="session")
def model_dir(fitted, tmp_path_factory) -> Path:
    """A models/ folder with one calibrated checkpoint, as train.py would write it."""
    d = tmp_path_factory.mktemp("models")
    fitted.save(d / "widget.pt")
    return d
