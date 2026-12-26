"""Shared fixtures: a tiny synthetic product in the layout of MVTec AD, and a model fitted on it (CPU, seconds)."""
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

SIZE = 96  # pixels per side of the pictures, and of what the model sees
N_TRAIN = 10


def run(*args) -> subprocess.CompletedProcess:
    """Run a script as on a Turkish Windows console: output in cp1254, and opening a text file without naming its
    encoding is an error, because the default differs from system to system."""
    env = {**os.environ, "PYTHONIOENCODING": "cp1254", "PYTHONWARNDEFAULTENCODING": "1",
           "PYTHONWARNINGS": "error::EncodingWarning:__main__"}
    return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=env, capture_output=True, encoding="cp1254")


@pytest.fixture(scope="session")
def fake_mvtec(tmp_path_factory) -> Path:
    """The product "widget": grey stripes with a little noise. Its defects are red squares."""
    root, rng = tmp_path_factory.mktemp("mvtec"), np.random.default_rng(0)
    stripes = 128 + 60 * np.sin(np.arange(SIZE) / 3)[None, :, None]
    mask = np.zeros((SIZE, SIZE), np.uint8)
    mask[30:50, 40:60] = 255
    folders = {"train/good": N_TRAIN, "test/good": 4, "test/scratch": 4, "ground_truth/scratch": 4,
               "train/scratch": 1}  # got there by mistake; the model must not learn it
    for folder, n in folders.items():
        (root / "widget" / folder).mkdir(parents=True)
        for i in range(n):
            picture = (stripes + rng.normal(0, 4, (SIZE, SIZE, 3))).clip(0, 255).astype(np.uint8)
            if folder.endswith("scratch"):
                picture[mask > 0] = 255, 0, 0
            truth = folder.startswith("ground_truth")
            name = f"{i:03d}_mask.png" if truth else f"{i:03d}.png"
            Image.fromarray(mask if truth else picture).save(root / "widget" / folder / name)
    return root


@pytest.fixture(scope="session")
def fitted(fake_mvtec) -> PatchCore:
    model = PatchCore(PatchCoreConfig(backbone="resnet18", pretrained=False, coreset_ratio=0.25, image_size=SIZE,
                                      crop_size=SIZE, blur_sigma=2.0), device="cpu")
    model.fit(DataLoader(MVTecDataset(fake_mvtec, "widget", "train", SIZE, SIZE), batch_size=4), progress=False)
    return model


@pytest.fixture(scope="session")
def test_batch(fake_mvtec) -> dict:
    """The four good parts, then the four defects."""
    return next(iter(DataLoader(MVTecDataset(fake_mvtec, "widget", "test", SIZE, SIZE), batch_size=8)))


@pytest.fixture(scope="session")
def model_dir(fitted, tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("models")
    fitted.save(folder / "widget.pt")
    return folder
