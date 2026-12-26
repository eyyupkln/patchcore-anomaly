from __future__ import annotations

import io

import numpy as np
from PIL import Image
from torchvision import transforms as T

from patchcore import MVTecDataset
from patchcore.data import IMAGENET_MEAN, IMAGENET_STD, model_view, to_rgb
from patchcore.perturb import PERTURBATIONS, perturb


def test_dataset_follows_the_geometry_of_the_paper(fake_mvtec):
    """Shorter side to 256 px, then the central 224 px; here with smaller numbers."""
    paper = T.Compose([T.Resize(80), T.CenterCrop(64), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    test = MVTecDataset(fake_mvtec, "widget", "test", 80, 64)
    assert [sample["label"] for sample in test] == 4 * [0] + 4 * [1]
    for (path, *_), sample in zip(test.samples, test, strict=True):
        assert sample["image"].equal(paper(Image.open(path)))
        assert bool(sample["mask"].any()) == bool(sample["label"])


def test_full_image_keeps_a_defect_that_the_central_crop_cuts_off():
    picture = np.zeros((180, 320, 3), np.uint8)
    picture[80:100, 5:25] = 255  # at the left edge of a 16:9 picture
    assert not np.asarray(model_view(Image.fromarray(picture), 256, 224)).any()
    assert np.asarray(model_view(Image.fromarray(picture), 256, 224, full_image=True)).any()


def test_corruptions_change_the_picture_and_only_rotation_moves_the_mask():
    picture = Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8))
    mask = Image.new("L", (64, 64))
    mask.paste(255, (40, 10, 50, 20))
    for kind, (levels, _) in PERTURBATIONS.items():
        for level in levels:
            corrupted, moved = perturb(picture, mask, kind, level)
            assert corrupted.size == picture.size and corrupted.tobytes() != picture.tobytes()
            assert (moved.tobytes() != mask.tobytes()) == (kind == "rotation")


def test_16_bit_pictures_and_rotated_phone_photos_are_read_correctly():
    grey = np.tile(np.arange(256, dtype=np.uint8), (8, 1))
    assert (np.asarray(to_rgb(Image.fromarray(grey.astype(np.uint16) * 257))) == grey[..., None]).all()
    exif, photo = Image.Exif(), io.BytesIO()
    exif[0x0112] = 6  # "turn by 90 degrees"
    Image.new("RGB", (40, 20)).save(photo, "JPEG", exif=exif)
    assert to_rgb(Image.open(photo)).size == (20, 40)
