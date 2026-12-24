from __future__ import annotations

import io

import numpy as np
import pytest
from conftest import SIZE
from PIL import Image

from patchcore import MVTecDataset
from patchcore.perturb import PERTURBATIONS, perturb


def test_dataset_layout(fake_mvtec):
    train = MVTecDataset(fake_mvtec, "widget", "train", SIZE, SIZE)
    test = MVTecDataset(fake_mvtec, "widget", "test", SIZE, SIZE)
    assert len(train) == 10 and len(test) == 8
    sample = test[len(test) - 1]
    assert sample["image"].shape == (3, SIZE, SIZE)
    assert sample["label"] == 1 and sample["mask"].sum() > 0


def test_missing_split_has_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="README"):
        MVTecDataset(tmp_path, "bottle", "train")


def _image_and_mask() -> tuple[Image.Image, Image.Image]:
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))
    mask = np.zeros((64, 64), np.uint8)
    mask[10:20, 40:50] = 255
    return img, Image.fromarray(mask)


@pytest.mark.parametrize("kind", sorted(PERTURBATIONS))
@pytest.mark.parametrize("severity", [0, 1])
def test_every_perturbation_changes_the_image_but_keeps_its_size(kind, severity):
    img, mask = _image_and_mask()
    level = PERTURBATIONS[kind][0][severity]
    out, out_mask = perturb(img, mask, kind, level, seed=1)
    assert out.size == img.size and out.mode == "RGB"
    assert not np.array_equal(np.asarray(out), np.asarray(img))
    assert out_mask is not None and out_mask.size == mask.size


def test_rotation_moves_the_mask_and_other_corruptions_do_not():
    img, mask = _image_and_mask()
    _, rotated = perturb(img, mask, "rotation", 10.0)
    assert not np.array_equal(np.asarray(rotated), np.asarray(mask))
    for kind in ("brightness", "blur", "noise", "jpeg"):
        _, same = perturb(img, mask, kind, PERTURBATIONS[kind][0][1])
        assert np.array_equal(np.asarray(same), np.asarray(mask))


def test_noise_is_reproducible_per_seed():
    img, _ = _image_and_mask()
    a, _ = perturb(img, None, "noise", 0.05, seed=3)
    b, _ = perturb(img, None, "noise", 0.05, seed=3)
    c, _ = perturb(img, None, "noise", 0.05, seed=4)
    assert np.array_equal(np.asarray(a), np.asarray(b)) and not np.array_equal(np.asarray(a), np.asarray(c))


def test_unknown_perturbation_is_rejected():
    img, _ = _image_and_mask()
    with pytest.raises(ValueError):
        perturb(img, None, "fog", 1.0)


def test_dataset_applies_perturbation(fake_mvtec):
    clean = MVTecDataset(fake_mvtec, "widget", "test", SIZE, SIZE)[0]["image"]
    bright = MVTecDataset(fake_mvtec, "widget", "test", SIZE, SIZE, perturbation=("brightness", 1.5))[0]["image"]
    assert bright.mean() > clean.mean()


# ------------------------------------------------------------------ regression tests (1.2 review)
def test_loader_without_corruption_matches_the_reference_transform(fake_mvtec):
    from patchcore.data import image_transform

    ds = MVTecDataset(fake_mvtec, "widget", "test", 80, 64)
    for i, (path, *_) in enumerate(ds.samples):
        assert np.array_equal(ds[i]["image"].numpy(), image_transform(80, 64)(Image.open(path).convert("RGB")).numpy())


def test_corruption_is_applied_at_model_resolution(tmp_path):
    """A 2 px blur must be visible to the model, not averaged away by downscaling a 1024 px image."""
    from patchcore.data import image_transform

    # Stripes with a 32 px period at 1024 px = 8 px at the 256 px model input: detail the model sees.
    stripes = 128 + 100 * np.sin(2 * np.pi * np.arange(1024) / 32)
    big = np.repeat(np.tile(stripes, (1024, 1))[..., None], 3, axis=2).astype(np.uint8)
    d = tmp_path / "part" / "test" / "good"
    d.mkdir(parents=True)
    Image.fromarray(big).save(d / "000.png")
    clean = MVTecDataset(tmp_path, "part", "test")[0]["image"]
    ours = MVTecDataset(tmp_path, "part", "test", perturbation=("blur", 2.0))[0]["image"]
    native, _ = perturb(Image.fromarray(big), None, "blur", 2.0)
    blurred_before_resize = image_transform()(native)
    assert (ours - clean).abs().mean() > 2 * (blurred_before_resize - clean).abs().mean()


def test_defect_without_mask_is_an_error(fake_mvtec, tmp_path):
    import shutil

    shutil.copytree(fake_mvtec / "widget", tmp_path / "widget")
    next((tmp_path / "widget" / "ground_truth" / "scratch").glob("*.png")).unlink()
    with pytest.raises(FileNotFoundError, match="mask"):
        MVTecDataset(tmp_path, "widget", "test")


def test_to_rgb_rescales_16_bit_and_float_images():
    from patchcore.data import to_rgb

    ramp = np.tile(np.linspace(0, 65535, 256), (8, 1)).astype(np.uint16)
    rgb = np.asarray(to_rgb(Image.fromarray(ramp)))
    assert rgb.shape == (8, 256, 3) and rgb.max() == 255 and rgb.min() == 0
    assert abs(int(rgb[0, 128, 0]) - 128) <= 1  # mid-grey stays mid-grey instead of clipping to white

    floats = np.asarray(to_rgb(Image.fromarray(np.full((4, 4), 0.5, np.float32))))
    assert np.all(floats == 128)


def test_to_rgb_applies_exif_orientation():
    from patchcore.data import to_rgb

    img = Image.new("RGB", (40, 20))
    exif = Image.Exif()
    exif[0x0112] = 6  # "rotate 90 CW", as phones write it
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    assert to_rgb(Image.open(buf)).size == (20, 40)
