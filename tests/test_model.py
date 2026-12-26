"""The method itself, compared with the paper and with the authors' code."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from conftest import N_TRAIN, SIZE
from PIL import Image, ImageFilter

from patchcore import MVTecDataset, PatchCore, PatchCoreConfig
from patchcore.coreset import greedy_coreset
from patchcore.inference import analyze
from patchcore.metrics import image_auroc


def test_coreset_covers_rare_patches_and_takes_none_twice():
    """Most patches of a picture with an empty background are equal; a few rare ones lie far away."""
    features = torch.cat([torch.ones(300, 200), torch.randn(20, 200) + 50])
    chosen = greedy_coreset(features, 100).tolist()
    assert len(set(chosen)) == 100 and set(range(300, 320)) <= set(chosen)


def test_features_follow_the_published_pipeline():
    """The authors reduce every 3x3 window of a layer to 1024 numbers, stack the layers and reduce the stack to 1024."""
    model = PatchCore(PatchCoreConfig(pretrained=False), device="cpu")  # WideResNet-50
    feats, published = {"layer2": torch.rand(1, 512, 28, 28), "layer3": torch.rand(1, 1024, 14, 14)}, []
    for layer in feats.values():
        windows = F.unfold(layer, kernel_size=3, padding=1).transpose(1, 2)
        pooled = F.adaptive_avg_pool1d(windows, 1024).transpose(1, 2).unflatten(2, layer.shape[-2:])
        published.append(F.interpolate(pooled, size=(28, 28), mode="bilinear", align_corners=False))
    published = F.adaptive_avg_pool1d(torch.cat(published, dim=1).flatten(2).transpose(1, 2), 1024)
    ours = model.aggregate(feats)
    assert ours.shape == published.shape == (1, 28 * 28, 1024)
    assert torch.allclose(ours[..., 512:], published[..., 512:], atol=1e-5)  # layer3
    # layer2: their pooling counts the centre of the window twice (0.2 instead of 1/9), ours is the plain mean
    window = torch.tensor([[1, 1, 1], [1, 2, 1], [1, 1, 1]]).expand(512, 1, 3, 3) / 10
    theirs = F.conv2d(feats["layer2"], window, padding=1, groups=512)
    assert torch.allclose(theirs.flatten(2).transpose(1, 2), published[..., :512], atol=1e-5)
    assert torch.allclose(ours[..., :512], F.avg_pool2d(feats["layer2"], 3, 1, 1).flatten(2).transpose(1, 2))


def test_image_score_follows_the_formula_of_the_paper(fitted, test_batch):
    """Eq. 7, written out picture by picture in double precision."""
    pictures, bank = test_batch["image"], fitted.memory_bank.double()
    patches = fitted.embed(pictures)[0].double().view(len(pictures), -1, bank.shape[1])
    expected = []
    for features in patches:
        distances, nearest = torch.cdist(features, bank).min(dim=1)
        worst = distances.argmax()
        neighbours = torch.cdist(bank[nearest[worst]][None], bank)[0].argsort()[:9]
        to_neighbours = torch.linalg.norm(features[worst] - bank[neighbours], dim=1).exp()
        expected.append(float(distances[worst] * (1 - to_neighbours[0] / to_neighbours.sum())))
    # Processors round differently, and then two nearly equal neighbours can change places: up to 0.3 %.
    # One neighbour too few would change the scores by 2 %.
    assert fitted.predict(pictures)[0].tolist() == pytest.approx(expected, rel=0.01)


def test_defects_are_found_and_located_with_a_threshold_from_good_parts(fitted, test_batch):
    cfg, defective = fitted.config, test_batch["label"].bool()
    assert cfg.calibration["n_images"] == N_TRAIN and cfg.calibration["folds"] == 5
    assert cfg.calibration["normal_score_mean"] < cfg.threshold <= cfg.calibration["normal_score_max"]
    scores, maps = fitted.predict(test_batch["image"])
    assert image_auroc(defective.numpy(), scores.numpy()) == 1.0 and (scores[defective] >= cfg.threshold).all()
    inside = test_batch["mask"][:, 0].bool()
    assert (maps[inside] > 2 * cfg.map_max).float().mean() > 0.9 and maps[~defective].max() < 1.5 * cfg.map_max


def test_saved_model_scores_the_same_and_knows_where_its_patches_come_from(fitted, fake_mvtec, test_batch, tmp_path):
    fitted.save(tmp_path / "m.pt")
    loaded = PatchCore.load(tmp_path / "m.pt", device="cpu")
    assert torch.allclose(loaded.predict(test_batch["image"])[0], fitted.predict(test_batch["image"])[0], rtol=1e-2)
    assert loaded.config == fitted.config
    train = MVTecDataset(fake_mvtec, "widget", "train", SIZE, SIZE)
    patches = loaded.embed(torch.stack([sample["image"] for sample in train]))[0]
    assert torch.allclose(patches[loaded.memory_source], loaded.memory_bank, atol=1e-3)


def test_threshold_is_dropped_when_the_scores_change(model_dir):
    """It was calibrated on re-weighted scores."""
    assert PatchCore.load(model_dir / "widget.pt", device="cpu", num_neighbors=1).config.threshold is None


def test_picture_out_of_focus_gives_a_drift_warning(fitted, fake_mvtec):
    with Image.open(fake_mvtec / "widget" / "train" / "good" / "000.png") as sharp:
        assert analyze(fitted, sharp).drift_warning is False
        assert analyze(fitted, sharp.filter(ImageFilter.GaussianBlur(3))).drift_warning is True
