from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from conftest import N_TRAIN, SIZE, small_model
from torch.utils.data import DataLoader

from patchcore import MVTecDataset, PatchCore, PatchCoreConfig
from patchcore.coreset import greedy_coreset
from patchcore.metrics import image_auroc
from patchcore.model import channel_pool_matrix, checkpoint_info


# ----------------------------------------------------------------------------- coreset
def test_coreset_returns_unique_indices_of_requested_size():
    idx = greedy_coreset(torch.randn(500, 64), 50)
    assert idx.shape == (50,)
    assert len(set(idx.tolist())) == 50


def test_coreset_covers_isolated_cluster():
    # 400 points near the origin + 5 far-away points: k-center must pick a far one early.
    feats = torch.cat([torch.randn(400, 8) * 0.1, torch.randn(5, 8) * 0.1 + 50])
    idx = greedy_coreset(feats, 3, proj_dim=8)
    assert (idx >= 400).any()


# ---------------------------------------------------------------------------- features
@pytest.mark.parametrize("c_in, c_out", [(1536, 1024), (384, 384), (1000, 300), (7, 3)])
def test_pool_matrix_equals_adaptive_avg_pool(c_in, c_out):
    x = torch.randn(20, c_in)
    expected = F.adaptive_avg_pool1d(x.unsqueeze(1), c_out).squeeze(1)
    assert torch.allclose(x @ channel_pool_matrix(c_in, c_out), expected, atol=1e-6)


def _published_aggregation(feats: list[torch.Tensor], per_layer: int = 1024, out: int = 1024) -> torch.Tensor:
    """The feature pipeline of the authors' code, written out step by step: 3x3 windows, each layer
    pooled to ``per_layer`` dimensions, layers stacked, the stack pooled to ``out`` dimensions."""
    grid, parts = feats[0].shape[-2:], []
    for f in feats:
        b, _, h, w = f.shape
        windows = F.unfold(f, kernel_size=3, padding=1).transpose(1, 2)  # (B, h*w, C*9)
        pooled = F.adaptive_avg_pool1d(windows, per_layer).transpose(1, 2).reshape(b, per_layer, h, w)
        parts.append(F.interpolate(pooled, size=grid, mode="bilinear", align_corners=False))
    return F.adaptive_avg_pool1d(torch.cat(parts, dim=1).flatten(2).transpose(1, 2), out)


def test_balanced_features_follow_the_published_pipeline():
    model = PatchCore(PatchCoreConfig(pretrained=False), device="cpu")  # WideResNet-50, D = 1024
    feats = {"layer2": torch.rand(1, 512, 28, 28), "layer3": torch.rand(1, 1024, 14, 14)}
    got, ref = model.aggregate(feats), _published_aggregation(list(feats.values()))
    assert got.shape == ref.shape == (1, 28 * 28, 1024)
    assert torch.allclose(got[..., 512:], ref[..., 512:], atol=1e-5)  # layer3: 512 dimensions
    # layer2: the other 512. The joint pooling of the published code counts the centre patch twice.
    kernel = torch.full((512, 1, 3, 3), 0.1)
    kernel[..., 1, 1] = 0.2
    centre_weighted = F.conv2d(feats["layer2"], kernel, padding=1, groups=512).flatten(2).transpose(1, 2)
    assert torch.allclose(centre_weighted, ref[..., :512], atol=1e-5)
    plain = F.avg_pool2d(feats["layer2"], 3, 1, 1).flatten(2).transpose(1, 2)
    assert torch.equal(got[..., :512], plain)


def test_concat_features_pool_all_channels_together():
    """The features of this repo before 1.2; old checkpoints depend on them."""
    model = PatchCore(PatchCoreConfig(pretrained=False, aggregation="concat"), device="cpu")
    feats = {"layer2": torch.rand(1, 512, 28, 28), "layer3": torch.rand(1, 1024, 14, 14)}
    maps = [F.avg_pool2d(f, 3, 1, 1) for f in feats.values()]
    stacked = torch.cat([maps[0], F.interpolate(maps[1], size=(28, 28), mode="bilinear", align_corners=False)], dim=1)
    expected = F.adaptive_avg_pool1d(stacked.flatten(2).transpose(1, 2), 1024)
    assert torch.allclose(model.aggregate(feats), expected, atol=1e-5)


def test_unknown_aggregation_is_rejected():
    with pytest.raises(ValueError, match="balanced"):
        PatchCoreConfig(aggregation="sum")


def test_memory_bank_size(fitted):
    assert len(fitted.memory_bank) == int(N_TRAIN * 12 * 12 * 0.25)  # resnet18 layer2 grid on 96 px: 12 x 12
    assert fitted.memory_bank.shape[1] == 384                     # layer2 (128) + layer3 (256)


# --------------------------------------------------------------------------- inference
def test_predict_shapes_and_localisation(fitted, test_batch):
    pred = fitted.predict_detailed(test_batch["image"])
    assert pred.scores.shape == (8,) and pred.max_scores.shape == (8,)
    assert pred.anomaly_maps.shape == (8, SIZE, SIZE)

    # Even with random weights, the pasted red square must stand out.
    labels = test_batch["label"].numpy()
    assert image_auroc(labels, pred.scores.numpy()) == 1.0
    assert image_auroc(labels, pred.max_scores.numpy()) == 1.0
    defect_map, mask = pred.anomaly_maps[-1], test_batch["mask"][-1, 0].bool()
    assert defect_map[mask].mean() > defect_map[~mask].mean()


def test_reweighting_scales_max_score(fitted, test_batch):
    pred = fitted.predict_detailed(test_batch["image"])
    weights = pred.scores / pred.max_scores
    assert torch.all(weights > 0) and torch.all(weights < 1)


def test_reweighting_matches_paper_formula(fitted, test_batch):
    """Eq. 7 written out naively, image by image, must equal the vectorised version."""
    x = test_batch["image"][:3]
    pred = fitted.predict_detailed(x)
    emb, (b, h, w) = fitted.embed(x)
    emb = emb.view(b, h * w, -1)
    bank = fitted.memory_bank
    for i in range(b):
        d = torch.cdist(emb[i], bank)
        nn_d, nn_i = d.min(dim=1)
        p = int(nn_d.argmax())
        m_star = bank[nn_i[p]]
        neighbours = torch.cdist(m_star[None], bank)[0].argsort()[:9]
        dist = torch.stack([torch.linalg.norm(emb[i, p] - bank[j]) for j in neighbours])
        expected = nn_d[p] * (1 - torch.exp(dist[0]) / torch.exp(dist).sum())
        assert float(pred.scores[i]) == pytest.approx(float(expected), rel=1e-4)


def test_reweighting_disabled_equals_max(fitted, test_batch):
    fitted.config.num_neighbors = 1
    try:
        pred = fitted.predict_detailed(test_batch["image"])
    finally:
        fitted.config.num_neighbors = 9
    assert torch.equal(pred.scores, pred.max_scores)


def test_unfitted_model_raises():
    with pytest.raises(RuntimeError):
        small_model().predict(torch.randn(1, 3, SIZE, SIZE))


# ------------------------------------------------------------------------- calibration
def test_calibration_uses_only_normal_training_images(fitted, test_batch):
    cfg = fitted.config
    assert fitted.is_calibrated
    assert cfg.calibration["n_images"] == N_TRAIN and cfg.calibration["folds"] == 5
    # The threshold is a high quantile of out-of-fold *normal* scores ...
    assert cfg.calibration["normal_score_mean"] < cfg.threshold <= cfg.calibration["normal_score_max"]
    # ... and still separates the synthetic defects from the good parts.
    scores = fitted.predict(test_batch["image"])[0]
    labels = test_batch["label"].bool()
    assert torch.all(scores[labels] >= cfg.threshold)
    assert cfg.map_min < cfg.map_max


def test_calibration_is_skipped_when_disabled_or_too_few_images(fake_mvtec):
    data = MVTecDataset(fake_mvtec, "widget", "train", SIZE, SIZE)
    off = small_model(calibration_folds=0)
    off.fit(DataLoader(data, batch_size=4), progress=False)
    assert not off.is_calibrated and off.config.threshold is None

    few = small_model(calibration_folds=5)
    few.fit(DataLoader(torch.utils.data.Subset(data, [0, 1, 2]), batch_size=4), progress=False)
    assert not few.is_calibrated


# ------------------------------------------------------------------------- persistence
def test_save_load_roundtrip_and_overrides(fitted, tmp_path):
    x = torch.randn(2, 3, SIZE, SIZE)
    s1, _ = fitted.predict(x)
    fitted.save(tmp_path / "m.pt")
    loaded = PatchCore.load(tmp_path / "m.pt", device="cpu")
    s2, _ = loaded.predict(x)
    assert torch.allclose(s1, s2, rtol=1e-2)
    assert loaded.is_calibrated and loaded.config.threshold == fitted.config.threshold
    assert PatchCore.load(tmp_path / "m.pt", device="cpu", num_neighbors=1).config.num_neighbors == 1


def test_v1_checkpoint_without_num_neighbors_loads_as_max_scoring(fitted, tmp_path):
    fitted.save(tmp_path / "v1.pt")
    ckpt = torch.load(tmp_path / "v1.pt", weights_only=True)
    for key in ("num_neighbors", "aggregation", "calibration", "calibration_folds", "calibration_quantile"):
        del ckpt["config"][key]
    torch.save(ckpt, tmp_path / "v1.pt")
    model = PatchCore.load(tmp_path / "v1.pt", device="cpu")
    assert model.config.num_neighbors == 1 and not model.is_calibrated
    assert model.config.aggregation == "concat"  # the features its memory bank was built from


# ------------------------------------------------------------------ regression tests (1.2 review)
def test_calibration_runs_exactly_the_configured_number_of_folds(fake_mvtec, monkeypatch):
    """6 images in 5 folds: torch.chunk would silently give 3 folds; tensor_split gives 5."""
    data = torch.utils.data.Subset(MVTecDataset(fake_mvtec, "widget", "train", SIZE, SIZE), range(6))
    model = small_model(calibration_folds=5)
    calls = []
    original = model._coreset
    monkeypatch.setattr(model, "_coreset", lambda bank, progress=False: calls.append(len(bank)) or original(bank))
    model.fit(DataLoader(data, batch_size=4), progress=False)
    assert len(calls) == 1 + 5  # final memory bank + one bank per fold
    assert model.config.calibration["folds"] == 5


def test_models_share_one_frozen_backbone(fitted, tmp_path):
    """One private copy per category made a service with 15 categories run out of memory."""
    fitted.save(tmp_path / "m.pt")
    a, b = (PatchCore.load(tmp_path / "m.pt", device="cpu") for _ in range(2))
    assert a.extractor is b.extractor and a.memory_bank is not b.memory_bank
    a.train()  # must not switch the shared BatchNorm layers to batch statistics
    assert not any(m.training for m in b.extractor.modules())


def test_checkpoint_info_matches_the_loaded_model(fitted, tmp_path):
    fitted.save(tmp_path / "m.pt")
    config, bank_size = checkpoint_info(tmp_path / "m.pt")
    assert config == fitted.config and bank_size == len(fitted.memory_bank)


def test_fit_on_empty_loader_is_a_clear_error(fake_mvtec):
    empty = torch.utils.data.Subset(MVTecDataset(fake_mvtec, "widget", "train", SIZE, SIZE), [])
    with pytest.raises(ValueError, match="no images"):
        small_model().fit(DataLoader(empty, batch_size=4), progress=False)


def test_saving_an_unfitted_model_is_a_clear_error(tmp_path):
    with pytest.raises(RuntimeError, match="fit"):
        small_model().save(tmp_path / "m.pt")
