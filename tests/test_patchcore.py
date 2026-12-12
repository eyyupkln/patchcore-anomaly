from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from patchcore import MVTecDataset, PatchCore, PatchCoreConfig
from patchcore.coreset import greedy_coreset
from patchcore.metrics import best_f1_threshold, image_auroc

ROOT = Path(__file__).resolve().parents[1]
IMG, CROP = 96, 96


def small_model() -> PatchCore:
    cfg = PatchCoreConfig(backbone="resnet18", pretrained=False, coreset_ratio=0.25,
                          image_size=IMG, crop_size=CROP, blur_sigma=2.0)
    torch.manual_seed(0)
    return PatchCore(cfg, device="cpu")


def test_coreset_returns_unique_indices_of_requested_size():
    feats = torch.randn(500, 64)
    idx = greedy_coreset(feats, 50)
    assert idx.shape == (50,)
    assert len(set(idx.tolist())) == 50


def test_coreset_covers_isolated_cluster():
    # 400 points near the origin + 5 far-away points: k-center must pick a far one early.
    feats = torch.cat([torch.randn(400, 8) * 0.1, torch.randn(5, 8) * 0.1 + 50])
    idx = greedy_coreset(feats, 3, proj_dim=8)
    assert (idx >= 400).any()


def test_dataset_layout(fake_mvtec):
    train = MVTecDataset(fake_mvtec, "widget", "train", IMG, CROP)
    test = MVTecDataset(fake_mvtec, "widget", "test", IMG, CROP)
    assert len(train) == 8 and len(test) == 8
    sample = test[len(test) - 1]
    assert sample["image"].shape == (3, CROP, CROP)
    assert sample["label"] == 1 and sample["mask"].sum() > 0


def test_fit_predict_shapes_and_localisation(fake_mvtec):
    model = small_model()
    train = MVTecDataset(fake_mvtec, "widget", "train", IMG, CROP)
    stats = model.fit(DataLoader(train, batch_size=4), progress=False)
    assert stats["memory_bank_size"] == int(stats["n_patches"] * 0.25)

    test = MVTecDataset(fake_mvtec, "widget", "test", IMG, CROP)
    batch = next(iter(DataLoader(test, batch_size=len(test))))
    scores, maps = model.predict(batch["image"])
    assert scores.shape == (8,) and maps.shape == (8, CROP, CROP)

    # Even with random weights, the pasted red square must stand out.
    assert image_auroc(batch["label"].numpy(), scores.numpy()) == 1.0
    defect_map, mask = maps[-1], batch["mask"][-1, 0].bool()
    assert defect_map[mask].mean() > defect_map[~mask].mean()


def test_save_load_roundtrip(fake_mvtec, tmp_path):
    model = small_model()
    model.fit(DataLoader(MVTecDataset(fake_mvtec, "widget", "train", IMG, CROP), batch_size=4), progress=False)
    x = torch.randn(2, 3, CROP, CROP)
    s1, _ = model.predict(x)
    model.save(tmp_path / "m.pt")
    s2, _ = PatchCore.load(tmp_path / "m.pt", device="cpu").predict(x)
    assert torch.allclose(s1, s2, rtol=1e-2)


def test_best_f1_threshold_separable():
    labels = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    thr, f1 = best_f1_threshold(labels, scores)
    assert f1 == 1.0 and 0.3 < thr <= 0.8


def test_cli_train_and_evaluate(fake_mvtec, tmp_path):
    common = ["--data-root", str(fake_mvtec), "--category", "widget", "--num-workers", "0", "--device", "cpu"]
    subprocess.run([sys.executable, "train.py", *common, "--backbone", "resnet18", "--random-init",
                    "--image-size", str(IMG), "--crop-size", str(CROP), "--out-dir", str(tmp_path / "models")],
                   cwd=ROOT, check=True)
    subprocess.run([sys.executable, "evaluate.py", *common, "--model-dir", str(tmp_path / "models"),
                    "--results-dir", str(tmp_path / "results")], cwd=ROOT, check=True)

    result = json.loads((tmp_path / "results" / "widget.json").read_text())
    assert result["image_auroc"] == 1.0
    assert (tmp_path / "results" / "RESULTS.md").exists()
    assert any((tmp_path / "results" / "widget").glob("*.png"))
    assert PatchCore.load(tmp_path / "models" / "widget.pt", device="cpu").config.threshold is not None
