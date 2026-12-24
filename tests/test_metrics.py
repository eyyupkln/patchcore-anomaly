from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import label

from patchcore.metrics import aupro, best_f1_threshold, bootstrap_auroc, image_auroc, operating_point


def test_best_f1_threshold_separable():
    labels = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    thr, f1 = best_f1_threshold(labels, scores)
    assert f1 == 1.0 and 0.3 < thr <= 0.8


def test_operating_point_counts():
    labels = np.array([0, 0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.6, 0.3, 0.9, 0.4, 0.8])
    op = operating_point(labels, scores, 0.5)
    assert (op["tp"], op["fp"], op["fn"], op["tn"]) == (2, 1, 1, 3)
    assert op["recall"] == pytest.approx(2 / 3) and op["fpr"] == pytest.approx(1 / 4)
    assert op["precision"] == pytest.approx(2 / 3) and op["accuracy"] == pytest.approx(5 / 7)


def test_bootstrap_auroc_brackets_the_point_estimate():
    rng = np.random.default_rng(0)
    labels = np.r_[np.ones(60), np.zeros(30)].astype(int)
    scores = np.r_[rng.normal(1.5, 1, 60), rng.normal(0, 1, 30)]
    draws = bootstrap_auroc(labels, scores, n=500)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    assert lo < image_auroc(labels, scores) < hi
    assert 0.5 < lo and hi <= 1.0
    assert np.array_equal(draws, bootstrap_auroc(labels, scores, n=500))  # seeded -> reproducible


def _two_region_masks() -> np.ndarray:
    masks = np.zeros((2, 32, 32), dtype=bool)
    masks[0, 2:6, 2:6] = True        # small region
    masks[1, 10:30, 10:30] = True    # large region
    return masks


def test_aupro_perfect_map_is_one():
    masks = _two_region_masks()
    assert aupro(masks, masks.astype(float)) == pytest.approx(1.0)


def test_aupro_constant_map_is_chance():
    # A constant map classifies every pixel at once: PRO == FPR, area up to 0.3 is 0.045 -> 0.15.
    masks = _two_region_masks()
    assert aupro(masks, np.zeros(masks.shape)) == pytest.approx(0.15)


def test_aupro_weights_regions_equally():
    # Detect only the large region: 96 % of defect *pixels* are found, but only one of two
    # *regions*. PRO starts at 0.5 and the small region is found only by chance afterwards:
    # mean PRO on [0, 0.3] = (0.5 + 0.65) / 2 = 0.575.
    masks = _two_region_masks()
    maps = np.zeros(masks.shape)
    maps[1][masks[1]] = 1.0
    assert aupro(masks, maps) == pytest.approx(0.575)


def test_aupro_matches_threshold_sweep_reference():
    """Compare against a slow, obviously-correct implementation on random maps with ties."""
    rng = np.random.default_rng(0)
    masks = np.zeros((4, 40, 40), bool)
    masks[0, 5:10, 5:12] = True
    masks[1, 20:35, 3:9] = True
    masks[1, 2:4, 30:38] = True
    masks[3, 10:30, 10:30] = True
    maps = np.round(rng.random(masks.shape) + masks * rng.random(masks.shape) * 1.5, 2)

    regions = []
    for i in range(len(masks)):
        lab, n = label(masks[i], structure=np.ones((3, 3)))
        regions += [(i, lab == r) for r in range(1, n + 1)]
    points = [(0.0, 0.0)]
    for t in np.unique(maps)[::-1]:
        pred = maps >= t
        points.append(((pred & ~masks).sum() / (~masks).sum(), np.mean([pred[i][r].mean() for i, r in regions])))
    fpr, pro = np.array(points).T
    cut = np.searchsorted(fpr, 0.3, side="right")
    x, y = np.r_[fpr[:cut], 0.3], np.r_[pro[:cut], np.interp(0.3, fpr, pro)]
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    assert aupro(masks, maps) == pytest.approx(trapezoid(y, x) / 0.3, rel=1e-9)


def test_aupro_no_defects_is_nan():
    assert np.isnan(aupro(np.zeros((1, 8, 8), bool), np.random.rand(1, 8, 8)))
