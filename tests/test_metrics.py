from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import label

from patchcore.metrics import aupro, bootstrap_auroc, image_auroc, operating_point


def test_aupro_matches_a_slow_threshold_by_threshold_version():
    rng = np.random.default_rng(0)
    masks = np.zeros((4, 40, 40), bool)
    masks[0, 5:10, 5:12] = masks[1, 20:35, 3:9] = masks[1, 2:4, 30:38] = masks[3, 10:30, 10:30] = True
    maps = np.round(rng.random(masks.shape) + masks * rng.random(masks.shape) * 1.5, 2)  # rounded: many equal values

    regions = [(i, areas == r) for i, (areas, n) in enumerate(map(label, masks)) for r in range(1, n + 1)]
    fpr, overlap = [0.0], [0.0]
    for threshold in np.unique(maps)[::-1]:
        found = maps >= threshold
        fpr.append(found[~masks].mean())
        overlap.append(np.mean([found[i][region].mean() for i, region in regions]))
    grid = np.linspace(0, 0.3, 200_001)  # the area up to 30 % false positives
    assert aupro(masks, maps) == pytest.approx(np.interp(grid, fpr, overlap).mean(), abs=1e-4)


def test_operating_point_counts():
    labels, scores = np.array([0, 0, 0, 0, 1, 1, 1]), np.array([0.1, 0.2, 0.6, 0.3, 0.9, 0.4, 0.8])
    point = operating_point(labels, scores, 0.5)
    assert [point[key] for key in ("tp", "fp", "fn", "tn")] == [2, 1, 1, 3]
    assert [point[key] for key in ("recall", "fpr", "precision", "accuracy")] == pytest.approx([2/3, 1/4, 2/3, 5/7])


def test_bootstrap_interval_contains_the_auroc():
    rng = np.random.default_rng(0)
    labels, scores = np.repeat([1, 0], [60, 30]), np.r_[rng.normal(1.5, 1, 60), rng.normal(0, 1, 30)]
    low, high = np.percentile(bootstrap_auroc(labels, scores, n=500), [2.5, 97.5])
    assert 0.5 < low < image_auroc(labels, scores) < high < 1
