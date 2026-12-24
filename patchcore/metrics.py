from __future__ import annotations

import numpy as np
from scipy.ndimage import label
from sklearn.metrics import precision_recall_curve, roc_auc_score


def image_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(labels, scores))


def pixel_auroc(masks: np.ndarray, maps: np.ndarray) -> float:
    masks = masks.reshape(-1).astype(np.uint8)
    if masks.min() == masks.max():  # no defective pixels -> undefined
        return float("nan")
    return float(roc_auc_score(masks, maps.reshape(-1)))


def best_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Threshold on image scores that maximises F1. Returns (threshold, f1)."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    best = int(np.argmax(f1[:-1]))
    return float(thresholds[best]), float(f1[best])


def confusion_at(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, int]:
    pred = scores >= threshold
    labels = labels.astype(bool)
    return {
        "tp": int((pred & labels).sum()),
        "fp": int((pred & ~labels).sum()),
        "fn": int((~pred & labels).sum()),
        "tn": int((~pred & ~labels).sum()),
    }


def operating_point(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float | int]:
    """Everything a quality engineer asks about one fixed threshold."""
    c = confusion_at(labels, scores, threshold)
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    recall = tp / max(tp + fn, 1)        # share of defective parts that are caught
    fpr = fp / max(fp + tn, 1)           # share of good parts that are rejected (false alarms)
    precision = tp / max(tp + fp, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {"threshold": float(threshold), "recall": recall, "fpr": fpr, "precision": precision, "f1": f1,
            "accuracy": (tp + tn) / max(len(labels), 1), **c}


def bootstrap_auroc(labels: np.ndarray, scores: np.ndarray, n: int = 1000, seed: int = 0) -> np.ndarray:
    """Stratified bootstrap distribution of the image AUROC (defects and good parts resampled separately).

    MVTec test sets are small (42-167 images per category), so one AUROC number hides real
    uncertainty; the 2.5 / 97.5 percentiles of these draws give a 95 % confidence interval.
    """
    rng = np.random.default_rng(seed)
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.full(n, np.nan)
    draws = np.empty(n)
    for i in range(n):
        p = rng.choice(pos, len(pos))
        q = rng.choice(neg, len(neg))
        # AUROC = P(defect score > good score), ties count half (Mann-Whitney U)
        greater = (p[:, None] > q[None, :]).mean()
        ties = (p[:, None] == q[None, :]).mean()
        draws[i] = greater + 0.5 * ties
    return draws


def aupro(masks: np.ndarray, maps: np.ndarray, fpr_limit: float = 0.3) -> float:
    """Area under the Per-Region-Overlap curve up to ``fpr_limit``, normalised to [0, 1].

    Unlike pixel AUROC, every connected defect region counts equally, so small
    defects are not drowned out by large ones (Bergmann et al., MVTec AD).

    Args:
        masks: (N, H, W) binary ground-truth masks.
        maps: (N, H, W) anomaly maps.
    """
    masks = masks.astype(bool)
    normal = ~masks
    n_normal = int(normal.sum())

    # Each defect pixel carries weight 1 / (region size * number of regions), each normal
    # pixel 1 / (number of normal pixels). Sweeping the threshold from high to low and
    # accumulating these weights gives the mean region overlap (PRO) and the FPR curves.
    pro_weight = np.zeros(masks.shape, dtype=np.float64)
    n_regions = 0
    eight_connected = np.ones((3, 3), dtype=int)
    for i in range(len(masks)):
        regions, n = label(masks[i], structure=eight_connected)
        if n:
            sizes = np.bincount(regions.ravel())
            pro_weight[i] = np.where(regions > 0, 1.0 / sizes[regions], 0.0)
            n_regions += n
    if n_regions == 0 or n_normal == 0:
        return float("nan")
    pro_weight /= n_regions
    fpr_weight = normal / n_normal

    flat = maps.ravel()
    order = np.argsort(-flat, kind="stable")
    sorted_scores = flat[order]
    pro = np.cumsum(pro_weight.ravel()[order])
    fpr = np.cumsum(fpr_weight.ravel()[order])

    # Pixels with equal scores are classified together: keep the last index of each tie.
    keep = np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
    fpr = np.r_[0.0, fpr[keep]]
    pro = np.r_[0.0, pro[keep]]

    cut = np.searchsorted(fpr, fpr_limit, side="right")
    fpr_c = np.r_[fpr[:cut], fpr_limit]
    pro_c = np.r_[pro[:cut], np.interp(fpr_limit, fpr, pro)]
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    return float(trapezoid(pro_c, fpr_c) / fpr_limit)
