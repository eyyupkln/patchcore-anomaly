"""Evaluate trained PatchCore models on the MVTec AD test split.

Threshold-free metrics:
    image AUROC (+ 95 % bootstrap CI, + plain-max variant), pixel AUROC, AUPRO (FPR <= 0.3)
At the model's own threshold (calibrated on normal *training* images by train.py):
    recall (defects caught), false-alarm rate, precision, F1, accuracy, confusion matrix, drift warnings
For comparison with the literature only:
    F1-max, i.e. F1 at the best threshold chosen *on the test set* ("oracle", optimistic)

Evaluation never modifies the checkpoint. It writes runs/<category>.json, runs/RESULTS.md and success and failure
panels in runs/<category>/. The published numbers are in results/.

Example:
    python evaluate.py --category bottle
    python evaluate.py --category all
    python evaluate.py --category screw --perturb blur --level 2.0 --results-dir runs/blur_2
    python evaluate.py --category all --search faiss-ivf --results-dir runs/faiss_ivf
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from patchcore import CATEGORIES, MVTecDataset, PatchCore
from patchcore.data import denormalize, model_view
from patchcore.metrics import (
    aupro,
    best_f1_threshold,
    bootstrap_auroc,
    image_auroc,
    operating_point,
    pixel_auroc,
)
from patchcore.perturb import PERTURBATIONS
from patchcore.search import METHODS, check_params, parse_params
from patchcore.visualize import save_panel

SCHEMA = 2  # bump when the JSON layout changes, so stale results are re-computed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data/mvtec")
    p.add_argument("--category", default="bottle", help="MVTec category or 'all'")
    p.add_argument("--model-dir", default="models")
    p.add_argument("--results-dir", default="runs")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--num-neighbors", type=int, default=None,
                   help="override the checkpoint's re-weighting neighbourhood (1 = off); without its threshold, "
                        "which was calibrated on other scores")
    p.add_argument("--search", choices=METHODS, default=None,
                   help="nearest-neighbour search (default: the checkpoint's setting, normally exact)")
    p.add_argument("--search-param", action="append", default=None, metavar="NAME=INT",
                   help="search parameter, e.g. ef_search=64 or nprobe=16; repeatable")
    p.add_argument("--perturb", choices=sorted(PERTURBATIONS), default=None,
                   help="corrupt every test image (robustness study)")
    p.add_argument("--level", type=float, default=None, help="corruption strength, see patchcore/perturb.py")
    p.add_argument("--n-examples", type=int, default=6, help="success panels per category (0 = none)")
    p.add_argument("--n-failures", type=int, default=4, help="failure panels per category (0 = none)")
    p.add_argument("--bootstrap", type=int, default=1000, help="bootstrap resamples for the AUROC CI (0 = off)")
    p.add_argument("--device", default=None)
    args = p.parse_args()
    if (args.perturb is None) != (args.level is None):
        p.error("--perturb and --level go together")
    if args.search_param and args.search is None:
        p.error("--search-param needs --search, e.g. --search faiss-ivf --search-param nprobe=24")
    try:
        args.search_params = check_params(args.search or "exact", parse_params(args.search_param))
    except ValueError as exc:
        p.error(str(exc))
    return args


def evaluate_category(args: argparse.Namespace, category: str) -> dict:
    ckpt_path = Path(args.model_dir) / f"{category}.pt"
    if not ckpt_path.is_file():
        raise SystemExit(f"[{category}] no model {ckpt_path}; build it with train.py first")
    overrides = {} if args.num_neighbors is None else {"num_neighbors": args.num_neighbors}
    if args.search is not None:  # the checkpoint's own search parameters never carry over to another method
        overrides.update(search=args.search, search_params=args.search_params)
    model = PatchCore.load(ckpt_path, device=args.device, **overrides)
    cfg = model.config
    index_build_seconds = model.prepare_search()  # outside the timed loop
    # One untimed batch: the first call also pays for loading CUDA kernels and allocating memory. That is
    # a second or so per process, which on test sets of 42-167 images would dominate "ms per image".
    model.predict_detailed(torch.zeros(args.batch_size, 3, cfg.crop_size, cfg.crop_size))
    perturbation = None if args.perturb is None else (args.perturb, args.level)
    dataset = MVTecDataset(args.data_root, category, "test", cfg.image_size, cfg.crop_size, perturbation,
                           full_image=cfg.full_image)
    if {label for _, label, _, _ in dataset.samples} != {0, 1}:
        raise SystemExit(f"[{category}] measuring a model needs good parts (test/good) and defects (test/<defect>); "
                         "to check pictures of one kind, use predict.py")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    scores, max_scores, maps, drift, labels, masks = [], [], [], [], [], []
    elapsed = 0.0
    for batch in loader:
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pred = model.predict_detailed(batch["image"])
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed += time.perf_counter() - t0
        scores.append(pred.scores)
        max_scores.append(pred.max_scores)
        maps.append(pred.anomaly_maps)
        drift.append(pred.drift)
        labels.append(batch["label"])
        masks.append(batch["mask"][:, 0])

    scores = torch.cat(scores).numpy()
    max_scores = torch.cat(max_scores).numpy()
    maps = torch.cat(maps).numpy()
    drift = torch.cat(drift).numpy()
    labels = torch.cat(labels).numpy()
    masks = torch.cat(masks).numpy()

    oracle_threshold, f1_max = best_f1_threshold(labels, scores)
    boot = bootstrap_auroc(labels, scores, n=args.bootstrap) if args.bootstrap else np.array([])
    bank = cfg.extra.get("memory_bank_size") or len(model.memory_bank)
    result = {
        "schema": SCHEMA,
        "category": category,
        "perturbation": None if perturbation is None else {"kind": args.perturb, "level": args.level},
        # --- threshold-free ---------------------------------------------------------------
        "image_auroc": image_auroc(labels, scores),
        "image_auroc_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
        if len(boot) else None,
        "image_auroc_max": image_auroc(labels, max_scores),
        "pixel_auroc": pixel_auroc(masks, maps),
        "aupro": aupro(masks, maps),
        # --- at the threshold calibrated on normal training images (honest) ---------------
        "calibrated": operating_point(labels, scores, cfg.threshold) if model.is_calibrated else None,
        "drift": drift_rates(labels, scores, drift, cfg),
        # --- oracle: threshold tuned on this test set (reference only) ---------------------
        "f1_max": f1_max,
        "f1_max_threshold": oracle_threshold,
        # --- context ------------------------------------------------------------------------
        "ms_per_image": 1000 * elapsed / len(dataset),
        "n_test": len(dataset),
        "n_test_defective": int(labels.sum()),
        "n_train": cfg.extra.get("n_train"),
        "memory_bank_size": bank,
        "memory_bank_mb": bank * model.memory_bank.shape[1] * 2 / 2**20,  # stored as float16
        "backbone": cfg.backbone,
        "aggregation": cfg.aggregation,
        "full_image": cfg.full_image,
        "coreset_ratio": cfg.coreset_ratio,
        "num_neighbors": cfg.num_neighbors,
        "search": cfg.search,
        "search_params": cfg.search_params,
        "index_build_seconds": index_build_seconds,
        "calibration": cfg.calibration,
        "device": str(model.device),
        # bootstrap draws (rounded) so the README can give a CI for the mean over categories
        "image_auroc_bootstrap": [round(float(v), 4) for v in boot],
        # the score of every test image, so that the numbers above can be checked without a GPU or the dataset
        "scores": {f"{defect}/{path.name}": round(float(score), 5)
                   for (path, _, _, defect), score in zip(dataset.samples, scores, strict=True)},
    }

    save_panels(args, category, dataset, masks, maps, scores, labels, cfg)

    out = Path(args.results_dir, f"{category}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Python would write NaN (no defective pixel inside the crop), which is not valid JSON.
    valid = {key: None if isinstance(v, float) and math.isnan(v) else v for key, v in result.items()}
    out.write_text(json.dumps(valid, indent=1, allow_nan=False), encoding="utf-8")
    cal = result["calibrated"]
    cal_txt = "uncalibrated" if cal is None else f"recall {cal['recall']:.3f} @ FPR {cal['fpr']:.3f}"
    print(f"[{category}] image AUROC {result['image_auroc']:.3f} (max-only {result['image_auroc_max']:.3f}) | "
          f"pixel AUROC {result['pixel_auroc']:.3f} | AUPRO {result['aupro']:.3f} | {cal_txt} | "
          f"F1-max {f1_max:.3f} | {result['ms_per_image']:.1f} ms/img")
    return result


def drift_rates(labels, scores, drift, cfg) -> dict | None:
    """Share of images with a drift warning. On clean images it should be near zero for good parts; when the
    camera changes, it should cover the false alarms that this causes."""
    if cfg.drift_limit is None or cfg.threshold is None:
        return None
    warned, good = drift > cfg.drift_limit, labels == 0
    false_alarm = good & (scores >= cfg.threshold)
    return {"good": float(warned[good].mean()), "defective": float(warned[~good].mean()),
            "false_alarms": int(false_alarm.sum()), "false_alarms_warned": int((warned & false_alarm).sum())}


def save_panels(args, category, dataset, masks, maps, scores, labels, cfg) -> None:
    """Successes: most confident defects + calmest good parts. Failures: the opposite end."""
    order = np.argsort(-scores)
    defects = order[labels[order] == 1]          # most anomalous first
    goods = order[labels[order] == 0][::-1]      # most normal first
    half_ex, half_fail = args.n_examples // 2, args.n_failures // 2
    # File names carry the rank so figures can pick e.g. the single hardest case.
    picks = [("examples", f"confident_defect{r + 1}", i) for r, i in enumerate(defects[:half_ex])]
    picks += [("examples", f"confident_good{r + 1}", i) for r, i in enumerate(goods[:half_ex])]
    # Lowest-scoring defects (hardest to catch) and highest-scoring good parts (false-alarm risk).
    picks += [("failures", f"hard_defect{r + 1}", i) for r, i in enumerate(defects[::-1][:half_fail])]
    picks += [("failures", f"hard_good{r + 1}", i) for r, i in enumerate(goods[::-1][:half_fail])]
    threshold = cfg.threshold if cfg.calibration is not None else None
    for group, tag, i in picks:
        img_path, _, _, defect = dataset.samples[i]
        if args.perturb is None:  # sharper than what the model sees
            with Image.open(img_path) as raw:
                photo = np.asarray(model_view(raw, cfg.image_size, cfg.crop_size, cfg.full_image, scale=2))
        else:
            photo = denormalize(dataset[i]["image"]).numpy()
        name = f"{tag}_{defect}_{img_path.stem}.jpg"
        save_panel(Path(args.results_dir) / category / group / name, photo, masks[i], maps[i], float(scores[i]),
                   threshold, cfg.map_min, cfg.map_max)


def write_table(results_dir: str | Path) -> None:
    """RESULTS.md: a row for every product that was evaluated into this folder so far, and their mean."""
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(results_dir).glob("*.json"))]
    rows = [{**r, **(r["calibrated"] or {})} for r in rows if r.get("schema") == SCHEMA]
    columns = {"image_auroc": "Image AUROC", "pixel_auroc": "Pixel AUROC", "aupro": "AUPRO",
               "recall": "Recall @ cal.", "fpr": "FPR @ cal.", "f1_max": "F1-max (oracle)",
               "ms_per_image": "ms / image"}
    mean = {"category": "**mean**"}
    for key in columns:
        known = [r[key] for r in rows if r.get(key) is not None]
        mean[key] = sum(known) / len(known) if known else None

    lines = ["| Category | " + " | ".join(columns.values()) + " |", "|---" * (len(columns) + 1) + "|"]
    for r in [*rows, mean]:
        values = (r.get(key) for key in columns)
        lines.append(f"| {r['category']} | " + " | ".join("–" if v is None else f"{v:.3f}" for v in values) + " |")
    Path(results_dir, "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    args = parse_args()
    categories = CATEGORIES if args.category == "all" else [args.category]
    for category in categories:
        evaluate_category(args, category)
    write_table(args.results_dir)


if __name__ == "__main__":
    main()
