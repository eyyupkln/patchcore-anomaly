"""Evaluate trained PatchCore models on the MVTec AD test split.

Computes image-level AUROC, pixel-level AUROC, the best-F1 threshold and the
inference speed; saves example panels; writes results/<category>.json and
regenerates results/RESULTS.md from every JSON in that folder.

The threshold and anomaly-map range are also written back into the checkpoint
so the Gradio demo can label new images as OK / DEFECT.

Example:
    python evaluate.py --category bottle
    python evaluate.py --category all
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from patchcore import CATEGORIES, MVTecDataset, PatchCore
from patchcore.data import denormalize
from patchcore.metrics import best_f1_threshold, image_auroc, pixel_auroc
from patchcore.visualize import save_panel


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data/mvtec")
    p.add_argument("--category", default="bottle", help="MVTec category or 'all'")
    p.add_argument("--model-dir", default="models")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--n-examples", type=int, default=6, help="example panels to save per category")
    p.add_argument("--device", default=None)
    return p.parse_args()


def evaluate_category(args: argparse.Namespace, category: str) -> dict:
    ckpt_path = Path(args.model_dir) / f"{category}.pt"
    model = PatchCore.load(ckpt_path, device=args.device)
    cfg = model.config
    dataset = MVTecDataset(args.data_root, category, "test", cfg.image_size, cfg.crop_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    scores, maps, labels, masks, images = [], [], [], [], []
    elapsed = 0.0
    for batch in loader:
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        s, m = model.predict(batch["image"])
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed += time.perf_counter() - t0
        scores.append(s)
        maps.append(m)
        labels.append(batch["label"])
        masks.append(batch["mask"][:, 0])
        images.append(batch["image"])

    scores = torch.cat(scores).numpy()
    maps = torch.cat(maps).numpy()
    labels = torch.cat(labels).numpy()
    masks = torch.cat(masks).numpy()
    images = torch.cat(images)

    threshold, f1 = best_f1_threshold(labels, scores)
    result = {
        "category": category,
        "image_auroc": image_auroc(labels, scores),
        "pixel_auroc": pixel_auroc(masks, maps),
        "f1": f1,
        "threshold": threshold,
        "ms_per_image": 1000 * elapsed / len(dataset),
        "n_test": len(dataset),
        "memory_bank_size": cfg.extra.get("memory_bank_size"),
        "backbone": cfg.backbone,
        "coreset_ratio": cfg.coreset_ratio,
        "device": str(model.device),
    }

    # Store decision threshold + colour range for the demo.
    model.config.threshold = threshold
    model.config.map_min = float(np.percentile(maps, 1))
    model.config.map_max = float(np.percentile(maps, 99.9))
    model.save(ckpt_path)

    # Example panels: the most and least confident predictions of each class.
    out_dir = Path(args.results_dir) / category
    order = np.argsort(scores)
    picks = list(order[labels[order] == 1][-(args.n_examples // 2):]) + list(order[labels[order] == 0][:args.n_examples // 2])
    for i in picks:
        name = f"{dataset.samples[i][3]}_{Path(dataset.samples[i][0]).stem}.png"
        save_panel(out_dir / name, denormalize(images[i]).numpy(), masks[i], maps[i],
                   float(scores[i]), threshold, model.config.map_min, model.config.map_max)

    Path(args.results_dir, f"{category}.json").write_text(json.dumps(result, indent=2))
    print(f"[{category}] image AUROC {result['image_auroc']:.3f} | pixel AUROC {result['pixel_auroc']:.3f} "
          f"| F1 {f1:.3f} | {result['ms_per_image']:.1f} ms/img")
    return result


def write_table(results_dir: str | Path) -> None:
    rows = [json.loads(p.read_text()) for p in sorted(Path(results_dir).glob("*.json"))]
    if not rows:
        return
    lines = [
        "| Category | Image AUROC | Pixel AUROC | F1 | ms / image |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['category']} | {r['image_auroc']:.3f} | {r['pixel_auroc']:.3f} | "
                     f"{r['f1']:.3f} | {r['ms_per_image']:.1f} |")

    def mean(key: str) -> float:
        vals = [r[key] for r in rows if not math.isnan(r[key])]
        return sum(vals) / len(vals)

    lines.append(f"| **mean** | **{mean('image_auroc'):.3f}** | **{mean('pixel_auroc'):.3f}** | "
                 f"**{mean('f1'):.3f}** | {mean('ms_per_image'):.1f} |")
    r0 = rows[0]
    lines.append("")
    lines.append(f"Backbone `{r0['backbone']}`, coreset ratio {r0['coreset_ratio']}, device `{r0['device']}`.")
    Path(results_dir, "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    args = parse_args()
    categories = CATEGORIES if args.category == "all" else [args.category]
    for category in categories:
        evaluate_category(args, category)
    write_table(args.results_dir)


if __name__ == "__main__":
    main()
