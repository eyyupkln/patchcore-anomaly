"""Build a PatchCore memory bank for one or all MVTec AD categories.

Training uses only the defect-free images in train/good. The same images are used,
out-of-fold, to calibrate the OK/DEFECT threshold (see PatchCore._calibrate), so no
defect and no test image is involved in building the model.

Example:
    python train.py --category bottle
    python train.py --category all --coreset-ratio 0.01
    python train.py --category screw --max-train-images 10      # few-shot experiment
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset

from patchcore import CATEGORIES, MVTecDataset, PatchCore, PatchCoreConfig
from patchcore.model import AGGREGATIONS, BACKBONES


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data/mvtec")
    p.add_argument("--category", default="bottle", help="MVTec category or 'all'")
    p.add_argument("--backbone", default="wide_resnet50_2", choices=list(BACKBONES))
    p.add_argument("--aggregation", default="balanced", choices=AGGREGATIONS,
                   help="how layer2 and layer3 are combined, see PatchCoreConfig")
    p.add_argument("--coreset-ratio", type=float, default=0.1)
    p.add_argument("--num-neighbors", type=int, default=9,
                   help="neighbourhood size b for the image-score re-weighting (paper Eq. 7); 1 = off")
    p.add_argument("--calibration-folds", type=int, default=5,
                   help="k-fold out-of-fold threshold calibration on normal images; 0 = no threshold")
    p.add_argument("--calibration-quantile", type=float, default=0.99,
                   help="threshold = this quantile of out-of-fold normal scores (target false-alarm rate 1 %%)")
    p.add_argument("--max-train-images", type=int, default=None,
                   help="use a random subset of this many normal images (data-efficiency study)")
    p.add_argument("--subset-seed", type=int, default=0)
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--crop-size", type=int, default=224)
    p.add_argument("--full-image", action="store_true",
                   help="inspect the whole picture (squeezed into crop-size x crop-size) instead of the central crop")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--out-dir", default="models")
    p.add_argument("--device", default=None, help="cuda / cpu (auto if omitted)")
    p.add_argument("--random-init", action="store_true", help="skip ImageNet weights (tests only)")
    args = p.parse_args()
    if args.max_train_images is not None and args.max_train_images < 1:
        p.error("--max-train-images must be at least 1")
    try:
        make_config(args)  # an impossible setting is a usage error, not a surprise after the feature extraction
    except ValueError as exc:
        p.error(str(exc))
    return args


def make_config(args: argparse.Namespace) -> PatchCoreConfig:
    return PatchCoreConfig(
        backbone=args.backbone,
        aggregation=args.aggregation,
        coreset_ratio=args.coreset_ratio,
        num_neighbors=args.num_neighbors,
        calibration_folds=args.calibration_folds,
        calibration_quantile=args.calibration_quantile,
        image_size=args.image_size,
        crop_size=args.crop_size,
        full_image=args.full_image,
        pretrained=not args.random_init,
    )


def train_category(args: argparse.Namespace, category: str) -> None:
    dataset = MVTecDataset(args.data_root, category, "train", args.image_size, args.crop_size,
                           full_image=args.full_image)
    if not args.full_image:  # say it: a defect outside the crop can never be found
        with Image.open(dataset.samples[0][0]) as image:
            width, height = image.size
        share = (args.crop_size / args.image_size) ** 2 * min(width, height) / max(width, height)
        print(f"[{category}] sees the central {share:.0%} of a {width} x {height} px picture; --full-image: all of it")
    if args.max_train_images is not None and args.max_train_images < len(dataset):
        order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(args.subset_seed))
        dataset = Subset(dataset, order[: args.max_train_images].tolist())
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = PatchCore(make_config(args), device=args.device)
    print(f"[{category}] {len(dataset)} normal train images on {model.device}")
    stats = model.fit(loader)
    model.config.extra = {"category": category, **stats}

    out = Path(args.out_dir) / f"{category}.pt"
    model.save(out)
    threshold = "none" if model.config.threshold is None else f"{model.config.threshold:.4f}"
    print(f"[{category}] saved {out}  threshold {threshold}  {json.dumps(stats)}")
    if len(dataset) < args.calibration_folds:
        print(f"[{category}] no OK/DEFECT threshold: that takes at least {args.calibration_folds} images "
              "(--calibration-folds)")


def main() -> None:
    args = parse_args()
    categories = CATEGORIES if args.category == "all" else [args.category]
    for category in categories:
        train_category(args, category)


if __name__ == "__main__":
    main()
