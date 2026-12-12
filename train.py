"""Build a PatchCore memory bank for one or all MVTec AD categories.

Example:
    python train.py --category bottle
    python train.py --category all --coreset-ratio 0.01
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from torch.utils.data import DataLoader

from patchcore import CATEGORIES, MVTecDataset, PatchCore, PatchCoreConfig
from patchcore.model import BACKBONES


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data/mvtec")
    p.add_argument("--category", default="bottle", help="MVTec category or 'all'")
    p.add_argument("--backbone", default="wide_resnet50_2", choices=list(BACKBONES))
    p.add_argument("--coreset-ratio", type=float, default=0.1)
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--crop-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--out-dir", default="models")
    p.add_argument("--device", default=None, help="cuda / cpu (auto if omitted)")
    p.add_argument("--random-init", action="store_true", help="skip ImageNet weights (tests only)")
    return p.parse_args()


def train_category(args: argparse.Namespace, category: str) -> None:
    config = PatchCoreConfig(
        backbone=args.backbone,
        coreset_ratio=args.coreset_ratio,
        image_size=args.image_size,
        crop_size=args.crop_size,
        pretrained=not args.random_init,
    )
    dataset = MVTecDataset(args.data_root, category, "train", args.image_size, args.crop_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = PatchCore(config, device=args.device)
    print(f"[{category}] {len(dataset)} train images on {model.device}")
    stats = model.fit(loader)
    model.config.extra = {"category": category, **stats}

    out = Path(args.out_dir) / f"{category}.pt"
    model.save(out)
    print(f"[{category}] saved {out}  {json.dumps(stats)}")


def main() -> None:
    args = parse_args()
    categories = CATEGORIES if args.category == "all" else [args.category]
    for category in categories:
        train_category(args, category)


if __name__ == "__main__":
    main()
