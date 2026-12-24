"""Scan images with a trained model: one CSV row per image, optional heatmaps.

    python predict.py --model models/bottle.pt --input path/to/images --out predictions/
    python predict.py --model models/bottle.pt --input part_0042.png --heatmaps

Writes <out>/predictions.csv with: file, score, threshold, verdict, inference_ms.
Exit code: 0 when every image is OK, 1 when at least one DEFECT was found, 2 when a verdict is
missing (a skipped image, no image at all, a model without threshold, or any error), so the
command can gate a script or a CI job.
"""
from __future__ import annotations

import argparse
import csv
import sys
import traceback
from collections import Counter
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from patchcore import PatchCore
from patchcore.inference import analyze
from patchcore.search import METHODS, check_params, parse_params

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="checkpoint written by train.py")
    p.add_argument("--input", required=True, help="an image or a folder of images (searched recursively)")
    p.add_argument("--out", default="predictions")
    p.add_argument("--heatmaps", action="store_true", help="also save heatmap overlays")
    p.add_argument("--threshold", type=float, default=None, help="override the calibrated threshold")
    p.add_argument("--search", choices=METHODS, default=None, help="nearest-neighbour search, e.g. faiss-hnsw")
    p.add_argument("--search-param", action="append", default=None, metavar="NAME=INT")
    p.add_argument("--device", default=None)
    args = p.parse_args()
    if args.search_param and args.search is None:
        p.error("--search-param needs --search, e.g. --search faiss-hnsw --search-param ef_search=64")
    try:
        args.search_params = check_params(args.search or "exact", parse_params(args.search_param))
    except ValueError as exc:
        p.error(str(exc))
    return args


def list_images(path: Path, heatmap_dir: Path) -> list[Path]:
    """All images below ``path``, except our own heatmaps: with --out inside --input, a second run
    would otherwise analyse the overlays of the first one and report them as defects."""
    if path.is_file():
        return [path]
    own = heatmap_dir.resolve()
    return sorted(p for p in path.rglob("*")
                  if p.suffix.lower() in IMAGE_SUFFIXES and own not in p.resolve().parents)


def main() -> int:
    args = parse_args()
    if not Path(args.model).is_file():
        print(f"model file not found: {args.model}", file=sys.stderr)
        return 2
    overrides = {} if args.search is None else {"search": args.search, "search_params": args.search_params}
    model = PatchCore.load(args.model, device=args.device, **overrides)
    model.prepare_search()
    if args.threshold is not None:
        model.config.threshold = args.threshold
    if model.config.threshold is None:
        print("warning: the model has no threshold; verdicts are left empty (pass --threshold)", file=sys.stderr)

    src, out = Path(args.input), Path(args.out)
    heatmap_dir = out / "heatmaps"
    images = list_images(src, heatmap_dir)
    if not images:
        print(f"no images found in {src}", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    stems = Counter(p.with_suffix("") for p in images)  # part.jpg and part.png must not share a heatmap

    threshold = model.config.threshold
    analysed = skipped = n_defect = 0
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "score", "threshold", "verdict", "inference_ms"])
        for path in images:
            rel = path.relative_to(src) if src.is_dir() else Path(path.name)
            try:
                with Image.open(path) as image:  # closed right away (Windows locks open files)
                    result = analyze(model, image)
            except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
                skipped += 1
                print(f"skipping {path}: {exc}", file=sys.stderr)
                writer.writerow([rel.as_posix(), "", "", "SKIPPED", ""])
                continue
            analysed += 1
            verdict = "" if result.is_defect is None else ("DEFECT" if result.is_defect else "OK")
            n_defect += verdict == "DEFECT"
            writer.writerow([rel.as_posix(), f"{result.score:.5f}", "" if threshold is None else f"{threshold:.5f}",
                             verdict, f"{1000 * result.seconds:.1f}"])
            if args.heatmaps:
                target = heatmap_dir / rel.with_suffix(".png")
                if stems[path.with_suffix("")] > 1:
                    target = target.with_name(f"{rel.stem}_{rel.suffix[1:]}.png")
                target.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(result.heatmap).save(target)
            print(f"{verdict or '?':6s} {result.score:8.4f}  {rel}")

    print(f"\n{analysed} images analysed, {skipped} skipped, {n_defect} flagged as DEFECT "
          f"-> {out / 'predictions.csv'}")
    if n_defect:
        return 1
    return 2 if skipped or threshold is None else 0  # a part nobody looked at is not "OK"


if __name__ == "__main__":
    try:
        exit_code = main()
    except Exception:  # Python would exit with 1, which means "defect found" here
        traceback.print_exc()
        exit_code = 2
    sys.exit(exit_code)
