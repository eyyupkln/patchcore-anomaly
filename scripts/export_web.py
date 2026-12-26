"""Write the data of the web page in docs/. The page has two parts, and so has this script:

results   Recorded results of the full models: numbers per product, its clearest and its hardest test pictures.

    python scripts/export_web.py results --models-dir models --results-dir runs

live      Models that run in the visitor's browser, with a few parts to inspect. One ONNX file holds the whole model:
          picture and memory bank in, anomaly map and scores out. All products share it, so a further product only adds
          its memory bank. Use small models, visitors download them:

    python train.py    --category bottle --backbone resnet18 --coreset-ratio 0.01 --full-image --out-dir models/web
    python evaluate.py --category bottle --model-dir models/web --results-dir runs/web
    python scripts/export_web.py live --models-dir models/web --results-dir runs/web

          A model knows one product only. So the page first finds out which one a visitor's picture shows; for that it
          also knows the products of the recorded results, if these are there already.

Look at the page with ``python -m http.server -d docs``, or publish docs/ with GitHub Pages.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from itertools import zip_longest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from patchcore import MVTecDataset, PatchCore, PatchCoreConfig  # noqa: E402
from patchcore.data import model_view  # noqa: E402
from patchcore.export import export_whole_model  # noqa: E402
from patchcore.inference import analyze  # noqa: E402
from patchcore.visualize import grey_map  # noqa: E402

TILE = 5     # a remembered patch is shown with its surroundings, 5 x 5 patches
PIXELS = 12  # per patch in these pictures; the model itself sees 8 (layer2 has one patch per 8 x 8 pixels)
CLEARLY = 0.85  # a picture shows the product with the nearest signature, if that one is clearly nearer than the second


def load_split(roots: list[str], category: str, split: str, cfg: PatchCoreConfig) -> MVTecDataset:
    root = next((r for r in roots if Path(r, category).is_dir()), None)
    if root is None:
        raise SystemExit(f"no folder {category} in {', '.join(roots)}; see --data-root")
    return MVTecDataset(root, category, split, cfg.image_size, cfg.crop_size, full_image=cfg.full_image)


def picture(source: Path, cfg: PatchCoreConfig, scale: float = 1) -> Image.Image:
    with Image.open(source) as raw:
        return model_view(raw, cfg.image_size, cfg.crop_size, cfg.full_image, scale)


def save_part(source: Path, mask: Path | None, cfg: PatchCoreConfig, stem: Path, scale: float) -> None:
    """The photo for the screen, ``scale`` times as large as the model needs it, and the true defect in grey."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    picture(source, cfg, scale).save(f"{stem}.jpg", quality=88)
    if mask is not None:
        picture(mask, cfg).convert("L").save(f"{stem}_truth.png", optimize=True)


# ------------------------------------------------------------------------------- live
def choose_parts(samples: list[tuple], good: int = 3, defective: int = 6) -> list[tuple]:
    """The first good parts, and the first defects of every type in turn. The model's verdict plays no role."""
    types: dict[str, list[tuple]] = {}
    for sample in samples:
        types.setdefault(sample[3], []).append(sample)
    first_good = types.pop("good", [])[:good]
    in_turn = [sample for row in zip_longest(*types.values()) for sample in row if sample is not None]
    return first_good + in_turn[:max(defective, len(types))]


def memory_sheet(model: PatchCore, train: MVTecDataset) -> Image.Image:
    """One tile per memory entry, row by row: the spot of the training picture it comes from, with its surroundings."""
    cfg = model.config
    side, tile, margin = cfg.crop_size // 8, TILE * PIXELS, TILE // 2 * PIXELS
    entries = model.memory_source.tolist()
    columns = math.ceil(math.sqrt(len(entries)))
    sheet = Image.new("RGB", (columns * tile, math.ceil(len(entries) / columns) * tile), "white")
    padded: dict[int, np.ndarray] = {}
    for i, entry in enumerate(entries):
        number, patch = divmod(entry, side**2)
        if number not in padded:  # repeat the border, so that patches at the edge have surroundings, too
            pixels = np.asarray(picture(train.samples[number][0], cfg, scale=PIXELS / 8))
            padded[number] = np.pad(pixels, ((margin, margin), (margin, margin), (0, 0)), mode="edge")
        top, left = patch // side * PIXELS, patch % side * PIXELS
        cut = padded[number][top:top + tile, left:left + tile]
        sheet.paste(Image.fromarray(cut), (i % columns * tile, i // columns * tile))
    return sheet


@torch.no_grad()
def signatures_of(model: PatchCore, pictures: list[torch.Tensor]) -> torch.Tensor:
    """One row per picture: its mean patch feature. It hardly differs between the parts of one product, good or bad."""
    return torch.stack([model.embed(picture[None])[0].mean(dim=0) for picture in pictures])


def count_recognised(known: dict[str, torch.Tensor], name: str, rows: torch.Tensor) -> dict[str, int]:
    """How often the page would find the right product, the same way as recognise() in docs/js/inspection.js."""
    distances, order = torch.cdist(rows, torch.stack(list(known.values()))).sort(dim=1)
    clear = distances[:, 0] < CLEARLY * distances[:, 1]
    right = order[:, 0] == list(known).index(name)
    return {"right": int((clear & right).sum()), "wrong": int((clear & ~right).sum()), "pictures": len(rows)}


def export_live(args: argparse.Namespace) -> None:
    out, products, shared = Path(args.out), [], None
    known, tested = {}, {}  # product -> its signature, and the signatures of its test pictures
    for checkpoint in sorted(Path(args.models_dir).glob("*.pt")):
        model, name = PatchCore.load(checkpoint, device="cpu"), checkpoint.stem
        cfg = model.config
        if not cfg.is_calibrated or not cfg.full_image or model.memory_source is None:
            raise SystemExit(f"{checkpoint}: train it with this version, --full-image and a calibrated threshold")
        settings = (cfg.backbone, tuple(cfg.layers), cfg.aggregation, cfg.crop_size, cfg.num_neighbors, cfg.blur_sigma)
        if shared is None:
            export_whole_model(model, out / "model" / "model.onnx")
            shared = settings
        elif settings != shared:
            raise SystemExit(f"{checkpoint}: other settings than the first model, but the page has one ONNX file")
        train, n_train = load_split(args.data_root, name, "train", cfg), cfg.calibration["n_images"]
        if len(train) != n_train:
            raise SystemExit(f"{checkpoint}: trained on {n_train} pictures, but the dataset has {len(train)}")

        bank = model.memory_bank.numpy().astype("<f2")
        (out / "model" / f"{name}.bin").write_bytes(bank.tobytes())
        memory_sheet(model, train).save(out / "model" / f"{name}.webp", quality=70, method=6)
        result = json.loads(Path(args.results_dir, f"{name}.json").read_text(encoding="utf-8"))
        test, some = load_split(args.data_root, name, "test", cfg), range(0, n_train, math.ceil(n_train / 50))
        known[name] = signatures_of(model, [train[i]["image"] for i in some]).mean(dim=0)
        tested[name] = signatures_of(model, [test[i]["image"] for i in range(len(test))])
        parts = []
        for source, _, mask, defect in choose_parts(test.samples):
            file = f"{defect}_{source.stem}"
            save_part(source, mask, cfg, out / "samples" / name / file, scale=2)
            # Without loss for the model: JPEG artefacts would change the score, see "What if the camera changes?".
            picture(source, cfg).save(out / "samples" / name / f"{file}.png", optimize=True)
            parts.append({"file": file, "condition": defect, "score": result["scores"][f"{defect}/{source.name}"]})
        parts.sort(key=lambda part: (part["condition"] != "good", -part["score"]))  # from obvious to subtle defects
        products.append({
            "name": name, "bank": bank.shape, "n_train": n_train, "threshold": cfg.threshold,
            "drift_limit": cfg.drift_limit, "map_min": cfg.map_min, "map_max": cfg.map_max,
            "normal_scores": cfg.calibration["normal_scores"],
            "memory_from": (model.memory_source // (cfg.crop_size // 8) ** 2 + 1).tolist(),  # number of the good part
            "test_set": {key: result["calibrated"][key] for key in ("tp", "fn", "fp", "tn")}, "parts": parts,
        })
        print(f"{name}: {len(bank)} remembered patches, {len(parts)} parts")
    if not products:
        raise SystemExit(f"no models in {args.models_dir}")
    for folder in sorted(p for p in (out / "results").glob("*/") if p.name not in known):  # pictures, but no live model
        good = [train.to_tensor(picture(file, cfg)) for file in sorted(folder.glob("good_*.jpg"))]
        known[folder.name] = signatures_of(model, good).mean(dim=0)
    if len(known) > 1:
        for product in products:
            product["recognised"] = count_recognised(known, product["name"], tested[product["name"]])
            print(f"{product['name']}: recognised {product['recognised']}")
    info = {"size": cfg.crop_size, "tile": TILE, "model_bytes": (out / "model" / "model.onnx").stat().st_size,
            "clearly": CLEARLY, "products": products,
            "signatures": {name: [round(v, 4) for v in row.tolist()] for name, row in known.items()}}
    (out / "model" / "products.json").write_text(json.dumps(info), encoding="utf-8")


# ---------------------------------------------------------------------------- results
def choose_examples(scores: dict[str, float]) -> dict[str, list[str]]:
    """Clear: the three defects with the highest scores and the good part with the lowest one. Hard: the two defects
    with the lowest scores and the two good parts with the highest ones."""
    ranked = sorted(scores, key=scores.get)
    good = [name for name in ranked if name.startswith("good/")]
    defects = [name for name in ranked if not name.startswith("good/")]
    return {"clear": defects[:-4:-1] + good[:1], "hard": defects[:2] + good[:-3:-1]}


def export_results(args: argparse.Namespace) -> None:
    out, products = Path(args.out, "results"), []
    for path in sorted(Path(args.results_dir).glob("*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        name, scores = result["category"], result.get("scores")
        if scores is None or result["calibrated"] is None:
            raise SystemExit(f"{path}: run evaluate.py of this version on a model with a threshold")
        model = PatchCore.load(Path(args.models_dir, f"{name}.pt"))
        cfg = model.config
        samples = {f"{s[3]}/{s[0].name}": s for s in load_split(args.data_root, name, "test", cfg).samples}
        examples = []
        for group, keys in choose_examples(scores).items():
            for source, _, mask, defect in (samples[key] for key in keys):
                file = f"{defect}_{source.stem}"
                save_part(source, mask, cfg, out / name / file, scale=1.5)
                with Image.open(source) as raw:
                    small = grey_map(analyze(model, raw, draw=False).anomaly_map, cfg.map_min, cfg.map_max)
                small.resize((112, 112), Image.Resampling.BILINEAR).save(out / name / f"{file}_map.png", optimize=True)
                examples.append({"file": file, "condition": defect, "group": group,
                                 "score": round(scores[f"{defect}/{source.name}"], 2)})
        products.append({"name": name, "image_auroc": result["image_auroc"], **result["calibrated"],
                         "examples": examples})
        print(f"{name}: {len(examples)} test pictures")
    if not products:
        raise SystemExit(f"no results in {args.results_dir}")
    (out / "results.json").write_text(json.dumps({"products": products}), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", choices=["live", "results"])
    p.add_argument("--models-dir", required=True)
    p.add_argument("--results-dir", required=True, help="what evaluate.py wrote for these models")
    p.add_argument("--data-root", nargs="+", default=["data/mvtec"], help="one or more dataset folders")
    p.add_argument("--out", default="docs")
    args = p.parse_args()
    (export_live if args.part == "live" else export_results)(args)
    size = sum(f.stat().st_size for f in Path(args.out).rglob("*") if f.is_file())
    print(f"{args.out} now has {size / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
