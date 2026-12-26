"""Download a small open dataset to try the project: photos of hazelnut kernels, 6 MB, no registration.

34 good kernels, 5 cracked and 17 stained ones with pixel masks. Every sixth good picture is held out for testing, the
others are for training. A toy dataset for a first try, not a benchmark; on a CPU the four commands take about a minute:

    python scripts/prepare_hazelnut.py
    python train.py    --data-root data/open --category hazelnut_kernel --backbone resnet18
    python evaluate.py --data-root data/open --category hazelnut_kernel
    python predict.py  --model models/hazelnut_kernel.pt --input data/open/hazelnut_kernel/test --heatmaps

Source: "hazelnut_toy" of the anomalib project (https://github.com/open-edge-platform/anomalib), CC BY-SA 4.0.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image

URL = "https://github.com/openvinotoolkit/anomalib/releases/download/hazelnut_toy_dataset/hazelnut_toy.zip"
SHA256 = "c286c4c3e3924442bfe5ed549699b398f910531ec318c729bb6c25917cfad56e"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/open", help="data root to create")
    args = p.parse_args()

    category = Path(args.out) / "hazelnut_kernel"
    if category.exists():
        raise SystemExit(f"{category} already exists")
    with urllib.request.urlopen(URL, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise SystemExit("the archive is damaged or has changed: wrong checksum")

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = sorted(name for name in archive.namelist() if name.endswith(".jpg"))
        pictures = {ours: [name for name in names if name.startswith(f"hazelnut_toy/{theirs}/")]
                    for ours, theirs in [("good", "good"), ("crack", "crack"), ("stain", "colour")]}
        good = pictures.pop("good")
        groups = {"train/good": [g for i, g in enumerate(good) if i % 6], "test/good": good[::6],
                  **{f"test/{defect}": names for defect, names in pictures.items()}}
        for folder, names in groups.items():
            (category / folder).mkdir(parents=True)
            for name in names:
                (category / folder / Path(name).name).write_bytes(archive.read(name))
            print(f"{folder}: {len(names)} images")
        for defect, names in pictures.items():
            masks = category / "ground_truth" / defect
            masks.mkdir(parents=True)
            for name in names:  # the masks are JPEGs, so black and white have to be separated again
                with Image.open(io.BytesIO(archive.read(name.replace("hazelnut_toy/", "hazelnut_toy/mask/")))) as mask:
                    mask.convert("L").point(lambda v: 255 * (v > 127)).save(masks / f"{Path(name).stem}_mask.png")


if __name__ == "__main__":
    main()
