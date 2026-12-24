"""Assemble the Gradio demo and publish it as a Hugging Face Space.

    # build only (inspect build/space first)
    python scripts/deploy_space.py --repo-id <user>/patchcore-anomaly --dry-run

    # build and upload (needs a write token: `hf auth login` or HF_TOKEN)
    python scripts/deploy_space.py --repo-id <user>/patchcore-anomaly

Hugging Face only lets paid plans (PRO for personal accounts) create Gradio Spaces on CPU hardware,
see https://huggingface.co/docs/hub/en/spaces-overview.

The Space gets: app.py, the patchcore package, the selected checkpoints, example
images and a Space card (README.md with the YAML header Spaces require). Example
images and checkpoints are derived from MVTec AD, so the Space is published under
CC BY-NC-SA 4.0 instead of the code's MIT license.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SPACE_REQUIREMENTS = """\
--extra-index-url https://download.pytorch.org/whl/cpu
torch>=2.1
torchvision>=0.16
numpy
scipy
scikit-learn>=1.3
pillow
matplotlib
tqdm
faiss-cpu>=1.8
"""

CARD = """\
---
title: PatchCore Anomaly Detection
emoji: 🔍
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: {sdk_version}
python_version: "3.11"
app_file: app.py
pinned: false
license: cc-by-nc-sa-4.0
short_description: Find defects on industrial parts without defect labels
---

# PatchCore — industrial anomaly detection

Interactive demo of a from-scratch PyTorch implementation of
[PatchCore](https://arxiv.org/abs/2106.08265) (Roth et al., CVPR 2022).
Each model was trained only on defect-free images of one product from
[MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad).

Code, benchmark results and training notebook: **{github}**

Categories in this demo: {categories}. The OK/DEFECT threshold of each model was set from
defect-free training images only (target false-alarm rate 1 %).

The example images and the models are derived from MVTec AD (CC BY-NC-SA 4.0) and
may only be used for non-commercial purposes.
"""


def build(args: argparse.Namespace) -> Path:
    models_dir, examples_dir, out = Path(args.models_dir), Path(args.examples_dir), Path(args.build_dir)
    available = sorted(p.stem for p in models_dir.glob("*.pt"))
    categories = args.categories or available
    missing = sorted(set(categories) - set(available))
    if missing:
        raise SystemExit(f"no checkpoint for {missing} in {models_dir}")
    if not categories:
        raise SystemExit(f"no checkpoints found in {models_dir}")

    if out.exists():
        shutil.rmtree(out)
    (out / "models").mkdir(parents=True)
    shutil.copy(ROOT / "app.py", out / "app.py")
    shutil.copytree(ROOT / "patchcore", out / "patchcore", ignore=shutil.ignore_patterns("__pycache__"))
    (out / "requirements.txt").write_text(SPACE_REQUIREMENTS, encoding="utf-8")

    import torch  # local import: only needed to check the checkpoints

    for cat in categories:
        cfg = torch.load(models_dir / f"{cat}.pt", map_location="cpu", weights_only=True)["config"]
        if cfg.get("threshold") is None:
            print(f"warning: {cat}.pt has no OK/DEFECT threshold; retrain it with train.py (calibration on)")
        shutil.copy(models_dir / f"{cat}.pt", out / "models" / f"{cat}.pt")
        for img in sorted((examples_dir / cat).glob("*.png")):
            (out / "assets" / "examples" / cat).mkdir(parents=True, exist_ok=True)
            shutil.copy(img, out / "assets" / "examples" / cat / img.name)

    (out / "README.md").write_text(CARD.format(
        sdk_version=args.sdk_version or installed_gradio_version(),
        github=args.github,
        categories=", ".join(c.replace("_", " ") for c in categories),
    ), encoding="utf-8")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 2**20
    print(f"built {out} ({size:.0f} MB): {', '.join(categories)}")
    return out


def installed_gradio_version() -> str:
    try:
        import gradio
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("install gradio or pass --sdk-version") from exc
    return gradio.__version__


def upload(folder: Path, repo_id: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi()  # uses HF_TOKEN or the token saved by `hf auth login`
    api.create_repo(repo_id, repo_type="space", space_sdk="gradio", exist_ok=True)
    api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type="space",
                      commit_message="Deploy PatchCore demo")
    print(f"live at https://huggingface.co/spaces/{repo_id} (the first build takes a few minutes)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-id", required=True, help="<hf-username>/<space-name>")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--examples-dir", default="assets/examples")
    ap.add_argument("--categories", nargs="*", help="default: every checkpoint in --models-dir")
    ap.add_argument("--build-dir", default="build/space")
    ap.add_argument("--sdk-version", default=None, help="Gradio version for the Space (default: installed)")
    ap.add_argument("--github", default="https://github.com/eyyupkln/patchcore-anomaly")
    ap.add_argument("--dry-run", action="store_true", help="build the folder but do not upload")
    args = ap.parse_args()

    folder = build(args)
    if not args.dry_run:
        upload(folder, args.repo_id)


if __name__ == "__main__":
    main()
