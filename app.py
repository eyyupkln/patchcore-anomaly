"""Gradio demo: upload a product image, get an anomaly heatmap and a verdict.

Run locally:   python app.py
On HF Spaces:  this file is the entry point; checkpoints live in models/.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
from PIL import Image

from patchcore import PatchCore
from patchcore.inference import UnsupportedImage, analyze
from patchcore.search import search_settings_from_env

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
EXAMPLE_DIR = ROOT / "assets" / "examples"
# Optional faster search, e.g. PATCHCORE_SEARCH=faiss-hnsw (set as a Space variable); validated at start-up.
SEARCH, SEARCH_PARAMS = search_settings_from_env()

DESCRIPTION = """
# PatchCore — Industrial Anomaly Detection

The model was trained **only on defect-free images** of each product. It flags the regions that look
least like anything it has seen as normal — no defect was ever labelled, and the OK/DEFECT threshold
was also set from defect-free images only (target false-alarm rate: 1 %).
Choose the product category that matches your image, or click one of the examples.

[Code on GitHub](https://github.com/eyyupkln/patchcore-anomaly) ·
[Paper](https://arxiv.org/abs/2106.08265) ·
Example images: [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) (CC BY-NC-SA 4.0)
"""


def available_categories() -> list[str]:
    return sorted(p.stem for p in MODEL_DIR.glob("*.pt"))


@lru_cache(maxsize=8)
def get_model(category: str) -> PatchCore:
    model = PatchCore.load(MODEL_DIR / f"{category}.pt", search=SEARCH, search_params=SEARCH_PARAMS)
    model.prepare_search()
    return model


def run(image: Image.Image | None, category: str | None):
    if image is None or not category:
        return None, "Upload an image and choose a category."
    try:
        result = analyze(get_model(category), image)
    except UnsupportedImage as exc:
        return None, f"This image cannot be analysed: {exc}."
    threshold = get_model(category).config.threshold
    if result.is_defect is None:
        verdict = f"Anomaly score **{result.score:.3f}** (this model has no threshold — retrain it with train.py)"
    else:
        label = "🔴 DEFECT" if result.is_defect else "🟢 OK"
        verdict = f"## {label}\nAnomaly score **{result.score:.3f}** · threshold {threshold:.3f}"
        if not get_model(category).is_calibrated:
            verdict += " (legacy threshold)"
    verdict += f"\n\n<sub>Inference: {result.seconds * 1000:.0f} ms</sub>"
    heat = Image.fromarray(result.heatmap).resize((448, 448), Image.Resampling.BICUBIC)
    return heat, verdict


def build_demo() -> gr.Blocks:
    cats = available_categories()
    with gr.Blocks(title="PatchCore Anomaly Detection") as demo:
        gr.Markdown(DESCRIPTION)
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="pil", label="Product image")
                cat = gr.Dropdown(cats, value=cats[0] if cats else None, label="Category")
                btn = gr.Button("Detect", variant="primary")
            with gr.Column():
                out_img = gr.Image(label="Anomaly heatmap (red = anomalous)")
                out_txt = gr.Markdown()
        btn.click(run, [inp, cat], [out_img, out_txt])

        # Only examples whose category has a model; others would fail when clicked.
        examples = [p for p in sorted(EXAMPLE_DIR.glob("*/*.png")) if p.parent.name in cats]
        if examples:
            gr.Examples(
                [[str(p), p.parent.name] for p in examples],
                inputs=[inp, cat],
                outputs=[out_img, out_txt],
                fn=run,
                run_on_click=True,
                examples_per_page=12,
            )
    return demo


if __name__ == "__main__":
    build_demo().launch()
