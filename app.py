"""Gradio demo: upload a product image, get an anomaly heatmap and a verdict.

Run locally:   python app.py
On HF Spaces:  this file is the entry point; put checkpoints in models/.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

from patchcore import PatchCore
from patchcore.data import image_transform
from patchcore.visualize import overlay

MODEL_DIR = Path("models")
EXAMPLE_DIR = Path("assets/examples")


def available_categories() -> list[str]:
    return sorted(p.stem for p in MODEL_DIR.glob("*.pt"))


@lru_cache(maxsize=4)
def get_model(category: str) -> PatchCore:
    return PatchCore.load(MODEL_DIR / f"{category}.pt")


def run(image: Image.Image, category: str):
    if image is None or not category:
        return None, "Upload an image and choose a category."
    model = get_model(category)
    cfg = model.config
    tf = image_transform(cfg.image_size, cfg.crop_size)
    x = tf(image.convert("RGB")).unsqueeze(0)

    score, amap = model.predict(x)
    score = float(score[0])
    amap = amap[0].numpy()

    # Show the same centre crop the model saw, so the heatmap lines up.
    shown = image.convert("RGB").resize(
        (round(image.width * cfg.image_size / min(image.size)), round(image.height * cfg.image_size / min(image.size)))
    )
    left = (shown.width - cfg.crop_size) // 2
    top = (shown.height - cfg.crop_size) // 2
    shown = np.array(shown.crop((left, top, left + cfg.crop_size, top + cfg.crop_size)))

    heat = overlay(shown, amap, cfg.map_min, cfg.map_max)
    if cfg.threshold is None:
        verdict = f"Anomaly score: {score:.3f}  (run evaluate.py to calibrate a threshold)"
    else:
        label = "DEFECT" if score >= cfg.threshold else "OK"
        verdict = f"**{label}** — score {score:.3f} (threshold {cfg.threshold:.3f})"
    return Image.fromarray(heat).resize((448, 448), Image.BICUBIC), verdict


def build_demo() -> gr.Blocks:
    cats = available_categories()
    with gr.Blocks(title="PatchCore Anomaly Detection") as demo:
        gr.Markdown(
            "# PatchCore — Industrial Anomaly Detection\n"
            "Trained only on **defect-free** images. Red regions are the parts that look least like anything "
            "the model has seen as normal."
        )
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="pil", label="Product image")
                cat = gr.Dropdown(cats, value=cats[0] if cats else None, label="Category")
                btn = gr.Button("Detect", variant="primary")
            with gr.Column():
                out_img = gr.Image(label="Anomaly heatmap")
                out_txt = gr.Markdown()
        btn.click(run, [inp, cat], [out_img, out_txt])

        examples = sorted(EXAMPLE_DIR.glob("*/*.png"))
        if examples:
            gr.Examples([[str(p), p.parent.name] for p in examples], [inp, cat])
    return demo


if __name__ == "__main__":
    build_demo().launch()
