from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from conftest import run
from PIL import Image

pytest.importorskip("onnx")
onnxruntime = pytest.importorskip("onnxruntime")

from patchcore import PatchCore  # noqa: E402
from patchcore.data import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from patchcore.export import OnnxPatchCore, export_onnx  # noqa: E402
from patchcore.inference import analyze  # noqa: E402


def test_onnx_runtime_scores_like_pytorch(fitted, test_batch, tmp_path):
    engine = OnnxPatchCore(fitted, export_onnx(fitted, tmp_path / "widget.onnx"))
    expected, got = (runtime.predict_detailed(test_batch["image"]) for runtime in (fitted, engine))
    assert torch.allclose(got.scores, expected.scores, rtol=0.01)
    assert torch.allclose(got.anomaly_maps, expected.anomaly_maps, rtol=0.01, atol=0.01)


@pytest.fixture(scope="module")
def page(fake_mvtec, model_dir, tmp_path_factory):
    """The data of the web page for a model that sees the whole picture, and that model."""
    folder = tmp_path_factory.mktemp("page")
    model = PatchCore.load(model_dir / "widget.pt", device="cpu", full_image=True)
    model.save(folder / "models" / "widget.pt")
    data = ["--data-root", fake_mvtec, "--results-dir", folder / "runs"]
    evaluate = ["evaluate.py", *data, "--model-dir", folder / "models", "--category", "widget", "--num-workers", 0]
    export = ["scripts/export_web.py", *data, "--models-dir", folder / "models", "--out", folder]
    for command in (evaluate, [*export, "results"], [*export, "live"]):
        done = run(*command)
        assert done.returncode == 0, done.stderr
    return folder, model


def test_live_inspection_gives_the_same_answers_as_pytorch(page):
    """The JavaScript of the page has no model logic of its own: it feeds this graph and shows what comes out."""
    docs, model = page
    (product,) = json.loads((docs / "model" / "products.json").read_text(encoding="utf-8"))["products"]
    bank = np.fromfile(docs / "model" / "widget.bin", "<f2").reshape(product["bank"])
    session = onnxruntime.InferenceSession(docs / "model" / "model.onnx")
    assert [part["condition"] for part in product["parts"]] == 3 * ["good"] + 4 * ["scratch"]
    for part in product["parts"]:
        with Image.open(docs / "samples" / "widget" / f"{part['file']}.png") as photo:
            expected = analyze(model, photo)
            pixels = (np.asarray(photo, np.float32) / 255 - np.float32(IMAGENET_MEAN)) / np.float32(IMAGENET_STD)
        x = pixels.transpose(2, 0, 1)[None]
        amap, score, distances, nearest, _ = session.run(None, {"picture": x, "bank": bank})
        assert [score, part["score"]] == pytest.approx([expected.score] * 2, rel=0.01)
        assert np.abs(amap - expected.anomaly_map).max() < 0.02 * expected.anomaly_map.max()
        assert (score >= product["threshold"]) == expected.is_defect
        # What the page explains a verdict with: the remembered patch that is most similar to each patch.
        patches = model.embed(torch.from_numpy(x))[0].numpy()
        assert np.linalg.norm(patches - bank[nearest], axis=1) == pytest.approx(distances, rel=0.02)


def test_recorded_results_show_the_clearest_and_the_hardest_pictures(page):
    (product,) = json.loads((page[0] / "results" / "results.json").read_text(encoding="utf-8"))["products"]
    assert [example["group"] for example in product["examples"]] == 4 * ["clear"] + 4 * ["hard"]
    assert [example["condition"] for example in product["examples"]] == (
        3 * ["scratch"] + ["good"] + 2 * ["scratch"] + 2 * ["good"])
    for example in product["examples"]:
        with Image.open(page[0] / "results" / "widget" / f"{example['file']}_map.png") as image:
            assert (np.asarray(image).max() > 150) == (example["condition"] != "good")  # 100 is the red line
