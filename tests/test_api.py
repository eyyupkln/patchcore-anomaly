from __future__ import annotations

import base64
import importlib
import io
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from patchcore.model import PatchCore, shared_backbone  # noqa: E402


@pytest.fixture(scope="module")
def api(model_dir):
    with pytest.MonkeyPatch.context() as env:
        env.setenv("PATCHCORE_MODEL_DIR", str(model_dir))
        env.setenv("PATCHCORE_MAX_UPLOAD_MB", "1")
        env.setenv("PATCHCORE_MAX_MEGAPIXELS", "0.02")  # 20 000 pixels: the 96 px test pictures fit
        import api

        yield importlib.reload(api)  # it reads the settings when it is loaded


@pytest.fixture(scope="module")
def client(api):
    return TestClient(api.app)


def png(picture: Image.Image) -> bytes:
    file = io.BytesIO()
    picture.save(file, "PNG")
    return file.getvalue()


def test_models_are_listed_without_loading_them(client, monkeypatch):
    """With 15 products, loading them only for this took 14 seconds and 3 GB."""
    monkeypatch.setattr(PatchCore, "load", lambda *args, **kwargs: pytest.fail("a model was loaded"))
    assert client.get("/health").json()["categories"] == ["widget"]
    (info,) = client.get("/categories").json()
    assert info["calibrated"] and info["threshold"] > 0 and info["memory_bank_size"] == 360


def test_web_page_comes_with_the_models(client):
    assert "PatchCore" in client.get("/").text and client.get("/js/page.js").status_code == 200
    (model,) = client.get("/server.json").json()
    assert model["name"] == "widget" and model["threshold"] > 0 and len(model["normal_scores"]) == 10


def test_predict_returns_verdict_and_pictures(client, fake_mvtec):
    for kind in ("good", "scratch"):
        photo = (fake_mvtec / "widget" / "test" / kind / "001.png").read_bytes()
        answer = client.post("/predict/widget?heatmap=true&grey_map=true", files={"file": photo}).json()
        heatmap, grey = (Image.open(io.BytesIO(base64.b64decode(answer[f"{name}_png_base64"])))
                         for name in ("heatmap", "grey_map"))
        assert answer["is_defect"] == (answer["score"] >= answer["threshold"]) == (kind == "scratch")
        assert heatmap.size == (192, 192)
        assert (np.asarray(grey).max() > 150) == (kind == "scratch")  # 100 is the red line


def test_small_picture_can_be_judged_by_what_stands_out(client, fake_mvtec):
    """Enlarged, it is soft everywhere, so every patch is far from the memory."""
    def ask(kind: str, relative: bool) -> dict:
        with Image.open(fake_mvtec / "widget" / "test" / kind / "000.png") as photo:
            small = png(photo.resize((48, 48)))
        return client.post(f"/predict/widget?relative={relative}", files={"file": small}).json()

    plain, corrected, defect = ask("good", False), ask("good", True), ask("scratch", True)
    assert plain["score"] == pytest.approx(corrected["raw_score"], rel=0.01)
    assert plain["score"] > 1.2 * corrected["score"]
    assert defect["score"] > 3 * corrected["score"]


def test_bad_uploads_are_refused(client, fake_mvtec):
    good = (fake_mvtec / "widget" / "test" / "good" / "000.png").read_bytes()
    for upload, code in [
        (b"not a picture", 400),
        (good[:2000], 400),  # damaged
        (bytes(2**20 + 1), 413),  # more than 1 MB
        (png(Image.new("L", (200, 200))), 413),  # a small file, but too many pixels
        (png(Image.new("L", (6000, 3))), 400),  # scaled to the input size, it would become gigabytes
    ]:
        assert client.post("/predict/widget", files={"file": upload}).status_code == code
    for category in ("unknown", "..%2Fwidget", "widget.pt"):
        assert client.post(f"/predict/{category}", files={"file": good}).status_code in (404, 405)


def test_parallel_first_requests_do_not_break_the_service(api, client, fake_mvtec):
    """Two backbones that were prepared at the same time once left every later request failing until a restart."""
    photo = (fake_mvtec / "widget" / "test" / "good" / "000.png").read_bytes()

    def score(_=None) -> float:
        return client.post("/predict/widget", files={"file": photo}).json()["score"]

    expected = score()
    api.get_model.cache_clear()  # as after a restart
    shared_backbone.cache_clear()
    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(score, range(8))) == pytest.approx([expected] * 8, rel=0.01)
