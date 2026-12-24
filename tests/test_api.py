from __future__ import annotations

import base64
import importlib
import io
from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import damaged_png
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture(scope="module")
def client(model_dir, monkeypatch_module):
    monkeypatch_module.setenv("PATCHCORE_MODEL_DIR", str(model_dir))
    monkeypatch_module.setenv("PATCHCORE_MAX_UPLOAD_MB", "1")
    monkeypatch_module.setenv("PATCHCORE_MAX_MEGAPIXELS", "0.02")  # 20 000 px: the 96 px test images fit
    import api

    api = importlib.reload(api)  # pick up the environment
    return TestClient(api.app)


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def png_bytes(path) -> bytes:
    buf = io.BytesIO()
    Image.open(path).save(buf, format="PNG")
    return buf.getvalue()


def test_health_lists_categories(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["categories"] == ["widget"]


def test_categories_expose_calibration(client):
    (info,) = client.get("/categories").json()
    assert info["category"] == "widget" and info["calibrated"] is True and info["threshold"] > 0


def test_predict_defect_and_good(client, fake_mvtec):
    test = fake_mvtec / "widget" / "test"
    bad = client.post("/predict/widget", files={"file": ("x.png", png_bytes(test / "scratch" / "000.png"))})
    good = client.post("/predict/widget", files={"file": ("y.png", png_bytes(test / "good" / "000.png"))})
    assert bad.status_code == good.status_code == 200
    assert bad.json()["is_defect"] is True and good.json()["is_defect"] is False
    assert bad.json()["score"] > good.json()["score"]
    assert bad.json()["heatmap_png_base64"] is None


def test_predict_returns_a_decodable_heatmap(client, fake_mvtec):
    img = png_bytes(fake_mvtec / "widget" / "test" / "scratch" / "001.png")
    r = client.post("/predict/widget?heatmap=true", files={"file": ("x.png", img)})
    heat = Image.open(io.BytesIO(base64.b64decode(r.json()["heatmap_png_base64"])))
    assert heat.size == (96, 96)


@pytest.mark.parametrize("category", ["nope", "..%2Fwidget", "widget.pt"])
def test_unknown_or_malicious_category_is_404(client, fake_mvtec, category):
    img = png_bytes(fake_mvtec / "widget" / "test" / "good" / "000.png")
    assert client.post(f"/predict/{category}", files={"file": ("x.png", img)}).status_code == 404


def test_unreadable_image_is_400(client, fake_mvtec):
    for data in (b"not an image", damaged_png(fake_mvtec / "widget" / "test" / "good" / "000.png")):
        assert client.post("/predict/widget", files={"file": ("x.png", data)}).status_code == 400


def test_upload_limit_is_413(client):
    assert client.post("/predict/widget", files={"file": ("x.png", b"0" * (2**20 + 10))}).status_code == 413


# ------------------------------------------------------------------ regression tests (1.2 review)
def test_too_many_pixels_is_413_before_decoding(client):
    buf = io.BytesIO()
    Image.new("L", (200, 200)).save(buf, format="PNG")  # tiny file, 40 000 px
    assert client.post("/predict/widget", files={"file": ("big.png", buf.getvalue())}).status_code == 413


def test_extreme_aspect_ratio_is_400(client):
    """Scaling the short side to the input size would turn this 1 KB file into gigabytes."""
    buf = io.BytesIO()
    Image.new("RGB", (6000, 3)).save(buf, format="PNG")
    r = client.post("/predict/widget", files={"file": ("line.png", buf.getvalue())})
    assert r.status_code == 400 and "6000 x 3" in r.json()["detail"]


def test_listing_categories_does_not_load_the_models(client, monkeypatch):
    """Loading every model to read its settings took 14 s and 3 GB with 15 categories."""
    import api

    api.get_model.cache_clear()
    api.get_info.cache_clear()
    monkeypatch.setattr(api.PatchCore, "load", lambda *a, **k: pytest.fail("a model was loaded"))
    (info,) = client.get("/categories").json()
    assert info["backbone"] == "resnet18" and info["memory_bank_size"] == 360


def test_parallel_first_requests_do_not_break_the_service(client, fake_mvtec):
    """Two backbones traced at once left torch.nn.Module patched: every later request failed until a restart."""
    import api
    from patchcore.model import shared_backbone

    img = png_bytes(fake_mvtec / "widget" / "test" / "good" / "000.png")

    def score(_=None) -> float:
        return client.post("/predict/widget", files={"file": ("x.png", img)}).json()["score"]

    expected = score()
    api.get_model.cache_clear()  # as after a restart
    shared_backbone.cache_clear()
    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(score, range(8))) == pytest.approx([expected] * 8, rel=1e-4)


def test_16_bit_png_scores_like_its_8_bit_version(client, fake_mvtec):
    import numpy as np

    path = fake_mvtec / "widget" / "test" / "scratch" / "000.png"
    grey8 = np.asarray(Image.open(path).convert("L"))
    buf8, buf16 = io.BytesIO(), io.BytesIO()
    Image.fromarray(grey8).save(buf8, format="PNG")
    Image.fromarray(grey8.astype(np.uint16) * 257).save(buf16, format="PNG")  # same picture, 16-bit
    r8 = client.post("/predict/widget", files={"file": ("a.png", buf8.getvalue())}).json()
    r16 = client.post("/predict/widget", files={"file": ("b.png", buf16.getvalue())}).json()
    assert r16["score"] == pytest.approx(r8["score"], rel=1e-3)


def test_search_method_is_configurable_by_environment(fake_mvtec, client):
    pytest.importorskip("faiss")
    import api
    from patchcore.search import FaissSearch

    # The exact score must be taken before the reload: every client shares the module's globals,
    # so afterwards even the old client would search with FAISS.
    img = png_bytes(fake_mvtec / "widget" / "test" / "scratch" / "000.png")
    assert client.get("/health").json()["search"] == "exact"
    exact = client.post("/predict/widget", files={"file": ("x.png", img)}).json()
    mp = pytest.MonkeyPatch()
    try:
        mp.setenv("PATCHCORE_SEARCH", "faiss-hnsw")
        mp.setenv("PATCHCORE_SEARCH_PARAMS", "ef_search=128, m=32")
        faiss_client = TestClient(importlib.reload(api).app)
        assert faiss_client.get("/health").json()["search"] == "faiss-hnsw"
        fast = faiss_client.post("/predict/widget", files={"file": ("x.png", img)}).json()
        searcher = api.get_model("widget")._searcher
        assert isinstance(searcher, FaissSearch) and searcher.params["ef_search"] == 128
        assert fast["score"] == pytest.approx(exact["score"], rel=1e-3)
    finally:
        mp.undo()
        importlib.reload(api)  # back to exact search for the tests that follow


def test_invalid_search_settings_stop_the_service_at_start_up(client):
    import api

    mp = pytest.MonkeyPatch()
    try:
        mp.setenv("PATCHCORE_SEARCH", "faiss-hnsw")
        mp.setenv("PATCHCORE_SEARCH_PARAMS", "ef=64")  # typo for ef_search
        with pytest.raises(ValueError, match="has no parameter 'ef'"):
            importlib.reload(api)
    finally:
        mp.undo()
        importlib.reload(api)
