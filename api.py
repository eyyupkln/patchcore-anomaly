"""REST API for PatchCore models.

    uvicorn api:app --port 8000          # web page at http://localhost:8000, interactive docs at /docs

Endpoints:
    GET  /                         the web page of docs/, which inspects pictures with the models below
    GET  /health                   liveness + which categories are available
    GET  /categories               model details per category (backbone, threshold, calibration)
    POST /predict/{category}       multipart image upload -> score, verdict, drift warning, optional heatmap or grey map

Models are read from $PATCHCORE_MODEL_DIR (default: ./models), one <category>.pt per
product, and loaded lazily on first use (restart the service after replacing a model file).
Limits: $PATCHCORE_MAX_UPLOAD_MB (default 10) and $PATCHCORE_MAX_MEGAPIXELS (default 40).
Search: $PATCHCORE_SEARCH (exact | faiss-flat | faiss-ivf | faiss-hnsw) and $PATCHCORE_SEARCH_PARAMS.
"""
from __future__ import annotations

import base64
import io
import os
import threading
from functools import cache, lru_cache
from pathlib import Path
from typing import Annotated

import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from patchcore import PatchCore, __version__
from patchcore.inference import UnsupportedImage, analyze
from patchcore.model import PatchCoreConfig, checkpoint_info
from patchcore.search import search_settings_from_env
from patchcore.visualize import grey_map as draw_grey_map

MODEL_DIR = Path(os.environ.get("PATCHCORE_MODEL_DIR", "models"))
PAGE_DIR = Path(__file__).resolve().parent / "docs"  # not in the Docker image
MAX_UPLOAD_BYTES = int(float(os.environ.get("PATCHCORE_MAX_UPLOAD_MB", "10")) * 2**20)
# A small file can still decode to a huge image ("decompression bomb"); refuse those before decoding.
MAX_PIXELS = int(float(os.environ.get("PATCHCORE_MAX_MEGAPIXELS", "40")) * 1_000_000)
# Nearest-neighbour search, e.g. PATCHCORE_SEARCH=faiss-ivf PATCHCORE_SEARCH_PARAMS="nprobe=24".
# Validated here, so a wrong setting stops the service at start-up.
SEARCH, SEARCH_PARAMS = search_settings_from_env()
# Only one request at a time loads or runs a model. Building a backbone is not thread-safe: torch.fx patches
# torch.nn.Module while it traces the network, and overlapping first requests left every later one failing until
# a restart. The lock costs little, since PyTorch already uses every core for one image: with 8 parallel clients
# throughput was about 10 % lower, and the service needed less memory.
MODEL_LOCK = threading.Lock()

app = FastAPI(
    title="PatchCore anomaly detection",
    version=__version__,
    description="Detects defects on industrial parts with models trained only on defect-free images.",
)


class Health(BaseModel):
    status: str
    version: str
    device: str
    search: str
    categories: list[str]


class CategoryInfo(BaseModel):
    category: str
    backbone: str
    coreset_ratio: float
    memory_bank_size: int
    threshold: float | None
    calibrated: bool
    calibration: dict | None


class PredictionOut(BaseModel):
    category: str
    score: float
    threshold: float | None
    is_defect: bool | None
    drift_warning: bool | None  # the whole picture looks unfamiliar: check camera, light and focus
    raw_score: float  # the score without the correction that relative=true makes
    inference_ms: float
    heatmap_png_base64: str | None = None
    grey_map_png_base64: str | None = None


def available() -> list[str]:
    return sorted(p.stem for p in MODEL_DIR.glob("*.pt"))


@lru_cache(maxsize=8)
def get_model(category: str) -> PatchCore:
    model = PatchCore.load(MODEL_DIR / f"{category}.pt", search=SEARCH, search_params=SEARCH_PARAMS)
    model.prepare_search()  # build the index once, not inside the first request's timing
    return model


@cache
def get_settings(category: str) -> tuple[PatchCoreConfig, int]:
    """Checkpoint metadata only: listing the categories must not load every model into memory."""
    return checkpoint_info(MODEL_DIR / f"{category}.pt")


def get_info(category: str) -> CategoryInfo:
    cfg, bank_size = get_settings(category)
    # Without the score of every single training image, which only the web page needs.
    calibration = cfg.calibration and {k: v for k, v in cfg.calibration.items() if k != "normal_scores"}
    return CategoryInfo(category=category, backbone=cfg.backbone, coreset_ratio=cfg.coreset_ratio,
                        memory_bank_size=bank_size, threshold=cfg.threshold, calibrated=cfg.is_calibrated,
                        calibration=calibration)


def require(category: str) -> None:
    # Only names that exist as files are accepted, so the path can never leave MODEL_DIR.
    if category not in available():
        raise HTTPException(404, f"unknown category {category!r}; available: {available()}")


@app.get("/health", response_model=Health)
async def health() -> Health:  # async: answered at once, even while every worker thread waits for the model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return Health(status="ok", version=__version__, device=device, search=SEARCH, categories=available())


@app.get("/categories", response_model=list[CategoryInfo])
def categories() -> list[CategoryInfo]:
    return [get_info(name) for name in available()]


def sample_parts(category: str) -> list[dict]:
    """Pictures to try a model on: docs/samples/<category>/<condition>_<number>.jpg, where the condition is "good" or
    the kind of defect. A file <condition>_<number>_truth.png next to it shows where the defect is."""
    parts = []
    for photo in sorted((PAGE_DIR / "samples" / category).glob("?*_*.jpg")):
        truth = photo.with_name(f"{photo.stem}_truth.png")
        parts.append({"file": photo.stem, "condition": photo.stem.rpartition("_")[0], "masked": truth.exists()})
    return sorted(parts, key=lambda part: part["condition"] != "good")  # good ones first


@app.get("/server.json", include_in_schema=False)
def models_for_the_page() -> list[dict]:
    """What the web page needs to know about the models. Without this API it finds the file docs/server.json instead."""
    models = []
    for name in available():
        cfg, bank_size = get_settings(name)
        models.append({
            "name": name, "backbone": cfg.backbone, "bank": [bank_size], "threshold": cfg.threshold,
            "size": cfg.crop_size,
            "inside": 1 if cfg.full_image else cfg.crop_size / cfg.image_size,  # share of the shorter side that it sees
            "normal_scores": (cfg.calibration or {}).get("normal_scores", []),
            "parts": sample_parts(name),
        })
    return models


@app.post("/predict/{category}", response_model=PredictionOut)
def predict(
    category: str,
    file: Annotated[UploadFile, File(description="image of one part")],
    heatmap: Annotated[bool, Query(description="include a PNG heatmap overlay (base64)")] = False,
    grey_map: Annotated[bool, Query(description="include the anomaly map as a grey PNG (100: on the line)")] = False,
    cropped: Annotated[bool, Query(description="the picture shows only the area that the model inspects")] = False,
    relative: Annotated[bool, Query(description="for pictures with too few pixels: judge only what stands out "
                                                "from the rest of the picture")] = False,
) -> PredictionOut:
    require(category)
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"image larger than {MAX_UPLOAD_BYTES / 2**20:g} MB")
    try:
        image = Image.open(io.BytesIO(data))  # reads the header only
        too_large = image.width * image.height > MAX_PIXELS
        if not too_large:
            image.load()
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "image has too many pixels") from exc
    except Exception as exc:  # damaged files make Pillow raise almost any type, e.g. SyntaxError or RuntimeError
        raise HTTPException(400, "file is not a readable image") from exc
    if too_large:
        raise HTTPException(413, f"image has more than {MAX_PIXELS / 1e6:g} megapixels")

    try:
        with MODEL_LOCK:
            model = get_model(category)
            result = analyze(model, image, draw=heatmap, cropped=cropped, relative=relative)
    except UnsupportedImage as exc:
        raise HTTPException(400, str(exc)) from exc
    cfg = model.config
    levels = None
    if grey_map and cfg.threshold is not None:
        # Models from before version 1.2 have no calibrated red line; there the threshold of the score takes its place.
        line = cfg.map_max if cfg.is_calibrated else cfg.threshold
        levels = draw_grey_map(result.anomaly_map, cfg.map_min or 0.0, line)
    return PredictionOut(category=category, score=result.score, threshold=cfg.threshold,
                         is_defect=result.is_defect, drift_warning=result.drift_warning, raw_score=result.raw_score,
                         inference_ms=1000 * result.seconds,
                         heatmap_png_base64=png_base64(Image.fromarray(result.heatmap)) if heatmap else None,
                         grey_map_png_base64=levels and png_base64(levels))


def png_base64(picture: Image.Image) -> str:
    buf = io.BytesIO()
    picture.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


if PAGE_DIR.is_dir():  # last, because it answers every path that is left
    app.mount("/", StaticFiles(directory=PAGE_DIR, html=True), name="page")
