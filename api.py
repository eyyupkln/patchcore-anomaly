"""REST API for PatchCore models.

    uvicorn api:app --host 0.0.0.0 --port 8000          # interactive docs at /docs

Endpoints:
    GET  /health                   liveness + which categories are available
    GET  /categories               model details per category (backbone, threshold, calibration)
    POST /predict/{category}       multipart image upload -> score, verdict, optional heatmap

Models are read from $PATCHCORE_MODEL_DIR (default: ./models), one <category>.pt per
product, and loaded lazily on first use (restart the service after replacing a model file).
Limits: $PATCHCORE_MAX_UPLOAD_MB (default 10) and $PATCHCORE_MAX_MEGAPIXELS (default 40).
Search: $PATCHCORE_SEARCH (exact | faiss-flat | faiss-ivf | faiss-hnsw) and $PATCHCORE_SEARCH_PARAMS.
"""
from __future__ import annotations

import base64
import io
import os
from functools import cache, lru_cache
from pathlib import Path
from typing import Annotated

import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from patchcore import PatchCore, __version__
from patchcore.inference import UnsupportedImage, analyze
from patchcore.model import checkpoint_info
from patchcore.search import search_settings_from_env

MODEL_DIR = Path(os.environ.get("PATCHCORE_MODEL_DIR", "models"))
MAX_UPLOAD_BYTES = int(os.environ.get("PATCHCORE_MAX_UPLOAD_MB", "10")) * 2**20
# A small file can still decode to a huge image ("decompression bomb"); refuse those before decoding.
MAX_PIXELS = int(float(os.environ.get("PATCHCORE_MAX_MEGAPIXELS", "40")) * 1_000_000)
# Nearest-neighbour search, e.g. PATCHCORE_SEARCH=faiss-hnsw PATCHCORE_SEARCH_PARAMS="ef_search=64".
# Validated here, so a wrong setting stops the service at start-up.
SEARCH, SEARCH_PARAMS = search_settings_from_env()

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
    inference_ms: float
    heatmap_png_base64: str | None = None


def available() -> list[str]:
    return sorted(p.stem for p in MODEL_DIR.glob("*.pt"))


@lru_cache(maxsize=8)
def get_model(category: str) -> PatchCore:
    model = PatchCore.load(MODEL_DIR / f"{category}.pt", search=SEARCH, search_params=SEARCH_PARAMS)
    model.prepare_search()  # build the index once, not inside the first request's timing
    return model


@cache
def get_info(category: str) -> CategoryInfo:
    """Checkpoint metadata only: listing the categories must not load every model into memory."""
    cfg, bank_size = checkpoint_info(MODEL_DIR / f"{category}.pt")
    return CategoryInfo(category=category, backbone=cfg.backbone, coreset_ratio=cfg.coreset_ratio,
                        memory_bank_size=bank_size, threshold=cfg.threshold, calibrated=cfg.is_calibrated,
                        calibration=cfg.calibration)


def require(category: str) -> PatchCore:
    # Only names that exist as files are accepted, so the path can never leave MODEL_DIR.
    if category not in available():
        raise HTTPException(404, f"unknown category {category!r}; available: {available()}")
    return get_model(category)


@app.get("/health", response_model=Health)
def health() -> Health:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return Health(status="ok", version=__version__, device=device, search=SEARCH, categories=available())


@app.get("/categories", response_model=list[CategoryInfo])
def categories() -> list[CategoryInfo]:
    return [get_info(name) for name in available()]


@app.post("/predict/{category}", response_model=PredictionOut)
def predict(
    category: str,
    file: Annotated[UploadFile, File(description="image of one part")],
    heatmap: Annotated[bool, Query(description="include a PNG heatmap overlay (base64)")] = False,
) -> PredictionOut:
    model = require(category)
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"image larger than {MAX_UPLOAD_BYTES // 2**20} MB")
    try:
        image = Image.open(io.BytesIO(data))  # reads the header only
        if image.width * image.height > MAX_PIXELS:
            raise HTTPException(413, f"image has more than {MAX_PIXELS / 1e6:g} megapixels")
        image.load()
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "image has too many pixels") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(400, "file is not a readable image") from exc

    try:
        result = analyze(model, image)
    except UnsupportedImage as exc:
        raise HTTPException(400, str(exc)) from exc
    encoded = None
    if heatmap:
        buf = io.BytesIO()
        Image.fromarray(result.heatmap).save(buf, format="PNG")
        encoded = base64.b64encode(buf.getvalue()).decode()
    return PredictionOut(category=category, score=result.score, threshold=model.config.threshold,
                         is_defect=result.is_defect, inference_ms=1000 * result.seconds,
                         heatmap_png_base64=encoded)
