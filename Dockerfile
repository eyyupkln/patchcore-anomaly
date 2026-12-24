# REST API for PatchCore models (CPU).
#
#   docker build -t patchcore-api .
#   docker run -p 8000:8000 -v "$PWD/models:/models:ro" patchcore-api
#   docker run ... -e PATCHCORE_SEARCH=faiss-hnsw patchcore-api     # faster CPU search
#   open http://localhost:8000/docs
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PATCHCORE_MODEL_DIR=/models \
    TORCH_HOME=/opt/torch

WORKDIR /app

# CPU-only PyTorch first: keeps the image ~1 GB smaller than the default CUDA wheels.
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md LICENSE ./
COPY patchcore ./patchcore
RUN pip install ".[serve,faiss]"

# Bake the ImageNet weights into the image: no 100+ MB download on the first request,
# and the container also works without internet access.
RUN python -c "from torchvision.models import ResNet18_Weights as R, Wide_ResNet50_2_Weights as W; \
W.IMAGENET1K_V1.get_state_dict(progress=False); R.IMAGENET1K_V1.get_state_dict(progress=False)" \
    && chmod -R a+rX /opt/torch

COPY api.py ./

RUN useradd --create-home --uid 1000 app && mkdir -p /models && chown app /models
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
