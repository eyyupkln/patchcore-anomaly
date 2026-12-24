"""ONNX export of the feature extractor + patch aggregation, and an ONNX Runtime predictor.

The backbone is the expensive part of PatchCore, so it is what gets exported. The
nearest-neighbour search and scoring stay in PyTorch (`PatchCore.predict_from_embeddings`),
which keeps one implementation of the scoring logic for both runtimes.
"""
from __future__ import annotations

import copy
import inspect
import warnings
from pathlib import Path

import numpy as np
import torch

from .model import PatchCore, Prediction


class _Embedder(torch.nn.Module):
    """images (B, 3, H, W) -> patch features (B, h*w, D)."""

    def __init__(self, model: PatchCore):
        super().__init__()
        # A CPU copy, because the original backbone is shared with every other loaded model.
        self.extractor = copy.deepcopy(model.extractor).cpu()
        self.aggregate = model.aggregate

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.aggregate(self.extractor(images))


def export_onnx(model: PatchCore, path: str | Path, opset: int = 17) -> Path:
    """Export ``model``'s feature pipeline to ONNX with a dynamic batch dimension."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = _Embedder(model).eval()
    dummy = torch.randn(1, 3, model.config.crop_size, model.config.crop_size)
    kwargs = dict(input_names=["images"], output_names=["patch_features"], opset_version=opset,
                  dynamic_axes={"images": {0: "batch"}, "patch_features": {0: "batch"}})
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False  # the TorchScript exporter handles this graph without extra dependencies
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # tracer warnings about shape-dependent Python code
        torch.onnx.export(wrapper, (dummy,), str(path), **kwargs)
    return path


class OnnxPatchCore:
    """Runs the exported backbone with ONNX Runtime and scores with the PatchCore memory bank."""

    def __init__(self, model: PatchCore, onnx_path: str | Path, threads: int | None = None):
        import onnxruntime as ort  # optional dependency: pip install ".[onnx]"

        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        # Without this, idle ORT threads keep spinning and slow down the PyTorch search that follows.
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        self.model = model
        side = model.config.crop_size
        # Grid size of the feature map, read once from a dummy run.
        out = self.session.run(None, {"images": np.zeros((1, 3, side, side), np.float32)})[0]
        self.grid = int(round(out.shape[1] ** 0.5))

    def embed(self, images: torch.Tensor) -> np.ndarray:
        return self.session.run(None, {"images": images.cpu().numpy().astype(np.float32)})[0]

    def predict_detailed(self, images: torch.Tensor) -> Prediction:
        feats = torch.from_numpy(self.embed(images))
        b = feats.shape[0]
        emb = feats.reshape(-1, feats.shape[-1])
        return self.model.predict_from_embeddings(emb, (b, self.grid, self.grid), tuple(images.shape[-2:]))
