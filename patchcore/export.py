"""ONNX export, and an ONNX Runtime predictor.

On a server, the backbone is what gets exported (`export_onnx`). The nearest-neighbour search and
scoring stay in PyTorch (`PatchCore.predict_from_embeddings`), which keeps one implementation of the
scoring logic for both runtimes. A browser has no PyTorch, so there the graph has to hold everything
(`export_whole_model`, used by scripts/export_web.py).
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


class _WholeModel(torch.nn.Module):
    """picture (1, 3, H, W) and float16 memory bank (M, D) -> anomaly map (H, W), score, for each of the h*w patches
    its distance to the nearest memory entry and the number of that entry, and the mean patch feature (D), which tells
    the products apart."""

    def __init__(self, model: PatchCore):
        super().__init__()
        self.model = model
        self.embed = _Embedder(model)
        self.size = model.config.crop_size
        self.grid = model.embed(torch.zeros(1, 3, self.size, self.size))[1]  # (1, h, w) patches

    def forward(self, picture: torch.Tensor, bank: torch.Tensor):
        bank = bank.float()
        emb = self.embed(picture)[0]
        # |x|^2 + |m|^2 - 2 x.m: exported, torch.cdist would need patches x M x D numbers at once (gigabytes).
        squared = (emb * emb).sum(1, keepdim=True) + (bank * bank).sum(1) - 2 * emb @ bank.T
        dist, nearest = squared.clamp(min=0).sqrt().min(dim=1)
        scores, _, patch_scores = self.model._score_patches(emb, dist, nearest, *self.grid, bank)
        anomaly_map = self.model._to_maps(patch_scores, (self.size, self.size))[0]
        # Browsers handle 32-bit integers more easily than 64-bit ones.
        return anomaly_map, scores[0], dist, nearest.int(), emb.mean(dim=0)


def _export(module: torch.nn.Module, inputs: tuple, path: str | Path, **kwargs) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False  # the TorchScript exporter handles these graphs without extra dependencies
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # tracer warnings about shape-dependent Python code
        torch.onnx.export(module.eval(), inputs, str(path), **kwargs)
    return path


def export_onnx(model: PatchCore, path: str | Path, opset: int = 17) -> Path:
    """Export ``model``'s feature pipeline to ONNX with a dynamic batch dimension."""
    dummy = torch.randn(1, 3, model.config.crop_size, model.config.crop_size)
    return _export(_Embedder(model), (dummy,), path, opset_version=opset,
                   input_names=["images"], output_names=["patch_features"],
                   dynamic_axes={"images": {0: "batch"}, "patch_features": {0: "batch"}})


def export_whole_model(model: PatchCore, path: str | Path, opset: int = 17) -> Path:
    """Export everything from the picture to the score as one graph; the memory bank is its second input.

    Large weights are stored as float16 and cast back when the file is loaded, which halves its size.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    dummy = torch.randn(1, 3, model.config.crop_size, model.config.crop_size)
    path = _export(_WholeModel(model), (dummy, model.memory_bank.cpu().half()), path, opset_version=opset,
                   input_names=["picture", "bank"],
                   output_names=["anomaly_map", "score", "distances", "nearest", "signature"],
                   dynamic_axes={"bank": {0: "entries"}})
    proto = onnx.load(path)
    graph = proto.graph
    for weights in [w for w in graph.initializer if w.data_type == TensorProto.FLOAT and np.prod(w.dims) > 1000]:
        half = numpy_helper.from_array(numpy_helper.to_array(weights).astype(np.float16), f"{weights.name}_f16")
        graph.initializer.remove(weights)
        graph.initializer.append(half)
        graph.node.insert(0, helper.make_node("Cast", [half.name], [weights.name], to=TensorProto.FLOAT))
    onnx.checker.check_model(proto)
    onnx.save(proto, path)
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
