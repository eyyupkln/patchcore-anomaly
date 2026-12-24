from __future__ import annotations

import pytest
import torch

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from patchcore.export import OnnxPatchCore, export_onnx  # noqa: E402


def test_onnx_matches_pytorch(fitted, test_batch, tmp_path):
    path = export_onnx(fitted, tmp_path / "widget.onnx")
    engine = OnnxPatchCore(fitted, path, threads=1)
    x = test_batch["image"]
    ref = fitted.predict_detailed(x)
    got = engine.predict_detailed(x)  # batch of 8 also checks the dynamic batch axis

    def rel(a, b):
        return float((a - b).abs().max() / b.abs().max())

    assert rel(got.scores, ref.scores) < 1e-4
    assert rel(got.anomaly_maps, ref.anomaly_maps) < 1e-3


def test_onnx_patch_features_match(fitted, tmp_path):
    path = export_onnx(fitted, tmp_path / "widget.onnx")
    engine = OnnxPatchCore(fitted, path)
    x = torch.randn(2, 3, 96, 96)
    ref, _ = fitted.embed(x)
    got = torch.from_numpy(engine.embed(x)).reshape(ref.shape)
    assert torch.allclose(got, ref, rtol=1e-4, atol=1e-4)
