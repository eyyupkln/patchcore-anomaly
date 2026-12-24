from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def normalize_map(amap: np.ndarray, vmin: float | None = None, vmax: float | None = None) -> np.ndarray:
    vmin = float(amap.min()) if vmin is None else vmin
    vmax = float(amap.max()) if vmax is None else vmax
    return np.clip((amap - vmin) / max(vmax - vmin, 1e-8), 0, 1)


def overlay(image: np.ndarray, amap: np.ndarray, vmin=None, vmax=None, alpha: float = 0.5) -> np.ndarray:
    """Blend a jet-coloured anomaly map over an (H, W, 3) uint8 image."""
    heat = plt.get_cmap("jet")(normalize_map(amap, vmin, vmax))[..., :3]
    blended = (1 - alpha) * image.astype(np.float32) / 255 + alpha * heat
    return (np.clip(blended, 0, 1) * 255).astype(np.uint8)


def save_panel(path: str | Path, image: np.ndarray, mask: np.ndarray, amap: np.ndarray,
               score: float, threshold: float | None, vmin=None, vmax=None) -> None:
    """Save an image | ground truth | prediction panel."""
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
    axes[0].imshow(image)
    axes[0].set_title("input")
    axes[1].imshow(mask, cmap="gray")
    axes[1].set_title("ground truth")
    axes[2].imshow(overlay(image, amap, vmin, vmax))
    verdict = "" if threshold is None else (" (defect)" if score >= threshold else " (ok)")
    axes[2].set_title(f"score {score:.2f}{verdict}")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    path = Path(path)
    # JPEG keeps a full benchmark's panels small enough to commit; PNG works too.
    kwargs = {"pil_kwargs": {"quality": 85}} if path.suffix.lower() in {".jpg", ".jpeg"} else {}
    fig.savefig(path, dpi=100, **kwargs)
    plt.close(fig)
