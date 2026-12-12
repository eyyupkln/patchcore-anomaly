"""PatchCore implemented from scratch in plain PyTorch.

Reference: Roth et al., "Towards Total Recall in Industrial Anomaly Detection",
CVPR 2022. https://arxiv.org/abs/2106.08265

Pipeline:
    1. Extract mid-level features (layer2 + layer3) from an ImageNet backbone.
    2. Aggregate each patch with its 3x3 neighbourhood (local context).
    3. Store the patch features of *normal* training images in a memory bank,
       reduced with greedy coreset subsampling.
    4. At test time, a patch's anomaly score is its distance to the nearest
       memory-bank entry. The image score is the maximum patch score.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision import models
from torchvision.models.feature_extraction import create_feature_extractor
from torchvision.transforms.functional import gaussian_blur
from tqdm import tqdm

from .coreset import greedy_coreset

BACKBONES = {
    "wide_resnet50_2": (models.wide_resnet50_2, models.Wide_ResNet50_2_Weights.IMAGENET1K_V1),
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
}


@dataclass
class PatchCoreConfig:
    backbone: str = "wide_resnet50_2"
    layers: tuple[str, ...] = ("layer2", "layer3")
    feature_dim: int = 1024
    coreset_ratio: float = 0.1
    image_size: int = 256
    crop_size: int = 224
    blur_sigma: float = 4.0
    pretrained: bool = True
    # Filled in by evaluate.py so the demo can make decisions without the test set.
    threshold: float | None = None
    map_min: float | None = None
    map_max: float | None = None
    extra: dict = field(default_factory=dict)


class PatchCore(torch.nn.Module):
    def __init__(self, config: PatchCoreConfig | None = None, device: str | None = None):
        super().__init__()
        self.config = config or PatchCoreConfig()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        builder, weights = BACKBONES[self.config.backbone]
        if self.config.pretrained:
            net = builder(weights=weights)
        else:  # random init (tests): fixed seed so a saved model reloads identically
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(0)
                net = builder(weights=None)
        self.extractor = create_feature_extractor(net, return_nodes=list(self.config.layers))
        self.extractor.eval().to(self.device)
        for p in self.extractor.parameters():
            p.requires_grad_(False)

        self.memory_bank: torch.Tensor | None = None

    # ------------------------------------------------------------------ features
    @torch.no_grad()
    def embed(self, images: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
        """Return (B*H*W, C) patch features and the (B, H, W) grid shape."""
        feats = self.extractor(images.to(self.device))
        feats = [F.avg_pool2d(feats[name], kernel_size=3, stride=1, padding=1) for name in self.config.layers]
        size = feats[0].shape[-2:]
        feats = [feats[0]] + [
            F.interpolate(f, size=size, mode="bilinear", align_corners=False) for f in feats[1:]
        ]
        emb = torch.cat(feats, dim=1)  # (B, C, H, W)
        b, c, h, w = emb.shape
        emb = emb.permute(0, 2, 3, 1).reshape(-1, c)
        target = min(self.config.feature_dim, c)
        if target != c:  # cheap dimensionality reduction used in the paper
            emb = F.adaptive_avg_pool1d(emb.unsqueeze(1), target).squeeze(1)
        return emb, (b, h, w)

    # ------------------------------------------------------------------ training
    @torch.no_grad()
    def fit(self, loader, progress: bool = True) -> dict:
        """Build the memory bank from a loader of *normal* images."""
        start = time.perf_counter()
        chunks = []
        for batch in tqdm(loader, desc="features", disable=not progress):
            emb, _ = self.embed(batch["image"])
            chunks.append(emb.cpu())
        bank = torch.cat(chunks)

        n_select = max(1, int(len(bank) * self.config.coreset_ratio))
        idx = greedy_coreset(bank, n_select, device=self.device, progress=progress)
        self.memory_bank = bank[idx].to(self.device)

        return {
            "n_patches": len(bank),
            "memory_bank_size": len(idx),
            "fit_seconds": round(time.perf_counter() - start, 2),
        }

    # ----------------------------------------------------------------- inference
    @torch.no_grad()
    def _nearest_distance(self, emb: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
        if self.memory_bank is None:
            raise RuntimeError("Model is not fitted. Call fit() or load a checkpoint first.")
        return torch.cat([torch.cdist(c, self.memory_bank).min(dim=1).values for c in emb.split(chunk)])

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return image scores (B,) and anomaly maps (B, H_in, W_in) on CPU."""
        emb, (b, h, w) = self.embed(images)
        patch_scores = self._nearest_distance(emb).view(b, 1, h, w)
        image_scores = patch_scores.view(b, -1).max(dim=1).values

        maps = F.interpolate(patch_scores, size=images.shape[-2:], mode="bilinear", align_corners=False)
        sigma = self.config.blur_sigma
        if sigma > 0:
            k = 2 * int(4 * sigma + 0.5) + 1
            maps = gaussian_blur(maps, kernel_size=[k, k], sigma=[sigma, sigma])
        return image_scores.cpu(), maps[:, 0].cpu()

    # --------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": asdict(self.config),
                # float16 halves the file size with negligible effect on scores
                "memory_bank": self.memory_bank.half().cpu(),
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> "PatchCore":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        cfg["layers"] = tuple(cfg["layers"])
        model = cls(PatchCoreConfig(**cfg), device=device)
        model.memory_bank = ckpt["memory_bank"].float().to(model.device)
        return model
