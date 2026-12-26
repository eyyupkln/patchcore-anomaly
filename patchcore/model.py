"""PatchCore implemented from scratch in plain PyTorch.

Reference: Roth et al., "Towards Total Recall in Industrial Anomaly Detection",
CVPR 2022. https://arxiv.org/abs/2106.08265

Pipeline:
    1. Extract mid-level features (layer2 + layer3) from an ImageNet backbone.
    2. Aggregate each patch with its 3x3 neighbourhood (local context).
    3. Store the patch features of *normal* training images in a memory bank,
       reduced with greedy coreset subsampling.
    4. At test time, a patch's anomaly score is its distance to the nearest
       memory-bank entry. The image score is the maximum patch score,
       optionally re-weighted by how dense the memory bank is around it (Eq. 7).
    5. (Not in the paper.) The OK/DEFECT threshold is calibrated on the normal
       training images only, with out-of-fold scoring, so no defect and no test
       image is ever used to pick it.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision import models
from torchvision.models.feature_extraction import create_feature_extractor
from torchvision.transforms.functional import gaussian_blur
from tqdm import tqdm

from .coreset import greedy_coreset
from .search import build_search

BACKBONES = {
    "wide_resnet50_2": (models.wide_resnet50_2, models.Wide_ResNet50_2_Weights.IMAGENET1K_V1),
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
}
AGGREGATIONS = ("balanced", "concat")


@dataclass
class PatchCoreConfig:
    backbone: str = "wide_resnet50_2"
    layers: tuple[str, ...] = ("layer2", "layer3")
    feature_dim: int = 1024
    # How the layers are combined into one patch feature (see PatchCore.aggregate):
    #   "balanced"  every layer gets the same number of dimensions (512 + 512), as in the authors' code
    #   "concat"    layers are concatenated and pooled together; layer3 has twice the channels of
    #               layer2, so the fine-grained layer2 is left with a third of the dimensions
    #               (behaviour of this repo before 1.2, kept for old checkpoints and the ablation)
    aggregation: str = "balanced"
    coreset_ratio: float = 0.1
    image_size: int = 256
    crop_size: int = 224
    # False: the paper's protocol, only the central crop is inspected. True: the whole picture, squeezed into
    # crop_size x crop_size (see patchcore/data.py). For cameras that do not take square pictures.
    full_image: bool = False
    blur_sigma: float = 4.0
    # Size b of the memory-bank neighbourhood used to re-weight the image score
    # (paper Eq. 7). 1 disables re-weighting: image score = max patch distance.
    num_neighbors: int = 9
    # Threshold calibration on normal training images: k-fold out-of-fold scores,
    # threshold = this quantile of them (target false-alarm rate = 1 - quantile).
    calibration_folds: int = 5
    calibration_quantile: float = 0.99
    # Nearest-neighbour search used at inference: "exact" (default), "faiss-flat",
    # "faiss-ivf" or "faiss-hnsw", see patchcore/search.py. Calibration always uses exact search.
    search: str = "exact"
    search_params: dict = field(default_factory=dict)
    pretrained: bool = True
    # Set by fit() when calibration runs; used by predict.py, the API and evaluate.py.
    threshold: float | None = None
    map_min: float | None = None
    map_max: float | None = None
    # Drift check: a defect changes some patches, a different camera, light or focus changes nearly all of
    # them. If even the median patch is farther from the memory bank than it was for 99 % of the held-out
    # normal images, the picture itself has changed. It only warns: scores and verdicts stay the same.
    drift_limit: float | None = None
    calibration: dict | None = None
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.aggregation not in AGGREGATIONS:
            raise ValueError(f"unknown aggregation {self.aggregation!r}; choose from {AGGREGATIONS}")
        for name in ("coreset_ratio", "calibration_quantile"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} must be above 0 and at most 1, got {getattr(self, name)}")
        if self.num_neighbors < 1:
            raise ValueError(f"num_neighbors must be at least 1, got {self.num_neighbors}")
        if self.crop_size > self.image_size and not self.full_image:
            raise ValueError(f"crop_size ({self.crop_size}) is larger than image_size ({self.image_size}): "
                             "every picture would get a black frame")

    @property
    def is_calibrated(self) -> bool:
        return self.calibration is not None and self.threshold is not None


@dataclass
class Prediction:
    scores: torch.Tensor          # (B,) image anomaly scores (re-weighted if enabled)
    max_scores: torch.Tensor      # (B,) plain max patch distance, for ablations
    anomaly_maps: torch.Tensor    # (B, H, W) pixel anomaly maps at input resolution
    drift: torch.Tensor           # (B,) median patch distance, compared with config.drift_limit


def channel_pool_matrix(c_in: int, c_out: int) -> torch.Tensor:
    """(c_in, c_out) matrix M with ``x @ M == adaptive_avg_pool1d(x, c_out)``.

    Written as a matrix so the model exports to ONNX, which has no adaptive pooling
    for output sizes that do not divide the input size (1536 -> 1024 here).
    """
    m = torch.zeros(c_in, c_out)
    for j in range(c_out):
        start, end = (j * c_in) // c_out, math.ceil((j + 1) * c_in / c_out)
        m[start:end, j] = 1.0 / (end - start)
    return m


@lru_cache(maxsize=8)
def shared_backbone(name: str, layers: tuple[str, ...], pretrained: bool, device: str) -> torch.nn.Module:
    """Frozen feature extractor, shared by every model with the same settings.

    PatchCore never trains the backbone: what differs between two categories is only the memory
    bank. With a private copy per model, a service with many categories would spend more memory on
    identical backbones than on memory banks, and evicted copies would linger, because the
    torch.fx modules of the extractor contain reference cycles.
    """
    builder, weights = BACKBONES[name]
    if pretrained:
        net = builder(weights=weights)
    else:  # random init (tests, benchmarks): fixed seed so a saved model reloads identically
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            net = builder(weights=None)
    extractor = create_feature_extractor(net, return_nodes=list(layers))
    for p in extractor.parameters():
        p.requires_grad_(False)
    return extractor.eval().to(device)


class PatchCore(torch.nn.Module):
    def __init__(self, config: PatchCoreConfig | None = None, device: str | None = None):
        super().__init__()
        self.config = config or PatchCoreConfig()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.extractor = shared_backbone(self.config.backbone, tuple(self.config.layers), self.config.pretrained,
                                         str(self.device))
        self.memory_bank: torch.Tensor | None = None
        # Where each memory entry comes from: its row in the features of all training images, so entry e shows
        # training image source[e] // (h * w). None for models of older versions.
        self.memory_source: torch.Tensor | None = None
        self._pools: dict[tuple[int, int], torch.Tensor] = {}
        self._searcher = None
        self._searcher_key: tuple | None = None

    def train(self, mode: bool = True) -> PatchCore:
        """The backbone is frozen and shared, so its BatchNorm layers always stay in eval mode."""
        super().train(mode)
        self.extractor.eval()
        return self

    # ------------------------------------------------------------------ features
    def aggregate(self, feats: dict[str, torch.Tensor]) -> torch.Tensor:
        """Backbone feature maps -> (B, H*W, D) locally aggregated patch features.

        "balanced" follows the authors' code (github.com/amazon-science/patchcore-inspection): each
        layer is reduced to its own share of the D dimensions before the layers are combined, so
        layer2, which has the resolution to see small defects, weighs as much as layer3. Their joint
        pooling over channels and the 3x3 window gives the same layer3 features and, in layer2, a
        slightly higher weight of the centre patch (0.2 instead of 1/9).
        """
        cfg = self.config
        maps = [F.avg_pool2d(feats[name], kernel_size=3, stride=1, padding=1) for name in cfg.layers]
        if cfg.aggregation == "balanced":
            maps = [self._pool_channels(m, cfg.feature_dim // len(maps)) for m in maps]
        size = maps[0].shape[-2:]
        maps = [maps[0]] + [F.interpolate(m, size=size, mode="bilinear", align_corners=False) for m in maps[1:]]
        emb = self._pool_channels(torch.cat(maps, dim=1), cfg.feature_dim)
        return emb.flatten(2).transpose(1, 2)  # row-major over (H, W)

    def _pool_channels(self, x: torch.Tensor, target: int) -> torch.Tensor:
        """Adaptive average pooling of the channels of a (B, C, H, W) map; unchanged if C <= target."""
        c, h, w = x.shape[1:]
        if c <= target:
            return x
        pool = self._pools.get((c, target))
        if pool is None or pool.device != x.device:
            pool = self._pools[c, target] = channel_pool_matrix(c, target).to(x.device)
        return (x.flatten(2).transpose(1, 2) @ pool).transpose(1, 2).unflatten(2, (h, w))

    @torch.no_grad()
    def embed(self, images: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
        """Return (B*H*W, D) patch features and the (B, H, W) grid shape."""
        feats = self.extractor(images.to(self.device))
        h, w = feats[self.config.layers[0]].shape[-2:]
        emb = self.aggregate(feats)
        return emb.reshape(-1, emb.shape[-1]), (emb.shape[0], h, w)

    # ------------------------------------------------------------------ training
    def _coreset(self, bank: torch.Tensor, progress: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """The features worth keeping, and their rows in ``bank``."""
        n_select = max(1, int(len(bank) * self.config.coreset_ratio))
        idx = greedy_coreset(bank, n_select, device=self.device, progress=progress)
        return bank[idx].to(self.device), idx.int()

    @torch.no_grad()
    def fit(self, loader, progress: bool = True) -> dict:
        """Build the memory bank from a loader of *normal* images and calibrate the threshold."""
        start = time.perf_counter()
        cfg = self.config  # forget the calibration of an earlier fit(); this one may have too few images for it
        cfg.threshold = cfg.map_min = cfg.map_max = cfg.drift_limit = cfg.calibration = None
        chunks, grid = [], None
        for batch in tqdm(loader, desc="features", disable=not progress):
            emb, (_, h, w) = self.embed(batch["image"])
            chunks.append(emb.cpu())
            grid = (h, w)
        if not chunks or grid is None:
            raise ValueError("the training loader yielded no images")
        bank = torch.cat(chunks)
        del chunks  # or every feature would be held in memory twice until calibration ends
        n_images = len(bank) // (grid[0] * grid[1])
        self.memory_bank, self.memory_source = self._coreset(bank, progress=progress)
        stats = {"n_train": n_images, "n_patches": len(bank), "memory_bank_size": len(self.memory_bank)}

        folds = cfg.calibration_folds
        if folds >= 2 and n_images >= folds:
            t0 = time.perf_counter()
            self._calibrate(bank, n_images, grid, folds)
            stats["calibration_seconds"] = round(time.perf_counter() - t0, 2)
        stats["fit_seconds"] = round(time.perf_counter() - start, 2)
        return stats

    @torch.no_grad()
    def _calibrate(self, bank: torch.Tensor, n_images: int, grid: tuple[int, int], folds: int) -> None:
        """Out-of-fold calibration on normal training images only.

        Every training image is scored by a memory bank built *without* it, so its score
        behaves like the score of an unseen normal part. The threshold is a high quantile
        of these scores: it fixes the expected false-alarm rate, and needs no defect.
        """
        h, w = grid
        per_image = bank.view(n_images, h * w, -1)
        order = torch.randperm(n_images, generator=torch.Generator().manual_seed(0))
        scores = torch.empty(n_images)
        map_peaks = torch.empty(n_images)
        drift = torch.empty(n_images)
        map_pixels = []
        for held_out in torch.tensor_split(order, folds):  # exactly `folds` non-empty folds
            keep = torch.ones(n_images, dtype=torch.bool)
            keep[held_out] = False
            fold_bank, _ = self._coreset(per_image[keep].reshape(-1, per_image.shape[-1]))
            emb = per_image[held_out].reshape(-1, per_image.shape[-1]).to(self.device)
            s, _, patch = self._score_embeddings(emb, len(held_out), h, w, bank=fold_bank)
            maps = self._to_maps(patch, (self.config.crop_size, self.config.crop_size))
            scores[held_out] = s.cpu()
            drift[held_out] = patch.flatten(1).median(dim=1).values.cpu()
            map_peaks[held_out] = maps.flatten(1).max(dim=1).values.cpu()
            map_pixels.append(maps[:, ::8, ::8].flatten().cpu())

        q = self.config.calibration_quantile
        self.config.threshold = float(torch.quantile(scores, q))
        self.config.drift_limit = float(torch.quantile(drift, q))
        # Heatmap colours: a typical normal pixel is blue; anything beyond what 99 % of normal
        # images ever reach is fully red. Both come from training data, never from the test set.
        self.config.map_min = float(torch.cat(map_pixels).median())
        self.config.map_max = float(torch.quantile(map_peaks, q))
        self.config.calibration = {
            "method": "out-of-fold on normal training images",
            "folds": folds,
            "quantile": q,
            "n_images": n_images,
            "normal_score_mean": float(scores.mean()),
            "normal_score_std": float(scores.std()) if n_images > 1 else 0.0,
            "normal_score_max": float(scores.max()),
            "normal_scores": [round(s, 4) for s in sorted(scores.tolist())],
        }

    # ----------------------------------------------------------------- inference
    def _search_for(self, bank: torch.Tensor):
        """The configured search for the memory bank; exact search for any other bank (calibration folds)."""
        if bank is not self.memory_bank:
            return build_search(bank)
        key = (id(bank), bank.shape, self.config.search, tuple(sorted(self.config.search_params.items())))
        if self._searcher_key != key:  # (re)build the index lazily, e.g. after fit() or load()
            self._searcher = build_search(bank, self.config.search, self.config.search_params)
            self._searcher_key = key
        return self._searcher

    def prepare_search(self) -> float:
        """Build the search index now instead of on the first prediction; returns the seconds it took."""
        if self.memory_bank is None:
            raise RuntimeError("Model is not fitted. Call fit() or load a checkpoint first.")
        start = time.perf_counter()
        self._search_for(self.memory_bank)
        return time.perf_counter() - start

    @torch.no_grad()
    def _nearest(self, emb: torch.Tensor, bank: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Distance to, and index of, the nearest memory-bank entry for every row of ``emb``."""
        bank = self.memory_bank if bank is None else bank
        if bank is None:
            raise RuntimeError("Model is not fitted. Call fit() or load a checkpoint first.")
        return self._search_for(bank).search(emb)

    @torch.no_grad()
    def _reweight(self, test_feats: torch.Tensor, nn_idx: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
        """Paper Eq. 7: down-weight a high score if its nearest memory entry m* lies in a dense region.

        w = 1 - exp(||m_test - m*||) / sum_{m in N_b(m*)} exp(||m_test - m||)
        """
        k = min(self.config.num_neighbors, len(bank))
        m_star = bank[nn_idx]                                                  # (B, D)
        support = torch.cdist(m_star, bank).topk(k, largest=False).indices     # (B, k); first is m* itself
        d = torch.linalg.norm(test_feats[:, None, :] - bank[support], dim=-1)  # (B, k)
        return 1 - torch.softmax(d, dim=1)[:, 0]

    @torch.no_grad()
    def _score_embeddings(self, emb: torch.Tensor, b: int, h: int, w: int, bank: torch.Tensor | None = None
                          ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(B*H*W, D) patch features -> image scores (B,), max scores (B,), patch scores (B, H, W)."""
        bank = self.memory_bank if bank is None else bank
        return self._score_patches(emb, *self._nearest(emb, bank), b, h, w, bank)

    def _score_patches(self, emb: torch.Tensor, dist: torch.Tensor, nn_idx: torch.Tensor, b: int, h: int, w: int,
                       bank: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The same scores from each patch's distance to, and index of, its nearest memory entry."""
        patch_scores = dist.view(b, h * w)
        max_scores, max_pos = patch_scores.max(dim=1)
        scores = max_scores
        if self.config.num_neighbors > 1:
            rows = torch.arange(b, device=emb.device)
            worst_feats = emb.view(b, h * w, -1)[rows, max_pos]
            worst_nn = nn_idx.view(b, h * w)[rows, max_pos]
            scores = max_scores * self._reweight(worst_feats, worst_nn, bank)
        return scores, max_scores, patch_scores.view(b, h, w)

    def _to_maps(self, patch_scores: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """(B, h, w) patch scores -> (B, H, W) upsampled, Gaussian-smoothed anomaly maps."""
        maps = F.interpolate(patch_scores[:, None], size=size, mode="bilinear", align_corners=False)
        sigma = self.config.blur_sigma
        if sigma > 0:
            k = 2 * int(4 * sigma + 0.5) + 1
            maps = gaussian_blur(maps, kernel_size=[k, k], sigma=[sigma, sigma])
        return maps[:, 0]

    @torch.no_grad()
    def predict_from_embeddings(self, emb: torch.Tensor, grid: tuple[int, int, int],
                                size: tuple[int, int]) -> Prediction:
        """Score already-extracted patch features (used by the ONNX runtime path)."""
        b, h, w = grid
        scores, max_scores, patch = self._score_embeddings(emb.to(self.device), b, h, w)
        return Prediction(scores.cpu(), max_scores.cpu(), self._to_maps(patch, size).cpu(),
                          patch.flatten(1).median(dim=1).values.cpu())

    @torch.no_grad()
    def predict_detailed(self, images: torch.Tensor) -> Prediction:
        emb, grid = self.embed(images)
        return self.predict_from_embeddings(emb, grid, tuple(images.shape[-2:]))

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return image scores (B,) and anomaly maps (B, H_in, W_in) on CPU."""
        pred = self.predict_detailed(images)
        return pred.scores, pred.anomaly_maps

    # --------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        if self.memory_bank is None:
            raise RuntimeError("nothing to save: call fit() first")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": asdict(self.config),
                # float16 halves the file size with negligible effect on scores
                "memory_bank": self.memory_bank.half().cpu(),
                "memory_source": self.memory_source,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, device: str | None = None, **overrides) -> PatchCore:
        """Load a checkpoint. ``overrides`` replace config fields, e.g. ``num_neighbors=1``.

        With another re-weighting the scores are on another scale than the calibrated threshold, so it is dropped.
        """
        ckpt = _read_checkpoint(path)
        config = _checkpoint_config(ckpt, **overrides)
        if config.num_neighbors != _checkpoint_config(ckpt).num_neighbors:
            config.threshold = config.calibration = None
        model = cls(config, device=device)
        model.memory_bank = ckpt["memory_bank"].float().to(model.device)
        model.memory_source = ckpt.get("memory_source")
        return model

    @property
    def is_calibrated(self) -> bool:
        return self.config.is_calibrated


def _read_checkpoint(path: str | Path, mmap: bool = False) -> dict:
    # weights_only=True: checkpoints hold only tensors and plain Python values, so no
    # arbitrary code can run when loading a file downloaded from somewhere else.
    return torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)


def _checkpoint_config(ckpt: dict, **overrides) -> PatchCoreConfig:
    # A memory bank only makes sense with the settings it was built with, so fields that older
    # checkpoints lack get the behaviour of that time, not today's default: v1.0 used the plain max
    # score (its threshold was calibrated on it), and every version before 1.2 the "concat" features.
    cfg = {"num_neighbors": 1, "aggregation": "concat", **ckpt["config"], **overrides}
    cfg["layers"] = tuple(cfg["layers"])
    known = PatchCoreConfig.__dataclass_fields__
    return PatchCoreConfig(**{k: v for k, v in cfg.items() if k in known})


def checkpoint_info(path: str | Path) -> tuple[PatchCoreConfig, int]:
    """Configuration and memory-bank size of a checkpoint, without building the model.

    The bank is memory-mapped, not read, so this takes milliseconds and almost no memory.
    """
    ckpt = _read_checkpoint(path, mmap=True)
    return _checkpoint_config(ckpt), len(ckpt["memory_bank"])
