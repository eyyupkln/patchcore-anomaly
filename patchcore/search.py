"""Nearest-neighbour search over the memory bank.

Scoring a test image means finding, for each of its patches (784 per image), the closest
of the ~10^4 memory-bank vectors. On a CPU that search, not the CNN, dominates the latency
(see scripts/benchmark_cpu.py), so it is pluggable:

    exact       brute-force L2 with torch.cdist (default; what the paper's numbers assume)
    faiss-flat  brute-force L2 with FAISS (exact, different BLAS path)
    faiss-ivf   inverted file: the bank is split into k-means cells and only the `nprobe`
                nearest cells are searched (approximate)
    faiss-hnsw  hierarchical navigable small-world graph (approximate)

Approximate methods can return a slightly-farther neighbour than the true nearest one,
which can only *raise* a patch's distance. PatchCore is unusually sensitive to that: the image
score is the *maximum* over 784 patches, so a single patch with a bad neighbour can push a
good part over the threshold. Mean recall is therefore the wrong yardstick; what matters is
the worst error over a whole image. The defaults below were chosen to be lossless on a real
memory bank (bottle, 10 % coreset: recall@1 = 1.000 and zero distance error over 784 held-out
patches). On all of MVTec AD this held for faiss-ivf (image AUROC within 0.15 points of exact
search in every category), but faiss-hnsw loses 2.4 points on screw, so prefer faiss-ivf.
"""
from __future__ import annotations

import math
import os
from collections.abc import Mapping

import numpy as np
import torch

METHODS = ("exact", "faiss-flat", "faiss-ivf", "faiss-hnsw")

DEFAULT_PARAMS: dict[str, dict[str, int]] = {
    "faiss-ivf": {"nprobe": 12},                        # nlist defaults to 2 * sqrt(bank size)
    "faiss-hnsw": {"m": 32, "ef_construction": 128, "ef_search": 128},
}
# The parameters each method accepts; all are positive integers.
PARAM_NAMES: dict[str, tuple[str, ...]] = {
    "exact": (),
    "faiss-flat": (),
    "faiss-ivf": ("nprobe", "nlist"),
    "faiss-hnsw": ("m", "ef_construction", "ef_search"),
}


def check_params(method: str, params: Mapping[str, int] | None) -> dict[str, int]:
    """Validate the search parameters for ``method`` and return them as a dict.

    A misspelt name (``ef=64`` instead of ``ef_search=64``) or a parameter of another method
    would otherwise be ignored silently, while still being recorded in the results as if used.
    """
    if method not in METHODS:
        raise ValueError(f"unknown search method {method!r}; choose from {METHODS}")
    params = dict(params or {})
    accepted = PARAM_NAMES[method]
    for name, value in params.items():
        if name not in accepted:
            raise ValueError(f"search {method!r} has no parameter {name!r} "
                             f"(accepted: {', '.join(accepted) if accepted else 'none'})")
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"search parameter {name} must be a positive integer, got {value!r}")
    return params


class ExactSearch:
    """Brute force with torch: the reference behaviour, runs on CPU or GPU."""

    def __init__(self, bank: torch.Tensor, chunk: int = 4096):
        self.bank = bank
        self.chunk = chunk

    def search(self, queries: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dists, idxs = [], []
        for c in queries.split(self.chunk):
            d, i = torch.cdist(c, self.bank).min(dim=1)
            dists.append(d)
            idxs.append(i)
        return torch.cat(dists), torch.cat(idxs)


class FaissSearch:
    """FAISS index on CPU. Results are returned on the device of the queries."""

    def __init__(self, bank: torch.Tensor, method: str, params: dict | None = None):
        params = check_params(method, params)  # before importing faiss: a typo is reported either way
        if method == "exact":
            raise ValueError("exact search does not use FAISS; use build_search(bank)")
        try:
            import faiss
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError(f"search={method!r} needs FAISS: pip install faiss-cpu") from exc
        self.method = method
        self.params = {**DEFAULT_PARAMS.get(method, {}), **params}
        self.bank = bank
        xb = np.ascontiguousarray(bank.detach().float().cpu().numpy())
        n, d = xb.shape
        if method == "faiss-flat":
            index = faiss.IndexFlatL2(d)
        elif method == "faiss-ivf":
            # ~39 training points per cell keeps FAISS's k-means well-posed (and silent).
            nlist = int(self.params.get("nlist") or max(1, min(round(2 * math.sqrt(n)), n // 39)))
            nlist = min(nlist, n)
            index = faiss.IndexIVFFlat(faiss.IndexFlatL2(d), d, nlist)
            index.train(xb)  # k-means with FAISS's fixed default seed -> reproducible
            index.nprobe = min(int(self.params["nprobe"]), nlist)
            self.params["nlist"] = nlist
        else:  # faiss-hnsw
            index = faiss.IndexHNSWFlat(d, int(self.params["m"]))
            index.hnsw.efConstruction = int(self.params["ef_construction"])
            index.hnsw.efSearch = int(self.params["ef_search"])
        index.add(xb)
        self.index = index

    def search(self, queries: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xq = np.ascontiguousarray(queries.detach().float().cpu().numpy())
        sq_dist, idx = self.index.search(xq, 1)
        dist = torch.from_numpy(np.sqrt(np.maximum(sq_dist[:, 0], 0.0)))
        idx = torch.from_numpy(idx[:, 0].astype(np.int64))
        missing = idx < 0  # an approximate index can come back empty-handed for a query
        if missing.any():
            d, i = ExactSearch(self.bank.cpu()).search(queries[missing.to(queries.device)].cpu())
            dist[missing], idx[missing] = d, i
        return dist.to(queries.device), idx.to(queries.device)


def build_search(bank: torch.Tensor, method: str = "exact", params: dict | None = None):
    params = check_params(method, params)
    if method == "exact":
        return ExactSearch(bank)
    return FaissSearch(bank, method, params)


def parse_params(pairs: list[str] | None) -> dict[str, int]:
    """['nprobe=16', 'ef_search=128'] -> {'nprobe': 16, 'ef_search': 128}"""
    params = {}
    for pair in pairs or []:
        key, sep, value = (part.strip() for part in pair.strip().partition("="))
        if not sep or not key or not value.lstrip("-").isdigit():
            raise ValueError(f"search parameter must look like name=integer, got {pair!r}")
        params[key] = int(value)
    return params


def search_settings_from_env(env: Mapping[str, str] | None = None) -> tuple[str, dict[str, int]]:
    """Validated (method, params) from $PATCHCORE_SEARCH and $PATCHCORE_SEARCH_PARAMS.

    Used by the API, so a wrong setting stops the service at start-up
    instead of failing (or being ignored) on the first request.
    Example: PATCHCORE_SEARCH=faiss-ivf PATCHCORE_SEARCH_PARAMS="nprobe=24,nlist=200"
    """
    env = os.environ if env is None else env
    method = env.get("PATCHCORE_SEARCH", "exact").strip()
    pairs = [p for p in env.get("PATCHCORE_SEARCH_PARAMS", "").split(",") if p.strip()]
    try:
        return method, check_params(method, parse_params(pairs))
    except ValueError as exc:
        raise ValueError(f"invalid PATCHCORE_SEARCH / PATCHCORE_SEARCH_PARAMS: {exc}") from None
