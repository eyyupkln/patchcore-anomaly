from __future__ import annotations

import pytest
import torch

from patchcore.search import build_search, search_settings_from_env


@pytest.mark.parametrize("method, params", [
    ("exact", {}), ("faiss-flat", {}), ("faiss-ivf", {"nlist": 20, "nprobe": 20}), ("faiss-hnsw", {})])
def test_every_method_finds_the_nearest_neighbours(method, params):
    """IVF looks into all of its cells here; with fewer, it is faster and may miss some."""
    if method != "exact":
        pytest.importorskip("faiss")
    generator = torch.Generator().manual_seed(0)
    centres = 5 * torch.randn(30, 64, generator=generator)  # clusters, as in real patch features
    points = centres[torch.randint(30, (3300,), generator=generator)] + torch.randn(3300, 64, generator=generator)
    bank, queries = points[:3000], points[3000:]
    distances, _ = build_search(bank, method, params).search(queries)
    expected = torch.stack([torch.linalg.norm(bank - query, dim=1).min() for query in queries])
    assert torch.isclose(distances, expected, rtol=1e-3).float().mean() >= 0.99


def test_search_settings_are_checked():
    """A misspelt parameter must not be ignored: the results would be recorded with a setting that was never used."""
    env = {"PATCHCORE_SEARCH": "faiss-ivf", "PATCHCORE_SEARCH_PARAMS": "nprobe=8, nlist=64"}
    assert search_settings_from_env(env) == ("faiss-ivf", {"nprobe": 8, "nlist": 64})
    assert search_settings_from_env({}) == ("exact", {})
    for wrong in ("nprob=8", "nprobe=0", "nprobe=fast", "ef_search=8"):
        with pytest.raises(ValueError, match="PATCHCORE_SEARCH"):
            search_settings_from_env(env | {"PATCHCORE_SEARCH_PARAMS": wrong})
