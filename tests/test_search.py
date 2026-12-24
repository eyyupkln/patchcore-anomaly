from __future__ import annotations

import pytest
import torch
from conftest import SIZE, small_model
from torch.utils.data import DataLoader

from patchcore import MVTecDataset
from patchcore.search import ExactSearch, build_search, check_params, parse_params, search_settings_from_env


def clustered(n: int = 3000, d: int = 64, centres: int = 30, seed: int = 0) -> torch.Tensor:
    """Points around a few centres: closer to real patch features than uniform noise."""
    g = torch.Generator().manual_seed(seed)
    c = torch.randn(centres, d, generator=g) * 5
    return c[torch.randint(centres, (n,), generator=g)] + torch.randn(n, d, generator=g)


def assert_equally_near(bank: torch.Tensor, q: torch.Tensor, idx: torch.Tensor, ref_idx: torch.Tensor) -> None:
    """Both searches found the same neighbours, up to ties.

    Of two neighbours at almost the same distance, float32 rounding decides which one is returned, and
    rounding depends on the CPU (GitHub's runners disagreed with an AVX-512 machine on 1 patch in 1152).
    So the true distances, computed in float64, have to agree; the indices only nearly always.
    """
    d, ref_d = (torch.linalg.norm(q.double() - bank[i].double(), dim=1) for i in (idx, ref_idx))
    assert torch.allclose(d, ref_d, rtol=5e-3, atol=0)
    assert (idx == ref_idx).float().mean() >= 0.99


def test_exact_search_matches_cdist():
    bank, q = torch.randn(500, 32), torch.randn(200, 32)
    d, i = ExactSearch(bank, chunk=7).search(q)  # small chunks exercise the batching
    ref_d, ref_i = torch.cdist(q, bank).min(dim=1)
    assert torch.allclose(d, ref_d)
    assert_equally_near(bank, q, i, ref_i)


def test_parse_params():
    assert parse_params(["nprobe=16", " ef_search = 64 "]) == {"nprobe": 16, "ef_search": 64}
    assert parse_params(None) == {}
    for bad in (["nprobe"], ["=3"], ["nprobe=fast"]):
        with pytest.raises(ValueError):
            parse_params(bad)


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError, match="unknown search method"):
        build_search(torch.randn(10, 4), "annoy")


def test_search_parameters_are_validated():
    assert check_params("faiss-ivf", {"nprobe": 4, "nlist": 16}) == {"nprobe": 4, "nlist": 16}
    assert check_params("exact", None) == {}
    for method, params in [("faiss-hnsw", {"ef": 64}),     # typo for ef_search: must not be ignored silently
                           ("exact", {"nprobe": 4}),       # exact search takes no parameters
                           ("faiss-ivf", {"ef_search": 64}),
                           ("faiss-ivf", {"nprobe": 0}),
                           ("faiss-hnsw", {"m": -8})]:
        with pytest.raises(ValueError):
            check_params(method, params)
    with pytest.raises(ValueError, match="ef_search"):  # the message lists the accepted names
        build_search(torch.randn(10, 4), "faiss-hnsw", {"ef": 64})


def test_search_settings_from_environment():
    assert search_settings_from_env({}) == ("exact", {})
    env = {"PATCHCORE_SEARCH": "faiss-ivf", "PATCHCORE_SEARCH_PARAMS": "nprobe=8, nlist=64"}
    assert search_settings_from_env(env) == ("faiss-ivf", {"nprobe": 8, "nlist": 64})
    for env in ({"PATCHCORE_SEARCH": "annoy"}, {"PATCHCORE_SEARCH": "faiss-hnsw", "PATCHCORE_SEARCH_PARAMS": "ef=8"}):
        with pytest.raises(ValueError, match="PATCHCORE_SEARCH"):
            search_settings_from_env(env)


# ------------------------------------------------------------------------------- FAISS
faiss = pytest.importorskip("faiss")


def test_faiss_flat_is_exact():
    bank, q = clustered(), clustered(200, seed=1)
    d, i = build_search(bank, "faiss-flat").search(q)
    ref_d, ref_i = ExactSearch(bank).search(q)
    assert torch.allclose(d, ref_d, rtol=1e-4, atol=1e-4)
    assert_equally_near(bank, q, i, ref_i)


def test_ivf_probing_every_cell_is_exact():
    bank, q = clustered(), clustered(200, seed=1)
    search = build_search(bank, "faiss-ivf", {"nlist": 20, "nprobe": 20})
    assert_equally_near(bank, q, search.search(q)[1], ExactSearch(bank).search(q)[1])


def test_default_ivf_cells_keep_kmeans_well_posed():
    search = build_search(clustered(2000), "faiss-ivf")
    assert search.params["nlist"] <= 2000 // 39 and search.index.nprobe == 12


def test_hnsw_defaults_find_the_true_neighbours():
    bank, q = clustered(), clustered(300, seed=1)
    _, i = build_search(bank, "faiss-hnsw").search(q)
    assert (i == ExactSearch(bank).search(q)[1]).float().mean() >= 0.99


def test_approximate_search_never_returns_a_closer_point_than_exact():
    bank, q = clustered(), clustered(300, seed=1)
    d, _ = build_search(bank, "faiss-ivf", {"nprobe": 1}).search(q)  # deliberately poor setting
    assert torch.all(d >= ExactSearch(bank).search(q)[0] - 1e-4)


# ------------------------------------------------------------------------- in the model
def test_model_with_faiss_scores_like_exact(fitted, test_batch):
    """Same neighbours, up to ties; distances differ only by float32 rounding (|x|^2 + |y|^2 - 2xy)."""
    emb, _ = fitted.embed(test_batch["image"])
    ref = fitted.predict_detailed(test_batch["image"])
    try:
        fitted.config.search = "faiss-flat"
        got = fitted.predict_detailed(test_batch["image"])
        _, idx = fitted._nearest(emb)
    finally:
        fitted.config.search = "exact"
    assert_equally_near(fitted.memory_bank, emb, idx, ExactSearch(fitted.memory_bank).search(emb)[1])
    assert torch.allclose(got.scores, ref.scores, rtol=5e-3)
    assert torch.allclose(got.anomaly_maps, ref.anomaly_maps, rtol=5e-3, atol=5e-3)


def test_index_follows_the_memory_bank(fitted):
    model = small_model(search="faiss-flat")
    model.memory_bank = fitted.memory_bank.clone()
    model.prepare_search()
    first = model._searcher
    model.memory_bank = fitted.memory_bank[: len(fitted.memory_bank) // 2].clone()  # e.g. a new fit()
    model.prepare_search()
    assert model._searcher is not first and model._searcher.index.ntotal == len(model.memory_bank)


def test_calibration_always_uses_exact_search(fake_mvtec):
    data = MVTecDataset(fake_mvtec, "widget", "train", SIZE, SIZE)
    exact = small_model()
    approx = small_model(search="faiss-hnsw", search_params={"ef_search": 1})  # would be visibly worse
    for model in (exact, approx):
        model.fit(DataLoader(data, batch_size=4), progress=False)
    assert approx.config.threshold == exact.config.threshold
    assert approx.config.calibration == exact.config.calibration
