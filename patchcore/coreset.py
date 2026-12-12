"""Greedy k-center coreset subsampling (PatchCore, Sec. 3.2).

Selecting a small subset of patch features that still "covers" the full
memory bank keeps nearest-neighbour search fast without losing much accuracy.
A random projection (Johnson-Lindenstrauss) speeds up the distance computations.
"""
from __future__ import annotations

import torch
from tqdm import tqdm


@torch.no_grad()
def greedy_coreset(
    features: torch.Tensor,
    n_select: int,
    proj_dim: int = 128,
    device: str | torch.device = "cpu",
    seed: int = 0,
    progress: bool = False,
) -> torch.Tensor:
    """Return indices of ``n_select`` rows chosen by greedy k-center selection.

    Args:
        features: (N, D) feature matrix.
        n_select: number of rows to keep.
        proj_dim: dimension of the random projection used for distances.
        device: where to run the selection loop (GPU is much faster).
        seed: random seed for the projection and the first centre.
        progress: show a tqdm progress bar.
    """
    n_total, dim = features.shape
    if n_select >= n_total:
        return torch.arange(n_total)

    gen = torch.Generator().manual_seed(seed)
    feats = features.to(device)
    if dim > proj_dim:
        proj = (torch.randn(dim, proj_dim, generator=gen) / proj_dim**0.5).to(device)
        feats = torch.cat([chunk @ proj for chunk in feats.split(65536)])

    first = int(torch.randint(n_total, (1,), generator=gen))
    selected = [first]
    min_dist = torch.linalg.norm(feats - feats[first], dim=1)

    for _ in tqdm(range(n_select - 1), desc="coreset", disable=not progress):
        idx = int(torch.argmax(min_dist))
        selected.append(idx)
        min_dist = torch.minimum(min_dist, torch.linalg.norm(feats - feats[idx], dim=1))

    return torch.tensor(selected, dtype=torch.long)
