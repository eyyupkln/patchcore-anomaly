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

    selected = [int(torch.randint(n_total, (1,), generator=gen))]
    # Squared distance to the nearest selected row, written as |x|^2 + |c|^2 - 2 x.c: ``feats - centre`` would
    # allocate another N x 128 array in every step, which made the selection 5 times slower on a CPU.
    sq_norm = (feats * feats).sum(dim=1)
    min_dist = torch.full_like(sq_norm, float("inf"))
    for _ in tqdm(range(n_select - 1), desc="coreset", disable=not progress):
        centre = selected[-1]
        torch.minimum(min_dist, sq_norm + sq_norm[centre] - 2 * (feats @ feats[centre]), out=min_dist)
        min_dist[centre] = -1  # rounding must never make a selected row the farthest one again
        selected.append(int(torch.argmax(min_dist)))

    return torch.tensor(selected, dtype=torch.long)
