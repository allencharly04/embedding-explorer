"""UMAP projection from high-dim embeddings to 2D for visualisation."""
from __future__ import annotations
import numpy as np

from .config import UMAP_DEFAULTS


def project_2d(
    embeddings: np.ndarray,
    n_neighbors: int | None = None,
    min_dist: float | None = None,
    metric: str | None = None,
    random_state: int | None = None,
) -> np.ndarray:
    """Return (n, 2) float array."""
    import umap  # deferred — heavy

    cfg = dict(UMAP_DEFAULTS)
    if n_neighbors is not None:
        cfg["n_neighbors"] = int(n_neighbors)
    if min_dist is not None:
        cfg["min_dist"] = float(min_dist)
    if metric is not None:
        cfg["metric"] = str(metric)
    if random_state is not None:
        cfg["random_state"] = int(random_state)

    n = embeddings.shape[0]
    # UMAP requires n_neighbors < n_samples
    cfg["n_neighbors"] = max(2, min(cfg["n_neighbors"], n - 1))

    reducer = umap.UMAP(**cfg)
    coords = reducer.fit_transform(embeddings)
    return np.asarray(coords, dtype=np.float32)
