"""Cosine-similarity nearest-neighbour lookup.

Embeddings are unit-normalized by the embed module, so cosine similarity
reduces to a dot product.
"""
from __future__ import annotations
import numpy as np


def top_k_similar(query_vec: np.ndarray, corpus: np.ndarray, k: int = 10) -> list[tuple[int, float]]:
    """Return [(idx, similarity), ...] sorted by similarity desc."""
    if corpus.ndim != 2 or query_vec.ndim != 1:
        raise ValueError("corpus must be 2D and query_vec 1D")
    sims = corpus @ query_vec
    k = min(k, sims.shape[0])
    # argpartition for speed, then sort the top-k
    idx = np.argpartition(-sims, k - 1)[:k]
    idx = idx[np.argsort(-sims[idx])]
    return [(int(i), float(sims[i])) for i in idx]
