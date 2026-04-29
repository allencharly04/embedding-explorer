"""Compute embeddings with a per-(text, model) disk cache.

First run on a 2000-row corpus on CPU: ~2 minutes for MiniLM.
Subsequent runs with identical texts: instant.
"""
from __future__ import annotations
import hashlib
import pickle
from pathlib import Path
from typing import Callable

import numpy as np

from .config import EMB_CACHE_DIR, EMBED_MODELS


def _cache_key(text: str, hf_id: str) -> str:
    h = hashlib.sha256()
    h.update(hf_id.encode("utf-8"))
    h.update(b"\0")
    h.update(text.encode("utf-8", errors="ignore"))
    return h.hexdigest()


def _safe_model_dir(hf_id: str) -> Path:
    safe = hf_id.replace("/", "__")
    d = EMB_CACHE_DIR / safe
    d.mkdir(exist_ok=True, parents=True)
    return d


def _load_one(key: str, model_dir: Path) -> np.ndarray | None:
    p = model_dir / f"{key}.pkl"
    if not p.exists():
        return None
    try:
        with open(p, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def _save_one(key: str, vec: np.ndarray, model_dir: Path):
    p = model_dir / f"{key}.pkl"
    try:
        with open(p, "wb") as f:
            pickle.dump(vec.astype(np.float32), f, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        pass  # cache failure is non-fatal


class EmbedEngine:
    """Lazy-loaded sentence-transformers wrapper.

    The model is only loaded on first `encode()` call, so opening the app
    doesn't touch HuggingFace.
    """

    def __init__(self, model_key: str):
        if model_key not in EMBED_MODELS:
            raise ValueError(f"Unknown model_key: {model_key}")
        self.model_key = model_key
        self.hf_id = EMBED_MODELS[model_key]["hf_id"]
        self.dim = EMBED_MODELS[model_key]["dim"]
        self._model = None
        self._model_dir = _safe_model_dir(self.hf_id)

    def _load(self):
        if self._model is None:
            # Deferred import — heavy dep
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.hf_id)

    def encode(
        self,
        texts: list[str],
        progress_cb: Callable[[int, int], None] | None = None,
        batch_size: int = 32,
    ) -> np.ndarray:
        """Return (n, dim) float32 array, with cache hits skipped from the model."""
        n = len(texts)
        out = np.zeros((n, self.dim), dtype=np.float32)
        to_compute_idx: list[int] = []
        to_compute_txt: list[str] = []
        keys: list[str] = []

        # Resolve cache
        for i, t in enumerate(texts):
            k = _cache_key(t, self.hf_id)
            keys.append(k)
            cached = _load_one(k, self._model_dir)
            if cached is not None and cached.shape[0] == self.dim:
                out[i] = cached
            else:
                to_compute_idx.append(i)
                to_compute_txt.append(t)

        if to_compute_txt:
            self._load()
            # Encode in batches so the progress_cb has something to report
            total = len(to_compute_txt)
            done = 0
            if progress_cb:
                progress_cb(done, total)
            for start in range(0, total, batch_size):
                batch = to_compute_txt[start:start + batch_size]
                vecs = self._model.encode(
                    batch, convert_to_numpy=True, show_progress_bar=False,
                    normalize_embeddings=True,
                )
                for j, v in enumerate(vecs):
                    global_i = to_compute_idx[start + j]
                    out[global_i] = v.astype(np.float32)
                    _save_one(keys[global_i], v, self._model_dir)
                done += len(batch)
                if progress_cb:
                    progress_cb(done, total)

        # Normalize again in case cached vectors pre-dated normalization fix
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        out = out / norms
        return out

    def encode_query(self, query: str) -> np.ndarray:
        """Single-text embed, normalized — for search-nearest-neighbours."""
        return self.encode([query])[0]
