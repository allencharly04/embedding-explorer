"""Paths, defaults, model registry."""
from __future__ import annotations
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"
EMB_CACHE_DIR = RUNS_DIR / "emb_cache"
DB_PATH = ROOT / "explorer.db"

for p in (DATA_DIR, RUNS_DIR, EMB_CACHE_DIR):
    p.mkdir(exist_ok=True, parents=True)

# Model registry — only free / permissive-license models.
# Each entry: (display_name, hf_id, dim, notes)
EMBED_MODELS = {
    "fast_en": {
        "label": "MiniLM-L6 (fast, English)",
        "hf_id": "sentence-transformers/all-MiniLM-L6-v2",
        "dim": 384,
        "notes": "22 MB. Good default for English-only corpora.",
    },
    "quality_en": {
        "label": "BGE-small-en (higher quality, English)",
        "hf_id": "BAAI/bge-small-en-v1.5",
        "dim": 384,
        "notes": "130 MB. Stronger on semantic similarity tasks.",
    },
    "multilingual": {
        "label": "Multilingual MiniLM (DE + EN)",
        "hf_id": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "dim": 384,
        "notes": "470 MB. Use for German job postings.",
    },
}
DEFAULT_MODEL_KEY = "fast_en"

# UMAP defaults — tuned for ~200-5000 item corpora
UMAP_DEFAULTS = {
    "n_neighbors": 15,
    "min_dist": 0.1,
    "n_components": 2,
    "metric": "cosine",
    "random_state": 42,
}

# HDBSCAN defaults
HDBSCAN_DEFAULTS = {
    "min_cluster_size": 8,
    "min_samples": 3,
    "cluster_selection_method": "eom",  # or "leaf" for finer
    "metric": "euclidean",
}

# LLM for cluster auto-labelling
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1:latest")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")

# Safety rails
MAX_CORPUS_SIZE = 20_000    # refuse larger inputs — keeps UMAP/HDBSCAN responsive
MIN_CORPUS_SIZE = 10        # below this, clustering is meaningless
MAX_TEXT_CHARS = 8_000      # truncate per-item text before embedding
