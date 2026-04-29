"""Tab 2: Embed — run sentence-transformers with disk cache."""
from __future__ import annotations
import time

import numpy as np
import streamlit as st

from ..embed import EmbedEngine
from ..config import EMBED_MODELS, DEFAULT_MODEL_KEY


def render():
    st.subheader("2. Embed")

    df = st.session_state.get("corpus_df")
    if df is None:
        st.info("Load a dataset in the Ingest tab first.")
        return

    st.caption(f"Corpus: **{st.session_state.get('dataset_name','?')}** "
               f"({len(df)} items)")

    # Model chooser
    options = list(EMBED_MODELS.keys())
    labels = [EMBED_MODELS[k]["label"] for k in options]
    default_idx = options.index(st.session_state.get("model_key", DEFAULT_MODEL_KEY))
    sel_label = st.selectbox("Embedding model", labels, index=default_idx)
    model_key = options[labels.index(sel_label)]
    st.caption(EMBED_MODELS[model_key]["notes"])

    # Was a run already computed for this model?
    current = st.session_state.get("embeddings_meta", {})
    up_to_date = (
        current.get("model_key") == model_key
        and current.get("n") == len(df)
        and current.get("dataset_id") == st.session_state.get("dataset_id")
    )
    if up_to_date and "embeddings" in st.session_state:
        st.success(
            f"Embeddings already computed for this model · shape "
            f"{st.session_state['embeddings'].shape} · cached on disk too"
        )

    go = st.button(
        "Compute embeddings" if not up_to_date else "Recompute",
        type="primary",
    )
    if not go:
        return

    texts = df["text"].tolist()
    engine = EmbedEngine(model_key)

    progress_bar = st.progress(0.0, text="Preparing…")
    t0 = time.time()
    total_holder = {"total": 0}

    def _cb(done: int, total: int):
        total_holder["total"] = total
        if total > 0:
            progress_bar.progress(min(1.0, done / total),
                                   text=f"Encoding {done}/{total}…")

    with st.spinner("Loading model (first time only)…"):
        emb = engine.encode(texts, progress_cb=_cb, batch_size=32)

    elapsed = time.time() - t0
    progress_bar.progress(1.0, text="Done.")

    cache_hits = len(texts) - total_holder["total"]
    st.session_state["embeddings"] = emb
    st.session_state["embeddings_meta"] = {
        "model_key": model_key,
        "n": len(df),
        "dataset_id": st.session_state.get("dataset_id"),
    }
    st.session_state["model_key"] = model_key
    # Invalidate downstream
    for k in ("coords2d", "cluster_labels", "cluster_name_map"):
        st.session_state.pop(k, None)

    st.success(
        f"Encoded {len(texts)} items in {elapsed:.1f}s  ·  "
        f"cache hits: {cache_hits}  ·  dim: {emb.shape[1]}"
    )
    st.caption("Embeddings are unit-normalized and cached on disk by text + model hash. "
               "Re-running with the same model is instant.")
