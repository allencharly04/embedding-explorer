"""Tab 3: Project — UMAP to 2D."""
from __future__ import annotations
import time

import numpy as np
import streamlit as st

from ..project import project_2d
from ..config import UMAP_DEFAULTS


def render():
    st.subheader("3. Project (UMAP → 2D)")
    emb = st.session_state.get("embeddings")
    if emb is None:
        st.info("Compute embeddings in the Embed tab first.")
        return

    st.caption(f"Projecting **{emb.shape[0]} × {emb.shape[1]}** → 2D with UMAP.")

    c1, c2, c3 = st.columns(3)
    with c1:
        n_neighbors = st.slider("n_neighbors (local vs global)",
                                 min_value=2, max_value=100,
                                 value=int(UMAP_DEFAULTS["n_neighbors"]),
                                 help="Low = preserves local structure (fragmented). "
                                      "High = emphasises global structure (merged).")
    with c2:
        min_dist = st.slider("min_dist (cluster tightness)",
                              min_value=0.0, max_value=0.99, step=0.01,
                              value=float(UMAP_DEFAULTS["min_dist"]),
                              help="Low = tight clusters. High = uniform spread.")
    with c3:
        seed = st.number_input("random_state",
                                value=int(UMAP_DEFAULTS["random_state"]),
                                step=1,
                                help="Fix this to get reproducible layouts.")

    current = st.session_state.get("coords2d_meta", {})
    up_to_date = (
        current.get("n_neighbors") == n_neighbors
        and current.get("min_dist") == min_dist
        and current.get("seed") == seed
        and current.get("embeddings_shape") == tuple(emb.shape)
        and "coords2d" in st.session_state
    )
    if up_to_date:
        st.success("Projection is up to date for these settings.")

    if st.button("Project" if not up_to_date else "Re-project", type="primary"):
        t0 = time.time()
        with st.spinner("Running UMAP…"):
            try:
                coords = project_2d(
                    emb, n_neighbors=n_neighbors, min_dist=min_dist,
                    random_state=int(seed),
                )
            except Exception as e:
                st.error(f"UMAP failed: {e}")
                return
        st.session_state["coords2d"] = coords
        st.session_state["coords2d_meta"] = {
            "n_neighbors": n_neighbors, "min_dist": min_dist, "seed": int(seed),
            "embeddings_shape": tuple(emb.shape),
        }
        # Invalidate downstream
        for k in ("cluster_labels", "cluster_name_map"):
            st.session_state.pop(k, None)
        st.success(f"Projected in {time.time() - t0:.1f}s.")
