"""Tab 4: Cluster — HDBSCAN + auto-labelling."""
from __future__ import annotations
import os
import time

import numpy as np
import streamlit as st

from .. import db
from ..cluster import (
    cluster_points, cluster_summary, label_clusters, ollama_available,
)
from ..config import HDBSCAN_DEFAULTS


def render():
    st.subheader("4. Cluster")
    coords = st.session_state.get("coords2d")
    if coords is None:
        st.info("Project to 2D in the Project tab first.")
        return

    n = coords.shape[0]
    st.caption(f"Clustering {n} projected points with HDBSCAN.")

    c1, c2, c3 = st.columns(3)
    with c1:
        default_mcs = max(HDBSCAN_DEFAULTS["min_cluster_size"], max(5, n // 30))
        min_cluster_size = st.slider(
            "min_cluster_size",
            min_value=2, max_value=max(50, n // 4),
            value=int(default_mcs),
            help="Smallest group that counts as a cluster. Higher = fewer, bigger "
                 "clusters. Lower = more, smaller clusters.",
        )
    with c2:
        min_samples = st.slider(
            "min_samples",
            min_value=1, max_value=20,
            value=int(HDBSCAN_DEFAULTS["min_samples"]),
            help="Conservativeness of cluster assignment. Higher = more points "
                 "labelled noise.",
        )
    with c3:
        method = st.selectbox(
            "selection method",
            ["eom", "leaf"],
            index=0,
            help="'eom' = fewer bigger clusters. 'leaf' = more fine-grained.",
        )

    # Re-use check
    current = st.session_state.get("cluster_meta", {})
    up_to_date = (
        current.get("min_cluster_size") == min_cluster_size
        and current.get("min_samples") == min_samples
        and current.get("method") == method
        and current.get("coords_shape") == tuple(coords.shape)
        and "cluster_labels" in st.session_state
    )

    if st.button("Cluster" if not up_to_date else "Re-cluster", type="primary"):
        t0 = time.time()
        with st.spinner("Running HDBSCAN…"):
            try:
                labels = cluster_points(
                    coords,
                    min_cluster_size=min_cluster_size,
                    min_samples=min_samples,
                    method=method,
                )
            except Exception as e:
                st.error(f"HDBSCAN failed: {e}")
                return
        summary = cluster_summary(labels)
        st.session_state["cluster_labels"] = labels
        st.session_state["cluster_meta"] = {
            "min_cluster_size": min_cluster_size,
            "min_samples": min_samples,
            "method": method,
            "coords_shape": tuple(coords.shape),
        }
        # Auto-labelling is a separate explicit step → clear any stale names
        st.session_state.pop("cluster_name_map", None)
        st.success(
            f"Found {summary['n_clusters']} clusters  ·  "
            f"{summary['n_noise']} noise points  "
            f"({100 * summary['n_noise'] / max(1, summary['n_total']):.0f}%)  ·  "
            f"{time.time() - t0:.1f}s"
        )

    # Summary + label step
    labels = st.session_state.get("cluster_labels")
    if labels is None:
        return

    summary = cluster_summary(labels)
    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Clusters", summary["n_clusters"])
    with m2:
        st.metric("Noise points", summary["n_noise"])
    with m3:
        pct = 100 * summary["n_noise"] / max(1, summary["n_total"])
        st.metric("Noise share", f"{pct:.0f}%")

    if pct > 50:
        st.warning("More than half your points are noise. Try lowering min_cluster_size "
                   "or min_samples, or re-projecting with a different `n_neighbors`.")
    elif summary["n_clusters"] < 2:
        st.warning("Only one (or zero) clusters. Try lowering min_cluster_size, or the "
                   "corpus may genuinely be one topic.")

    st.divider()
    st.markdown("### Auto-label clusters")

    # Backend availability chips
    has_ollama = ollama_available()
    has_groq = bool(os.environ.get("GROQ_API_KEY"))
    chips = []
    chips.append(f'<span class="chip {"ok" if has_ollama else "err"}">Ollama '
                 f'{"available" if has_ollama else "not running"}</span>')
    chips.append(f'<span class="chip {"ok" if has_groq else "warn"}">Groq '
                 f'{"key set" if has_groq else "no key"}</span>')
    st.markdown("".join(chips), unsafe_allow_html=True)

    backend_options = ["auto", "ollama", "groq", "heuristic"]
    backend_labels = {
        "auto":      "Auto — try Ollama, fall back to Groq, then heuristic",
        "ollama":    "Ollama only (local)",
        "groq":      "Groq only (cloud)",
        "heuristic": "Heuristic (keyword-based, no LLM)",
    }
    backend = st.selectbox(
        "Labelling backend",
        backend_options,
        format_func=lambda k: backend_labels[k],
        index=0,
    )

    if st.button("Label clusters"):
        if summary["n_clusters"] == 0:
            st.info("No clusters to label.")
        else:
            df = st.session_state["corpus_df"]
            texts = df["text"].tolist()
            t0 = time.time()
            with st.spinner(f"Labelling {summary['n_clusters']} clusters…"):
                name_map, backend_used = label_clusters(
                    texts, labels, backend=backend,
                )
            st.session_state["cluster_name_map"] = name_map
            st.session_state["cluster_label_backend"] = backend_used

            # Persist the run + labels to the SQLite registry
            try:
                run_id = db.record_run(
                    dataset_id=int(st.session_state.get("dataset_id") or 0),
                    model_key=str(st.session_state.get("model_key") or ""),
                    umap_cfg=dict(st.session_state.get("coords2d_meta") or {}),
                    hdb_cfg=dict(st.session_state.get("cluster_meta") or {}),
                    n_clusters=int(summary["n_clusters"]),
                    n_noise=int(summary["n_noise"]),
                )
                for cid, lab in name_map.items():
                    db.save_cluster_label(run_id, int(cid), lab, backend_used)
                st.session_state["last_run_id"] = run_id
            except Exception as e:
                st.warning(f"Labels stored in session but DB write failed: {e}")

            st.success(
                f"Labelled {len(name_map)} clusters via **{backend_used}** "
                f"in {time.time() - t0:.1f}s. Open the Explore tab →"
            )

    # Show current labels
    name_map = st.session_state.get("cluster_name_map")
    if name_map:
        st.markdown("#### Current labels")
        unique, counts = np.unique(labels, return_counts=True)
        rows = []
        for cid, cnt in zip(unique, counts):
            cid_int = int(cid)
            if cid_int == -1:
                continue
            rows.append({
                "cluster": cid_int,
                "label": name_map.get(cid_int, "?"),
                "count": int(cnt),
            })
        rows.sort(key=lambda r: -r["count"])
        st.dataframe(rows, use_container_width=True, hide_index=True)
