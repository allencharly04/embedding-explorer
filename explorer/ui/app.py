"""Streamlit entry for Agent 15 — Embedding Explorer.

Run via `python launch.py` from the project root.
"""
from __future__ import annotations
import sys
from pathlib import Path

# Ensure package import works when Streamlit runs this file directly
_PKG_ROOT = Path(__file__).resolve().parents[2]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

import streamlit as st

# Load .env so GROQ_API_KEY is picked up without manual export
try:
    from dotenv import load_dotenv
    load_dotenv(_PKG_ROOT / ".env")
except Exception:
    pass

from explorer import db as _db
from explorer.ui.theme import apply_theme, header, metric_tile
from explorer.ui import tab_ingest, tab_embed, tab_project, tab_cluster, tab_explore


st.set_page_config(
    page_title="Embedding Explorer",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _sidebar_status():
    st.sidebar.markdown("### Status")
    ds_name = st.session_state.get("dataset_name")
    ds_id = st.session_state.get("dataset_id")
    corpus = st.session_state.get("corpus_df")
    emb = st.session_state.get("embeddings")
    coords = st.session_state.get("coords2d")
    labels = st.session_state.get("cluster_labels")
    name_map = st.session_state.get("cluster_name_map")

    lines = []
    if ds_name:
        lines.append(f"📦 **Dataset:** `{ds_name}` (#{ds_id})")
        if corpus is not None:
            lines.append(f"   └ {len(corpus)} items")
    else:
        lines.append("📦 No dataset loaded")

    if emb is not None:
        mk = st.session_state.get("model_key", "?")
        lines.append(f"🧬 **Embeddings:** `{mk}` · dim {emb.shape[1]}")
    else:
        lines.append("🧬 No embeddings")

    if coords is not None:
        lines.append(f"🗺️  **2D projection:** ready")
    else:
        lines.append("🗺️  No projection")

    if labels is not None:
        n_clusters = int((set(labels.tolist()) - {-1}).__len__())
        n_noise = int((labels == -1).sum())
        lines.append(f"🔬 **Clusters:** {n_clusters}  ·  noise {n_noise}")
        if name_map:
            lines.append(f"🏷️  {len(name_map)} cluster labels")
    else:
        lines.append("🔬 No clusters")

    st.sidebar.markdown("\n\n".join(lines))

    st.sidebar.divider()
    with st.sidebar.expander("Recent runs", expanded=False):
        try:
            rows = _db.list_recent_runs(limit=10)
        except Exception:
            rows = []
        if not rows:
            st.caption("No runs recorded yet.")
        else:
            import time as _t
            for r in rows:
                when = _t.strftime("%d %b %H:%M", _t.localtime(r["created_at"]))
                st.caption(
                    f"#{r['run_id']} · {when} · **{r['dataset_name']}** · "
                    f"{r['n_clusters']} clusters  ({r['n_noise']} noise) · "
                    f"{r['model_key']}"
                )

    st.sidebar.divider()
    st.sidebar.caption(
        "Agent 15 — Embedding Explorer  \n"
        "Upload any corpus. Embed. Reduce. Cluster. Label.  \n"
        "100% local · no paid APIs."
    )


def _top_metrics():
    corpus = st.session_state.get("corpus_df")
    emb = st.session_state.get("embeddings")
    labels = st.session_state.get("cluster_labels")
    name_map = st.session_state.get("cluster_name_map") or {}

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_tile("Corpus size", str(len(corpus)) if corpus is not None else "—")
    with c2:
        metric_tile("Embedding dim", str(emb.shape[1]) if emb is not None else "—")
    with c3:
        if labels is not None:
            n_clusters = int(len(set(labels.tolist()) - {-1}))
        else:
            n_clusters = None
        metric_tile("Clusters", str(n_clusters) if n_clusters is not None else "—")
    with c4:
        metric_tile("Labels", str(len(name_map)) if name_map else "—")


def main():
    apply_theme()
    _db.init_db()

    header(
        "🧭 Embedding Explorer",
        "Turn any corpus into a map. Find out what's actually in your data.",
    )
    _top_metrics()

    _sidebar_status()

    tabs = st.tabs(["Ingest", "Embed", "Project", "Cluster", "Explore"])
    with tabs[0]:
        tab_ingest.render()
    with tabs[1]:
        tab_embed.render()
    with tabs[2]:
        tab_project.render()
    with tabs[3]:
        tab_cluster.render()
    with tabs[4]:
        tab_explore.render()


if __name__ == "__main__":
    main()
