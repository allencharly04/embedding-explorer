"""Tab 5: Explore — interactive Plotly scatter, cluster legend, free-text search."""
from __future__ import annotations
import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ..embed import EmbedEngine
from ..search import top_k_similar
from .theme import plotly_template


# Palette — enough distinct colours for ~20 clusters; noise is grey
_PALETTE = [
    "#38BDF8", "#F59E0B", "#22C55E", "#EC4899", "#A855F7", "#EF4444",
    "#14B8A6", "#FACC15", "#6366F1", "#F97316", "#84CC16", "#06B6D4",
    "#DB2777", "#8B5CF6", "#10B981", "#EAB308", "#3B82F6", "#F43F5E",
    "#0EA5E9", "#D946EF",
]
_NOISE_COLOR = "#475569"


def _color_for(cid: int) -> str:
    if cid < 0:
        return _NOISE_COLOR
    return _PALETTE[cid % len(_PALETTE)]


def _short(s: str, n: int = 90) -> str:
    s = s.replace("\n", " ").strip()
    return s if len(s) <= n else s[:n] + "…"


def render():
    st.subheader("5. Explore")

    coords = st.session_state.get("coords2d")
    labels = st.session_state.get("cluster_labels")
    df = st.session_state.get("corpus_df")
    emb = st.session_state.get("embeddings")

    if coords is None or labels is None or df is None or emb is None:
        st.info("You need a dataset with embeddings, a 2D projection, and clustering "
                "complete. Work through the previous tabs first.")
        return

    name_map: dict = st.session_state.get("cluster_name_map", {}) or {}

    # ---------- Left panel: controls + search + legend ------------------------
    left, right = st.columns([0.34, 0.66], gap="medium")

    with left:
        st.markdown("#### Search")
        query = st.text_input(
            "Find nearest neighbours to…",
            placeholder="e.g. 'remote ML engineer with python and pytorch'",
            key="explore_query",
        )
        top_k = st.slider("How many neighbours", 3, 30, 10)

        highlight_idx: list[int] = []
        highlight_sims: list[float] = []
        if query.strip():
            try:
                engine = EmbedEngine(st.session_state["model_key"])
                q_vec = engine.encode_query(query.strip())
                hits = top_k_similar(q_vec, emb, k=top_k)
                highlight_idx = [i for i, _ in hits]
                highlight_sims = [s for _, s in hits]
            except Exception as e:
                st.warning(f"Query embedding failed: {e}")

        st.markdown("#### Clusters")
        # Build legend with counts + labels, sorted by size
        unique, counts = np.unique(labels, return_counts=True)
        legend_rows = sorted(
            [(int(c), int(n)) for c, n in zip(unique, counts)],
            key=lambda r: (-1 if r[0] == -1 else 0, -r[1]),
        )

        # Let user toggle cluster visibility
        visible = st.session_state.setdefault("_visible_clusters", {})
        # Show visible-toggle as a compact rendered list
        for cid, cnt in legend_rows:
            name = "noise / unclustered" if cid == -1 else name_map.get(cid, f"Cluster {cid}")
            color = _color_for(cid)
            key = f"vis_{cid}"
            cur = visible.get(cid, True)
            cols_ = st.columns([0.08, 0.62, 0.30])
            with cols_[0]:
                st.markdown(
                    f"<div style='width:14px;height:14px;border-radius:3px;"
                    f"background:{color};margin-top:6px'></div>",
                    unsafe_allow_html=True,
                )
            with cols_[1]:
                new_val = st.checkbox(
                    name, value=cur, key=key, label_visibility="visible",
                )
                visible[cid] = new_val
            with cols_[2]:
                st.markdown(f"<div style='color:#64748B;font-size:12px;"
                            f"text-align:right;margin-top:6px'>{cnt}</div>",
                            unsafe_allow_html=True)

    # ---------- Right panel: Plotly scatter ----------------------------------
    with right:
        fig = go.Figure(layout=plotly_template()["layout"])

        highlight_set = set(highlight_idx)

        # One trace per cluster for clean legend toggling
        for cid, _cnt in legend_rows:
            if not visible.get(cid, True):
                continue
            mask = labels == cid
            xs = coords[mask, 0]
            ys = coords[mask, 1]
            idxs = np.where(mask)[0]
            # Hover text
            texts_for_hover = [
                _short(df.iloc[i]["text"], 160) for i in idxs
            ]
            name = "noise" if cid == -1 else name_map.get(cid, f"Cluster {cid}")
            color = _color_for(cid)
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="markers",
                name=name,
                marker=dict(
                    size=7,
                    color=color,
                    opacity=0.35 if cid == -1 else 0.8,
                    line=dict(width=0),
                ),
                text=texts_for_hover,
                customdata=idxs,
                hovertemplate="<b>%{text}</b><extra></extra>",
            ))

        # Overlay highlights as an extra ringed trace
        if highlight_idx:
            hx = coords[highlight_idx, 0]
            hy = coords[highlight_idx, 1]
            fig.add_trace(go.Scatter(
                x=hx, y=hy, mode="markers",
                name=f"Query matches ({len(highlight_idx)})",
                marker=dict(
                    size=14, color="rgba(0,0,0,0)",
                    line=dict(width=2.5, color="#F1F5F9"),
                ),
                hoverinfo="skip",
                showlegend=True,
            ))

        fig.update_layout(height=560, showlegend=True)
        st.plotly_chart(fig, use_container_width=True, theme=None)

    # ---------- Bottom: details for search hits (or cluster samples) ---------
    st.divider()
    if highlight_idx:
        st.markdown(f"#### Top {len(highlight_idx)} matches for “{query}”")
        for rank, (idx, sim) in enumerate(zip(highlight_idx, highlight_sims), 1):
            row = df.iloc[idx]
            cid = int(labels[idx])
            lab = "noise" if cid == -1 else name_map.get(cid, f"Cluster {cid}")
            _render_item_card(rank, sim, cid, lab, row)
    else:
        st.markdown("#### Cluster preview")
        st.caption("Pick a cluster to see 5 random items from it.")
        cluster_choices = [c for c, _ in legend_rows if c != -1]
        if not cluster_choices:
            st.info("No clusters yet — go back to the Cluster tab.")
            return
        default = cluster_choices[0]
        cid_pick = st.selectbox(
            "Cluster",
            cluster_choices,
            format_func=lambda c: (
                f"#{c} · {name_map.get(c, f'Cluster {c}')} · "
                f"{int((labels == c).sum())} items"
            ),
            index=cluster_choices.index(default) if default in cluster_choices else 0,
        )
        idxs = np.where(labels == cid_pick)[0]
        if len(idxs) == 0:
            st.info("Empty cluster.")
            return
        rng = np.random.default_rng(42)
        sample = rng.choice(idxs, size=min(5, len(idxs)), replace=False)
        for rank, i in enumerate(sample, 1):
            _render_item_card(rank, None, int(cid_pick),
                              name_map.get(int(cid_pick), f"Cluster {cid_pick}"),
                              df.iloc[int(i)])


def _render_item_card(rank: int, sim: float | None, cid: int, label: str,
                      row: pd.Series):
    color = _color_for(cid)
    header_bits = [f"#{rank}"]
    if sim is not None:
        header_bits.append(f"sim={sim:.3f}")
    header_bits.append(
        f"<span style='display:inline-block;width:10px;height:10px;"
        f"border-radius:50%;background:{color};vertical-align:middle;"
        f"margin-right:4px'></span>{html.escape(label)}"
    )
    # Render any extra columns we preserved from ingest
    extras = []
    for c in row.index:
        if c in ("id", "text"):
            continue
        v = row[c]
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        s = str(v).strip()
        if not s:
            continue
        extras.append(f"<b>{html.escape(c)}</b>: {html.escape(s[:120])}")
    meta_html = "  ·  ".join(header_bits + extras)

    body_text = str(row.get("text", ""))
    # Truncate at 800 chars in the card; user can see more by scrolling the corpus
    truncated = len(body_text) > 800
    shown = body_text[:800] + ("…" if truncated else "")

    st.markdown(
        f'<div class="item-card">'
        f'<div class="meta">{meta_html}</div>'
        f'<div class="body">{html.escape(shown)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
