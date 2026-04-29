"""Tab 1: Ingest — load a corpus from any supported source.

Fixed v2: each source handler stashes the loaded DataFrame in st.session_state under
key '_pending_corpus' (and meta under '_pending_meta'). The 'Use this dataset' button
reads from there, so it survives Streamlit reruns that happen between Load and Use.
"""
from __future__ import annotations
import tempfile
from pathlib import Path

import streamlit as st
import pandas as pd

from .. import ingest, db
from ..config import MIN_CORPUS_SIZE, MAX_CORPUS_SIZE


_PENDING_DF = "_pending_corpus"
_PENDING_META = "_pending_meta"


def _stash(df: pd.DataFrame, meta: dict):
    st.session_state[_PENDING_DF] = df
    st.session_state[_PENDING_META] = meta


def _clear_pending():
    st.session_state.pop(_PENDING_DF, None)
    st.session_state.pop(_PENDING_META, None)


def render():
    st.subheader("1. Ingest")
    st.caption("Load a corpus from any source. Your data is never uploaded anywhere — "
               "everything stays local.")

    source = st.radio(
        "Source",
        ["Job Agent SQLite", "JSONL", "CSV", "TXT", "Folder of .txt/.md", "Paste"],
        horizontal=True,
        key="ingest_source",
        on_change=_clear_pending,
    )

    if source == "Job Agent SQLite":
        _ingest_sqlite()
    elif source == "JSONL":
        _ingest_jsonl()
    elif source == "CSV":
        _ingest_csv()
    elif source == "TXT":
        _ingest_txt()
    elif source == "Folder of .txt/.md":
        _ingest_folder()
    elif source == "Paste":
        _ingest_paste()

    df = st.session_state.get(_PENDING_DF)
    meta = st.session_state.get(_PENDING_META) or {}
    if df is None:
        return

    n = len(df)
    if n < MIN_CORPUS_SIZE:
        st.warning(f"Only {n} item(s) after deduplication. Clustering needs at least "
                   f"{MIN_CORPUS_SIZE} to produce anything meaningful.")
        return

    if df.attrs.get("truncated", False):
        st.warning(f"Corpus was capped at {MAX_CORPUS_SIZE} items for performance.")

    st.markdown(f"**Loaded {n} items.** Preview:")
    preview_cols = ["id", "text"] + [c for c in df.columns if c not in ("id", "text")]
    preview = df[preview_cols].head(5).copy()
    preview["text"] = preview["text"].str.slice(0, 220) + preview["text"].apply(
        lambda t: "…" if len(t) > 220 else ""
    )
    st.dataframe(preview, width="stretch", hide_index=True)

    name = st.text_input(
        "Dataset name (how it appears in the run registry)",
        value=meta.get("default_name", "my-corpus"),
        key="ingest_dataset_name",
    )
    if st.button("Use this dataset", type="primary", key="ingest_use_btn"):
        ds_id = db.record_dataset(
            name=name.strip() or "my-corpus",
            source_type=meta.get("source_type", source.lower()),
            source_path=meta.get("source_path"),
            n_items=n,
            meta=meta.get("extra"),
        )
        st.session_state["dataset_id"] = ds_id
        st.session_state["dataset_name"] = name.strip() or "my-corpus"
        st.session_state["corpus_df"] = df.reset_index(drop=True)
        for k in ("embeddings", "embeddings_meta", "coords2d", "coords2d_meta",
                  "cluster_labels", "cluster_meta", "cluster_name_map"):
            st.session_state.pop(k, None)
        _clear_pending()
        st.success(f"Dataset saved (#{ds_id}). Head to the Embed tab →")
        st.rerun()


# --------------------------- Source handlers --------------------------------

def _ingest_sqlite():
    st.markdown("Point at a SQLite file. For the Job Agent: "
                "`D:\\allen\\Agents\\4. job agent\\jobs.db`")
    path_str = st.text_input("Path to .db file", key="sqlite_path")
    upload = st.file_uploader("…or upload the .db file", type=["db", "sqlite", "sqlite3"],
                              key="sqlite_upload")

    db_path: Path | None = None
    if upload is not None:
        tmp = Path(tempfile.gettempdir()) / f"upload_{upload.name}"
        tmp.write_bytes(upload.getvalue())
        db_path = tmp
    elif path_str.strip():
        p = Path(path_str.strip().strip('"'))
        if p.exists():
            db_path = p
        else:
            st.error(f"File not found: {p}")

    if db_path is None:
        return

    try:
        schema = ingest.inspect_sqlite(db_path)
    except Exception as e:
        st.error(f"Could not open SQLite file: {e}")
        return

    if not schema:
        st.error("No user tables found in this database.")
        return

    table_names = list(schema.keys())
    default_table_idx = table_names.index("jobs") if "jobs" in schema else 0
    table = st.selectbox("Table", table_names, index=default_table_idx, key="sqlite_table")
    all_cols = schema[table]

    if table == "jobs":
        default_text_cols = [c for c in ("title", "description", "full_description")
                             if c in all_cols]
        default_extra = [c for c in ("company", "location", "url", "source", "match_score")
                         if c in all_cols]
    else:
        default_text_cols = all_cols[:1]
        default_extra = []

    text_cols = st.multiselect(
        "Text columns (will be concatenated per row)",
        all_cols, default=default_text_cols, key="sqlite_text_cols",
    )
    extra_cols = st.multiselect(
        "Extra columns to keep (shown when you click a point)",
        [c for c in all_cols if c not in text_cols], default=default_extra,
        key="sqlite_extra_cols",
    )

    if not text_cols:
        st.info("Pick at least one text column.")
        return

    if st.button("Load rows", key="sqlite_load"):
        with st.spinner("Reading…"):
            try:
                df = ingest.from_sqlite(db_path, table, text_cols, extra_cols)
            except Exception as e:
                st.error(f"Load failed: {e}")
                return
        _stash(df, {
            "source_type": "sqlite",
            "source_path": str(db_path),
            "default_name": f"{table}-{db_path.stem}",
            "extra": {"table": table, "text_cols": text_cols, "extra_cols": extra_cols},
        })


def _save_upload_tmp(upload) -> Path:
    tmp = Path(tempfile.gettempdir()) / f"upload_{upload.name}"
    tmp.write_bytes(upload.getvalue())
    return tmp


def _ingest_jsonl():
    up = st.file_uploader("Upload .jsonl", type=["jsonl", "json"], key="jsonl_upload")
    if up is None:
        return
    path = _save_upload_tmp(up)
    try:
        import json
        first_line = ""
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    first_line = line
                    break
        fields = list(json.loads(first_line).keys()) if first_line else []
    except Exception:
        fields = []

    if not fields:
        st.warning("Couldn't parse the first line as JSON. If this is a JSON file with a "
                   "top-level array (not one-JSON-per-line), convert it first.")
        fields = ["text"]

    preferred = ["full_description", "description", "text", "snippet", "body", "content"]
    default_idx = 0
    for p in preferred:
        if p in fields:
            default_idx = fields.index(p)
            break

    text_field = st.selectbox(
        "Text field", fields, index=default_idx, key="jsonl_field",
    )
    if st.button("Load", key="jsonl_load"):
        try:
            df = ingest.from_jsonl(path, text_field=text_field)
        except Exception as e:
            st.error(str(e))
            return
        _stash(df, {
            "source_type": "jsonl", "source_path": str(path),
            "default_name": up.name.rsplit(".", 1)[0],
        })


def _ingest_csv():
    up = st.file_uploader("Upload .csv", type=["csv"], key="csv_upload")
    if up is None:
        return
    path = _save_upload_tmp(up)
    try:
        head = pd.read_csv(path, nrows=1)
        cols = list(head.columns)
    except Exception as e:
        st.error(f"Couldn't read CSV: {e}")
        return
    default = "text" if "text" in cols else (cols[0] if cols else "text")
    text_field = st.selectbox(
        "Text column", cols,
        index=cols.index(default) if default in cols else 0,
        key="csv_field",
    )
    if st.button("Load", key="csv_load"):
        try:
            df = ingest.from_csv(path, text_field=text_field)
        except Exception as e:
            st.error(str(e))
            return
        _stash(df, {
            "source_type": "csv", "source_path": str(path),
            "default_name": up.name.rsplit(".", 1)[0],
        })


def _ingest_txt():
    up = st.file_uploader("Upload .txt", type=["txt", "md"], key="txt_upload")
    if up is None:
        return
    path = _save_upload_tmp(up)
    st.caption("The file is split on blank lines; each paragraph becomes one item.")
    if st.button("Load", key="txt_load"):
        df = ingest.from_txt(path)
        _stash(df, {
            "source_type": "txt", "source_path": str(path),
            "default_name": up.name.rsplit(".", 1)[0],
        })


def _ingest_folder():
    folder = st.text_input("Folder path (local)", key="folder_path")
    if not folder.strip():
        return
    p = Path(folder.strip().strip('"'))
    if not p.exists() or not p.is_dir():
        st.error("Folder not found.")
        return
    if st.button("Load all .txt and .md", key="folder_load"):
        df = ingest.from_folder(p)
        _stash(df, {
            "source_type": "folder", "source_path": str(p),
            "default_name": p.name,
        })


def _ingest_paste():
    text = st.text_area(
        "Paste content (one item per line, or paragraphs separated by blank lines)",
        height=220, key="paste_text",
    )
    if st.button("Load", key="paste_load", disabled=not text.strip()):
        if "\n\n" in text:
            chunks = [c.strip() for c in text.split("\n\n") if c.strip()]
            df = ingest._finalize(pd.DataFrame({"text": chunks}))
        else:
            df = ingest.from_paste(text)
        _stash(df, {
            "source_type": "paste", "source_path": None,
            "default_name": "pasted",
        })
