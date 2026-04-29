"""Loaders for every supported input type.

Each loader returns a pandas DataFrame with at minimum:
  - id:   unique per row (string)
  - text: the text to embed (string)
Optional columns are preserved and shown in the Explore tab when a point is clicked.
"""
from __future__ import annotations
import hashlib
import json
import sqlite3
from pathlib import Path

import pandas as pd

from .config import MAX_TEXT_CHARS, MAX_CORPUS_SIZE


def _mk_id(text: str, idx: int) -> str:
    h = hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()[:10]
    return f"r{idx:06d}_{h}"


def _finalize(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """Common post-processing: truncate, dedupe, id, size-check."""
    if text_col != "text":
        df = df.rename(columns={text_col: "text"})
    df = df.dropna(subset=["text"])
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 0]
    # Truncate very long items
    df["text"] = df["text"].str.slice(0, MAX_TEXT_CHARS)
    # Deduplicate on exact text
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    # Assign ids
    df["id"] = [_mk_id(t, i) for i, t in enumerate(df["text"])]
    # Move id + text to the front
    cols = ["id", "text"] + [c for c in df.columns if c not in ("id", "text")]
    df = df[cols]
    if len(df) > MAX_CORPUS_SIZE:
        df = df.head(MAX_CORPUS_SIZE).copy()
        df.attrs["truncated"] = True
    return df


def from_paste(blob: str) -> pd.DataFrame:
    """One line per item."""
    lines = [ln.strip() for ln in blob.splitlines() if ln.strip()]
    df = pd.DataFrame({"text": lines})
    return _finalize(df)


def from_jsonl(path: Path, text_field: str = "text") -> pd.DataFrame:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    df = pd.DataFrame(rows)
    if text_field not in df.columns:
        raise ValueError(
            f"Field '{text_field}' not found. Available: {list(df.columns)[:10]}"
        )
    return _finalize(df, text_col=text_field)


def from_csv(path: Path, text_field: str = "text") -> pd.DataFrame:
    df = pd.read_csv(path)
    if text_field not in df.columns:
        raise ValueError(
            f"Column '{text_field}' not found. Available: {list(df.columns)[:10]}"
        )
    return _finalize(df, text_col=text_field)


def from_txt(path: Path) -> pd.DataFrame:
    """Split on blank lines to get logical chunks."""
    raw = Path(path).read_text(encoding="utf-8", errors="ignore")
    chunks = [c.strip() for c in raw.split("\n\n") if c.strip()]
    return _finalize(pd.DataFrame({"text": chunks}))


def from_folder(folder: Path, patterns=("*.txt", "*.md")) -> pd.DataFrame:
    folder = Path(folder)
    files = []
    for pat in patterns:
        files.extend(folder.rglob(pat))
    rows = []
    for p in files:
        try:
            text = p.read_text(encoding="utf-8", errors="ignore").strip()
        except Exception:
            continue
        if not text:
            continue
        rows.append({"text": text, "filename": p.name, "path": str(p)})
    return _finalize(pd.DataFrame(rows))


def inspect_sqlite(path: Path) -> dict[str, list[str]]:
    """Return {table_name: [column_names]} for all user tables."""
    with sqlite3.connect(str(path)) as con:
        con.row_factory = sqlite3.Row
        tables = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        )]
        out = {}
        for t in tables:
            cols = [r[1] for r in con.execute(f"PRAGMA table_info({t})")]
            out[t] = cols
        return out


def from_sqlite(path: Path, table: str, text_cols: list[str],
                extra_cols: list[str] | None = None) -> pd.DataFrame:
    """Pull rows from a SQLite table. Concatenate text_cols with a separator.

    Designed for Allen's Job Agent DB: typically table='jobs' with
    text_cols=['title', 'description'] and extra_cols=['company', 'location', 'url'].
    """
    extra_cols = extra_cols or []
    # Quote identifiers defensively — SQLite allows weird column names
    def q(name: str) -> str:
        return '"' + name.replace('"', '""') + '"'

    select_cols = [q(c) for c in (text_cols + extra_cols)]
    sql = f'SELECT {", ".join(select_cols)} FROM {q(table)}'
    with sqlite3.connect(str(path)) as con:
        df = pd.read_sql_query(sql, con)

    # Combine text columns into a single 'text' column
    def _combine(row) -> str:
        parts = []
        for c in text_cols:
            v = row.get(c)
            if v is None or (isinstance(v, float) and pd.isna(v)):
                continue
            s = str(v).strip()
            if s:
                parts.append(s)
        return "\n\n".join(parts)

    df["text"] = df.apply(_combine, axis=1)
    keep = ["text"] + [c for c in extra_cols if c in df.columns]
    return _finalize(df[keep])
