"""SQLite store for dataset registry, run history, and cluster labels."""
from __future__ import annotations
import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .config import DB_PATH


SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    source_type TEXT NOT NULL,           -- sqlite | jsonl | csv | txt | folder | paste
    source_path TEXT,
    n_items INTEGER,
    created_at REAL NOT NULL,
    meta_json TEXT                       -- free-form JSON
);

CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id INTEGER NOT NULL,
    model_key TEXT NOT NULL,
    umap_config_json TEXT NOT NULL,
    hdbscan_config_json TEXT NOT NULL,
    n_clusters INTEGER,
    n_noise INTEGER,
    created_at REAL NOT NULL,
    FOREIGN KEY(dataset_id) REFERENCES datasets(id)
);

CREATE TABLE IF NOT EXISTS cluster_labels (
    run_id INTEGER NOT NULL,
    cluster_id INTEGER NOT NULL,
    label TEXT NOT NULL,
    label_source TEXT NOT NULL,          -- ollama | groq | manual
    PRIMARY KEY (run_id, cluster_id),
    FOREIGN KEY(run_id) REFERENCES runs(id)
);
"""


@contextmanager
def connect(path: Path | str = DB_PATH):
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db():
    with connect() as con:
        con.executescript(SCHEMA)


def record_dataset(name: str, source_type: str, source_path: str | None,
                   n_items: int, meta: dict[str, Any] | None = None) -> int:
    init_db()
    with connect() as con:
        cur = con.execute(
            "INSERT INTO datasets (name, source_type, source_path, n_items, created_at, meta_json)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (name, source_type, source_path, n_items, time.time(),
             json.dumps(meta or {})),
        )
        return cur.lastrowid


def record_run(dataset_id: int, model_key: str, umap_cfg: dict, hdb_cfg: dict,
               n_clusters: int, n_noise: int) -> int:
    init_db()
    with connect() as con:
        cur = con.execute(
            "INSERT INTO runs (dataset_id, model_key, umap_config_json, hdbscan_config_json,"
            " n_clusters, n_noise, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (dataset_id, model_key, json.dumps(umap_cfg), json.dumps(hdb_cfg),
             n_clusters, n_noise, time.time()),
        )
        return cur.lastrowid


def save_cluster_label(run_id: int, cluster_id: int, label: str, source: str):
    init_db()
    with connect() as con:
        con.execute(
            "INSERT OR REPLACE INTO cluster_labels (run_id, cluster_id, label, label_source)"
            " VALUES (?, ?, ?, ?)",
            (run_id, cluster_id, label, source),
        )


def list_recent_runs(limit: int = 10) -> list[dict]:
    init_db()
    with connect() as con:
        rows = con.execute(
            "SELECT r.id AS run_id, r.model_key, r.n_clusters, r.n_noise, r.created_at,"
            "       d.name AS dataset_name, d.n_items"
            " FROM runs r JOIN datasets d ON d.id = r.dataset_id"
            " ORDER BY r.created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
