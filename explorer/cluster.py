"""HDBSCAN clustering + per-cluster auto-labelling via local Ollama or Groq."""
from __future__ import annotations
import json
import os
import random
from typing import Any

import numpy as np
import requests

from .config import HDBSCAN_DEFAULTS, OLLAMA_URL, OLLAMA_MODEL, GROQ_MODEL


# ----------------------------- Clustering ----------------------------------

def cluster_points(
    points_2d: np.ndarray,
    min_cluster_size: int | None = None,
    min_samples: int | None = None,
    method: str | None = None,
) -> np.ndarray:
    """Return int array of cluster labels. -1 = noise."""
    import hdbscan  # deferred

    cfg = dict(HDBSCAN_DEFAULTS)
    if min_cluster_size is not None:
        cfg["min_cluster_size"] = max(2, int(min_cluster_size))
    if min_samples is not None:
        cfg["min_samples"] = max(1, int(min_samples))
    if method is not None:
        cfg["cluster_selection_method"] = str(method)

    clusterer = hdbscan.HDBSCAN(**cfg)
    labels = clusterer.fit_predict(points_2d.astype(np.float64))
    return labels.astype(int)


def cluster_summary(labels: np.ndarray) -> dict[str, int]:
    unique, counts = np.unique(labels, return_counts=True)
    n_noise = int(counts[unique == -1].sum()) if -1 in unique else 0
    n_clusters = int((unique != -1).sum())
    return {"n_clusters": n_clusters, "n_noise": n_noise, "n_total": int(len(labels))}


# -------------------- Auto-labelling via LLM -------------------------------

_LABEL_PROMPT = """You are labelling a cluster of short text items that a clustering algorithm grouped together.

Look at the examples below and produce a SHORT label (2-6 words, Title Case) that describes
what all or most of these items have in common. If the items are too mixed to share a theme,
respond with: Mixed / Unclear

Return ONLY the label itself. No explanation, no quotes, no punctuation at the end.

Cluster examples:
{examples}

Label:"""


def _format_examples(texts: list[str], k: int = 8, max_chars: int = 300) -> str:
    sample = texts[:k]
    lines = []
    for i, t in enumerate(sample, 1):
        snippet = t.replace("\n", " ").strip()
        if len(snippet) > max_chars:
            snippet = snippet[:max_chars] + "…"
        lines.append(f"{i}. {snippet}")
    return "\n".join(lines)


def _label_via_ollama(prompt: str, timeout: int = 60) -> str | None:
    try:
        r = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False,
                  "options": {"temperature": 0.2, "num_predict": 30}},
            timeout=timeout,
        )
        if r.status_code != 200:
            return None
        data = r.json()
        text = (data.get("response") or "").strip()
        return _clean_label(text)
    except Exception:
        return None


def _label_via_groq(prompt: str) -> str | None:
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        return None
    try:
        from groq import Groq
        client = Groq(api_key=key)
        resp = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=30,
        )
        text = resp.choices[0].message.content or ""
        return _clean_label(text.strip())
    except Exception:
        return None


def _clean_label(s: str) -> str:
    s = s.strip().strip('"').strip("'")
    # Kill any accidental preambles
    for prefix in ("Label:", "label:", "Cluster:", "cluster:"):
        if s.startswith(prefix):
            s = s[len(prefix):].strip()
    # Take only the first line
    s = s.split("\n")[0].strip()
    # Cap length
    if len(s) > 60:
        s = s[:60].rstrip() + "…"
    return s or "Unlabelled"


def ollama_available() -> bool:
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=2)
        return r.status_code == 200
    except Exception:
        return False


def label_clusters(
    texts: list[str],
    labels: np.ndarray,
    backend: str = "auto",           # auto | ollama | groq
    sample_size: int = 8,
    rng_seed: int = 0,
) -> tuple[dict[int, str], str]:
    """Return ({cluster_id: label_text}, backend_used)."""
    unique = sorted(int(c) for c in set(labels.tolist()) if c != -1)
    out: dict[int, str] = {}
    if not unique:
        return out, "none"

    # Decide backend
    if backend == "auto":
        backend_used = "ollama" if ollama_available() else ("groq" if os.environ.get("GROQ_API_KEY") else "heuristic")
    else:
        backend_used = backend

    rng = random.Random(rng_seed)
    for cid in unique:
        idx = [i for i, l in enumerate(labels) if l == cid]
        rng.shuffle(idx)
        sample_idx = idx[:sample_size]
        sample_texts = [texts[i] for i in sample_idx]
        prompt = _LABEL_PROMPT.format(examples=_format_examples(sample_texts, k=sample_size))

        label: str | None = None
        if backend_used == "ollama":
            label = _label_via_ollama(prompt)
        elif backend_used == "groq":
            label = _label_via_groq(prompt)

        if not label:
            # Heuristic fallback: most-common meaningful word
            label = _heuristic_label(sample_texts)

        out[cid] = label

    return out, backend_used


# --------------------- Heuristic fallback ----------------------------------

_STOP = set("""
a an the and or of to in for on at by with from is are was were be been being as that this it its these those
we you they i he she him her them us our their my your mine yours hers his if then than so not no yes
job role position team company work working experience years skills required preferred must have should
about who what when where why how per month via using like just can will would could should
""".split())


def _heuristic_label(sample_texts: list[str]) -> str:
    from collections import Counter
    import re
    bag = Counter()
    for t in sample_texts:
        for w in re.findall(r"[A-Za-zÄÖÜäöüß]{3,}", t.lower()):
            if w in _STOP:
                continue
            bag[w] += 1
    top = [w for w, _ in bag.most_common(3)]
    if not top:
        return "Unlabelled"
    return " / ".join(w.title() for w in top)
