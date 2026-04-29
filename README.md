# Embedding Explorer

Interactive 2D map of any text corpus using sentence embeddings, UMAP, and HDBSCAN clustering with LLM auto-labelling.

Built as part of an AI agent portfolio. Originally designed to explore scraped job postings, but works on any plain-text corpus: research papers, news articles, customer reviews, GitHub issues, conversation logs.

## What it does

1. **Ingest** - load text from SQLite, JSONL, CSV, TXT, folders, or paste-in
2. **Embed** - convert each item to a 384-dim vector using sentence-transformers (multilingual MiniLM by default)
3. **Project** - reduce to 2D with UMAP for visualization
4. **Cluster** - group similar items using HDBSCAN
5. **Label** - auto-name each cluster using a local LLM via Ollama, or Groq, or a heuristic fallback
6. **Explore** - search the corpus with cosine similarity, color points by cluster

## Tech stack

- Python 3.11
- Streamlit (UI)
- sentence-transformers (embeddings)
- UMAP (dimensionality reduction)
- HDBSCAN (clustering)
- Ollama / Groq (optional LLM auto-labelling)
- SQLite (persistence)
- Plotly (interactive scatter plot)

## Quick start

```bash
conda create -n embed-explorer python=3.11 -y
conda activate embed-explorer
pip install -r requirements.txt
python launch.py
```

App opens at `http://localhost:8515`.

## Workflow

Each project run is saved to a separate folder under `runs/`. Inside the app, use the tabs in order:

1. **Ingest** - pick your data source, preview the rows, save the corpus
2. **Embed** - choose a model, run encoding (cached to disk)
3. **Project** - adjust UMAP parameters until clusters look distinct
4. **Cluster** - tune HDBSCAN, optionally enable LLM auto-labelling
5. **Explore** - interactive 2D map with click-to-inspect and similarity search

## Models supported

Sentence-transformers models defined in `explorer/config.py`:

- `paraphrase-multilingual-MiniLM-L12-v2` (default - 384 dim, German + English + 100 languages)
- `all-MiniLM-L6-v2` (faster, English only)
- `all-mpnet-base-v2` (higher quality, slower, English)

Add new models by editing the registry in `config.py`.

## Project structure

embedding-explorer/
├── launch.py                # entry point
├── requirements.txt
├── explorer/
│   ├── config.py            # model registry, paths
│   ├── db.py                # SQLite layer
│   ├── ingest.py            # data loaders
│   ├── embed.py             # sentence-transformers wrapper
│   ├── project.py           # UMAP wrapper
│   ├── cluster.py           # HDBSCAN + labelling
│   ├── search.py            # cosine top-k
│   └── ui/                  # Streamlit tabs
├── data/                    # input corpora
└── runs/                    # per-project artifacts (gitignored)


## Author

Built by [Allen Mathew Charly](https://github.com/allencharly04). M.Sc. Digital Engineering & Management, RWTH Aachen / DLR.

Part of an [agent portfolio](https://github.com/allencharly04) covering job search automation, stock analysis, computer vision, and digital twins.