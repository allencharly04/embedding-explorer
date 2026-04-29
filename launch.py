"""
Agent 15 — Embedding Explorer
Run:  python launch.py
"""
from __future__ import annotations
import os
import sys
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
PORT = int(os.environ.get("EMBED_EXPLORER_PORT", "8515"))


def _ensure_env():
    """Create folders the app writes to."""
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "runs").mkdir(exist_ok=True)
    (ROOT / "runs" / "emb_cache").mkdir(exist_ok=True)


def main():
    _ensure_env()
    app = ROOT / "explorer" / "ui" / "app.py"
    if not app.exists():
        print(f"ERROR: UI entry not found at {app}")
        sys.exit(1)

    cmd = [
        sys.executable, "-m", "streamlit", "run", str(app),
        "--server.port", str(PORT),
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false",
        "--theme.base", "dark",
    ]
    print(f"→ Launching Embedding Explorer on http://localhost:{PORT}")
    print(f"  (Ctrl+C to stop)")
    try:
        subprocess.run(cmd, cwd=str(ROOT), check=False)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
