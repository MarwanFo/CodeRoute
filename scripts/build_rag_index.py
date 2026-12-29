"""Build the local FAISS RAG index from all inventoried documents (F6 / C6).

Usage:
    python scripts/build_rag_index.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.indexer import build_faiss_index


def main() -> None:
    meta = build_faiss_index()
    print("=== CodeRoute RAG Index Built ===")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
