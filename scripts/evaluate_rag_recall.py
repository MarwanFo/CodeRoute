"""Evaluate passage-level Recall@5 on Marwan's 40 fixed RAG questions.

Run from the project root: .venv/Scripts/python scripts/evaluate_rag_recall.py
The embedding model must already be cached; this evaluation never downloads it.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from src.rag.indexer import RAG_INDEX_DIR  # noqa: E402
from src.rag.retriever import RuleRetriever  # noqa: E402

QUESTIONS = PROJECT_ROOT / "data" / "rag_eval" / "marwan_40_questions.jsonl"
OUT_DIR = PROJECT_ROOT / "reports" / "rag_eval"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    questions = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(questions) != 40 or len({q["id"] for q in questions}) != 40:
        raise ValueError("Benchmark must contain exactly 40 questions with unique IDs")

    retriever = RuleRetriever()
    by_id = {chunk["chunk_id"]: chunk for chunk in retriever.chunks}
    rows = []
    for q in questions:
        expected = q["expected_chunk_id"]
        if expected not in by_id:
            raise ValueError(f"Missing gold passage {expected} for {q['id']}")
        gold = by_id[expected]
        results = retriever.search(q["question"], top_k=5)
        ids = [passage.chunk_id for passage in results]
        docs = [passage.doc_id for passage in results]
        rank = ids.index(expected) + 1 if expected in ids else None
        rows.append(
            {
                "id": q["id"],
                "question": q["question"],
                "expected_chunk_id": expected,
                "expected_doc_id": gold["doc_id"],
                "expected_section": gold["page_or_section"],
                "expected_url": gold["url"],
                "hit_at_5": rank is not None,
                "gold_rank": rank,
                "doc_hit_at_5": gold["doc_id"] in docs,
                "top_5_chunk_ids": ids,
                "top_5_doc_ids": docs,
            }
        )

    n = len(rows)
    summary = {
        "metric": "passage Recall@5 (one expected chunk per question)",
        "questions": n,
        "passage_hits_at_5": sum(row["hit_at_5"] for row in rows),
        "passage_recall_at_5": sum(row["hit_at_5"] for row in rows) / n,
        "document_hits_at_5": sum(row["doc_hit_at_5"] for row in rows),
        "document_recall_at_5": sum(row["doc_hit_at_5"] for row in rows) / n,
        "mrr_at_5": sum(1 / row["gold_rank"] for row in rows if row["gold_rank"]) / n,
        "hits_by_owner": {
            owner: {"hit": sum(r["hit_at_5"] for r in rows if by_id[r["expected_chunk_id"]]["owner"] == owner),
                    "total": sum(by_id[r["expected_chunk_id"]]["owner"] == owner for r in rows)}
            for owner in sorted({by_id[r["expected_chunk_id"]]["owner"] for r in rows})
        },
        "missed_ids": [row["id"] for row in rows if not row["hit_at_5"]],
        "index_model": retriever.model_name,
        "index_chunks": len(retriever.chunks),
        "questions_sha256": _sha256(QUESTIONS),
        "index_sha256": _sha256(RAG_INDEX_DIR / "faiss.index"),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "marwan_40_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (OUT_DIR / "marwan_40_results.csv").open("w", encoding="utf-8", newline="") as file:
        fieldnames = ["id", "question", "expected_chunk_id", "expected_doc_id", "expected_section", "expected_url",
                      "hit_at_5", "gold_rank", "doc_hit_at_5", "top_5_chunk_ids", "top_5_doc_ids"]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "|".join(value) if isinstance(value, list) else value for key, value in row.items()})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
