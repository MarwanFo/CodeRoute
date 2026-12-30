"""Check the 30-question prompt set against the current CodeRoute retriever."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.project_root.resolve()
    sys.path.insert(0, str(root))
    from src.rag.retriever import RuleRetriever  # noqa: E402

    questions = [json.loads(x) for x in (HERE / "questions_30.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(questions) != 30 or len({q["id"] for q in questions}) != 30:
        raise ValueError("Expected 30 distinct questions")
    retriever = RuleRetriever()
    chunks = {c["chunk_id"]: c for c in retriever.chunks}
    rows = []
    for q in questions:
        expected = q["expected_chunk_id"]
        if expected and expected not in chunks:
            raise ValueError(f"Expected chunk missing from index: {expected}")
        results = retriever.search(q["question"], top_k=5)
        ids = [p.chunk_id for p in results]
        rows.append({
            "id": q["id"], "expected_chunk_id": expected or "", "gold_rank": ids.index(expected) + 1 if expected in ids else "",
            "top_5_chunk_ids": " | ".join(ids),
        })
    with (HERE / "retrieval_preflight.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    hits = sum(bool(row["gold_rank"]) for row in rows if row["expected_chunk_id"])
    print(f"24 in-corpus questions, gold passage in top 5: {hits}/24; 6 out-of-corpus questions")


if __name__ == "__main__":
    main()
