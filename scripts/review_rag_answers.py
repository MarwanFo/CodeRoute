"""Create a shared 20-answer RAG review set from Marwan's fixed S5 questions.

Run: .venv/Scripts/python scripts/review_rag_answers.py
The output is a review aid; it does not replace either student's manual reading.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from src.rag.generator import CitedRAGAnswerer  # noqa: E402
from src.rag.retriever import RuleRetriever  # noqa: E402


def main() -> None:
    questions_path = PROJECT_ROOT / "data" / "rag_eval" / "marwan_40_questions.jsonl"
    questions = [json.loads(line) for line in questions_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    selected = questions[:20]
    if len(selected) != 20 or [q["id"] for q in selected] != [f"M{i:02d}" for i in range(1, 21)]:
        raise ValueError("The shared answer review set must contain M01-M20")
    answerer = CitedRAGAnswerer(RuleRetriever(), ollama_url=None)
    output = PROJECT_ROOT / "reports" / "rag_eval" / "marwan_20_answers.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        for q in selected:
            answer = answerer.answer(q["question"])
            file.write(json.dumps({
                "id": q["id"], "question": q["question"], "expected_chunk_id": q["expected_chunk_id"],
                "found": answer.found, "answer_fr": answer.answer_fr, "citations": answer.citations,
                "retrieved_chunk_ids": [p.chunk_id for p in answer.passages],
                "backend": answer.backend,
            }, ensure_ascii=False) + "\n")
    print(f"Wrote {len(selected)} answers to {output}")


if __name__ == "__main__":
    main()
