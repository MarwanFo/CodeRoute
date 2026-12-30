"""Objective precheck of the 20 shared RAG answers; human scores remain blank."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--answers", type=Path, help="Optional answers_shared_20.jsonl path")
    args = parser.parse_args()
    root = args.project_root.resolve()
    answers_path = (args.answers or root / "relecture" / "answers_shared_20.jsonl").resolve()
    answers = [json.loads(line) for line in answers_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(answers) != 20:
        raise ValueError("Exactly 20 shared answers required")
    chunks = {c["chunk_id"]: c for c in (
        json.loads(line) for line in (root / "data" / "rag_index" / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    )}
    rows = []
    for answer in answers:
        retrieved = answer["retrieved_chunk_ids"]
        retrieved_docs = {chunks[cid]["doc_id"] for cid in retrieved}
        cited_docs = [c["doc_id"] for c in answer["citations"]]
        sentences = [line.removeprefix("- ").strip() for line in answer["answer_fr"].splitlines() if line.startswith("- ")]
        fragment = any(line and line[0].islower() for line in sentences)
        rows.append({
            "id": answer["id"], "expected_chunk_in_top5": answer["expected_chunk_id"] in retrieved,
            "citation_count": len(cited_docs), "unique_cited_documents": len(set(cited_docs)),
            "all_cited_docs_retrieved": all(doc in retrieved_docs for doc in cited_docs),
            "possible_sentence_fragment": fragment,
            "pertinente_0_1_chaymae": "", "fidele_0_1_chaymae": "", "note_chaymae": "",
        })
    path = HERE / "precheck_20_FOR_REVIEW.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("20 answers checked; flags are automated hints, human judgments are empty")


if __name__ == "__main__":
    main()
