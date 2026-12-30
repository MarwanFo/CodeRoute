"""Build an independent review sheet for the same 20 RAG answers as Marwan."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    source = args.project_root.resolve() / "reports" / "rag_eval" / "marwan_20_answers.jsonl"
    if not source.exists():
        parser.error(f"Fichier commun introuvable : {source}")
    shutil.copyfile(source, HERE / "answers_shared_20.jsonl")
    answers = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(answers) != 20 or [a["id"] for a in answers] != [f"M{i:02d}" for i in range(1, 21)]:
        raise ValueError("Le lot commun doit contenir M01–M20")
    with (HERE / "review_20_chaymae.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "question", "answer_fr", "cited_doc_ids", "pertinente_0_1",
                                                  "fidele_aux_sources_0_1", "citation_correcte_0_1", "note_chaymae"])
        writer.writeheader()
        for a in answers:
            writer.writerow({
                "id": a["id"], "question": a["question"], "answer_fr": a["answer_fr"],
                "cited_doc_ids": " | ".join(c["doc_id"] for c in a["citations"]),
                "pertinente_0_1": "", "fidele_aux_sources_0_1": "", "citation_correcte_0_1": "", "note_chaymae": "",
            })
    print("Copied 20 common answers and prepared blank independent review columns")


if __name__ == "__main__":
    main()
