"""Summarize Chaymae's completed 20-answer independent RAG review."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="The existing review_20_chaymae.csv")
    args = parser.parse_args()
    with args.input.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 20 or len({row["id"] for row in rows}) != 20:
        raise ValueError("Exactly 20 distinct shared answers required")
    fields = ("pertinente_0_1", "fidele_aux_sources_0_1", "citation_correcte_0_1")
    for row in rows:
        for field in fields:
            if row[field] not in ("0", "1"):
                raise ValueError(f"{row['id']}: {field} must be filled with 0 or 1")
    summary = {"answers": 20, "reviewer": "Chaymae (after manual completion)"}
    for field in fields:
        summary[field + "_rate"] = sum(int(row[field]) for row in rows) / len(rows)
    output = HERE / "review_20_summary.json"
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
