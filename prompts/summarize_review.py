"""Summarize Chaymae's completed 90-row manual prompt review."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REVIEW = HERE / "review_90.csv"


def main() -> None:
    if not REVIEW.exists():
        raise SystemExit("Run compare_prompts.py first to create review_90.csv")
    with REVIEW.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 90 or len({(r["id"], r["strategy"]) for r in rows}) != 90:
        raise ValueError("Expected exactly 90 distinct question/strategy pairs")
    for row in rows:
        for key in ("fidele_0_1", "pertinent_0_1"):
            if row[key] not in ("0", "1"):
                raise ValueError(f"Missing manual {key} for {row['id']} / {row['strategy']}")
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["strategy"]].append(row)
    summary = {}
    for strategy, subset in sorted(groups.items()):
        summary[strategy] = {
            "questions": len(subset),
            "fidelity_rate": sum(int(r["fidele_0_1"]) for r in subset) / len(subset),
            "relevance_rate": sum(int(r["pertinent_0_1"]) for r in subset) / len(subset),
            "notes": sum(bool(r["note_chaymae"].strip()) for r in subset),
        }
    (HERE / "manual_review_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
