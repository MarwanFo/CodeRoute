"""Create a prompt review sheet without losing existing human ratings."""

from __future__ import annotations

import csv
from pathlib import Path


FIELDNAMES = [
    "id", "strategy", "question", "answer", "expected_chunk_id",
    "retrieved_chunk_ids", "cited_doc_ids", "fidele_0_1", "pertinent_0_1", "note_chaymae",
]
REVIEW_FIELDS = ("fidele_0_1", "pertinent_0_1", "note_chaymae")


def write_review_sheet(rows: list[dict], path: Path) -> bool:
    """Write generated rows, or retain a compatible sheet with human annotations.

    Returns False if a previously scored sheet was retained. Raises when those
    ratings refer to different generated answers, so they cannot be misread as
    evaluations of a new run.
    """
    generated = [
        {key: " | ".join(row[key]) if isinstance(row.get(key), list) else row.get(key, "")
         for key in FIELDNAMES}
        for row in rows
    ]
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as file:
            existing = list(csv.DictReader(file))
        if any(any(row.get(field, "").strip() for field in REVIEW_FIELDS) for row in existing):
            before = {(row["id"], row["strategy"]): row for row in existing}
            after = {(row["id"], row["strategy"]): row for row in generated}
            if len(before) != len(existing) or before.keys() != after.keys() or any(
                any(before[key].get(field, "") != after[key].get(field, "") for field in FIELDNAMES[:-3])
                for key in before
            ):
                raise ValueError(
                    f"{path} has human ratings for different answers. Save a separate review sheet for the new run."
                )
            return False

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(generated)
    return True
