"""Validate Chaymae's 25 manually completed CSV rows and export test JSONL."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALLOWED_ROUTES = {"agglomeration", "hors_agglomeration", "autoroute", "zone_travaux", "intersection", "inconnu"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=HERE / "test_25_MANUAL_TO_FILL.csv")
    args = parser.parse_args()
    with args.input.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 25 or len({r["id"] for r in rows}) != 25:
        raise ValueError("Exactly 25 distinct manually written rows required")
    examples = []
    for row in rows:
        if row["verifie_par_chaymae"].strip().lower() != "oui":
            raise ValueError(f"{row['id']}: human verification must be 'oui'")
        for column in ("input_ecrit_par_chaymae", "situation_annotee", "type_de_route_annote", "question_annotee"):
            if not row[column].strip():
                raise ValueError(f"{row['id']}: missing {column}")
        route = row["type_de_route_annote"].strip()
        if route not in ALLOWED_ROUTES:
            raise ValueError(f"{row['id']}: invalid route type {route!r}")
        examples.append({
            "input": row["input_ecrit_par_chaymae"].strip(),
            "output": {
                "panneau": row["panneau_annote"].strip() or None,
                "situation": row["situation_annotee"].strip(),
                "type_de_route": route,
                "question": row["question_annotee"].strip(),
            },
        })
    if len({x["input"] for x in examples}) != 25:
        raise ValueError("Duplicate manually written messages")
    output = HERE / "test_chaymae_manual.jsonl"
    with output.open("w", encoding="utf-8") as file:
        for row in examples:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Validated and exported {len(examples)} examples to {output}")


if __name__ == "__main__":
    main()
