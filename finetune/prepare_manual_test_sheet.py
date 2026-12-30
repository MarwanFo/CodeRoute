"""Prepare 25 empty human annotation rows from Chaymae's existing topic seeds.

Run from CodeRoute root:
    .venv/Scripts/python finetune/prepare_manual_test_sheet.py --project-root .
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--seeds", type=Path, help="Optional explicit test_topic_seeds.jsonl path")
    args = parser.parse_args()
    seeds_path = (args.seeds or args.project_root / "finetune" / "test_topic_seeds.jsonl").resolve()
    seeds = [json.loads(line) for line in seeds_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(seeds) != 25:
        raise ValueError("Exactly 25 test topic seeds required")
    out = HERE / "test_25_MANUAL_TO_FILL.csv"
    with out.open("w", encoding="utf-8", newline="") as file:
        fields = ["id", "theme", "contexte_suggere", "input_ecrit_par_chaymae", "panneau_annote",
                  "situation_annotee", "type_de_route_annote", "question_annotee", "verifie_par_chaymae"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for index, seed in enumerate(seeds, start=1):
            writer.writerow({
                "id": f"C_TEST_{index:02d}",
                "theme": seed["theme"] or "sans panneau",
                "contexte_suggere": seed["contexte_a_ecrire_et_annoter_manuellement"],
            })
    print(f"Created {len(seeds)} blank manual test rows: {out}")


if __name__ == "__main__":
    main()
