"""Summarize the independent AI-assisted S5 review and validate its 25 F5 tests."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ROUTES = {"agglomeration", "hors_agglomeration", "autoroute", "zone_travaux", "intersection", "inconnu"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    prompt_rows = read_csv(ROOT / "prompts/review_90_assistant.csv")
    rag_rows = read_csv(ROOT / "relecture/review_20_assistant.csv")
    test_rows = [json.loads(line) for line in (ROOT / "finetune/test_25_assistant_draft.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(prompt_rows) == 90 and len({(r["id"], r["strategy"]) for r in prompt_rows}) == 90
    assert len(rag_rows) == 20 and len({r["id"] for r in rag_rows}) == 20
    assert len(test_rows) == 25 and len({r["input"] for r in test_rows}) == 25

    prompts = defaultdict(list)
    for row in prompt_rows:
        assert row["fidele_assistant_0_1"] in {"0", "1"}
        assert row["pertinent_assistant_0_1"] in {"0", "1"}
        prompts[row["strategy"]].append(row)
    prompt_summary = {}
    for strategy, rows in sorted(prompts.items()):
        assert len(rows) == 30
        covered = [row for row in rows if row["expected_chunk_id"]]
        out_of_corpus = [row for row in rows if not row["expected_chunk_id"]]
        assert len(covered) == 24 and len(out_of_corpus) == 6
        prompt_summary[strategy] = {
            "covered_questions": 24,
            "fidele_covered": sum(int(row["fidele_assistant_0_1"]) for row in covered),
            "pertinent_covered": sum(int(row["pertinent_assistant_0_1"]) for row in covered),
            "appropriate_refusals_out_of_corpus": sum(int(row["fidele_assistant_0_1"]) for row in out_of_corpus),
        }

    for row in rag_rows:
        for field in ("pertinente_assistant_0_1", "fidele_assistant_0_1", "citation_correcte_assistant_0_1"):
            assert row[field] in {"0", "1"}
    rag_summary = {
        "answers": 20,
        "pertinent": sum(int(row["pertinente_assistant_0_1"]) for row in rag_rows),
        "fidele_with_intact_text": sum(int(row["fidele_assistant_0_1"]) for row in rag_rows),
        "citations_verified": sum(int(row["citation_correcte_assistant_0_1"]) for row in rag_rows),
    }

    for row in test_rows:
        assert set(row) == {"input", "output"} and row["input"].strip()
        answer = row["output"]
        assert set(answer) == {"panneau", "situation", "type_de_route", "question"}
        assert answer["panneau"] is None or isinstance(answer["panneau"], str)
        assert answer["situation"].strip() and answer["question"].strip()
        assert answer["type_de_route"] in ROUTES

    summary = {
        "reviewer": "AI-assisted independent review",
        "prompt_review": prompt_summary,
        "rag_20_review": rag_summary,
        "f5_test_examples": {"count": len(test_rows), "source": "finetune/test_25_assistant_draft.jsonl", "schema_valid": True},
    }
    target = ROOT / "reports/rag_eval/s5_ai_review_summary.json"
    target.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
