"""Apply the same F5 schema guard to few-shot and QLoRA predictions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from train_f5_qlora import example_scores, read_jsonl, summarize, write_jsonl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.nlp.f5_schema import canonicalize_json


ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "reports/f5_s6/full"


def main() -> None:
    results = {}
    for name in ("few_shot", "qlora"):
        rows = read_jsonl(HERE / f"{name}_predictions.jsonl")
        if len(rows) != 50:
            raise ValueError(f"Expected 50 {name} predictions")
        processed = []
        for row in rows:
            parsed = canonicalize_json(row["raw"], row["input"])
            processed.append({
                "index": row["index"],
                "input": row["input"],
                "expected": row["expected"],
                "raw": row["raw"],
                "parsed": parsed or {},
                "schema_valid": parsed is not None,
                "scores": example_scores(parsed, row["expected"]),
            })
        write_jsonl(HERE / f"{name}_pipeline_predictions.jsonl", processed)
        results[name] = summarize(processed)
        results[name]["raw_schema_valid_rate"] = sum(row["schema_valid"] for row in rows) / 50
        results[name]["raw_json_syntax_valid_rate"] = sum(_syntax_valid(row["raw"]) for row in rows) / 50
    results["slot_mean_f1_gain"] = results["qlora"]["slot_mean_f1"] - results["few_shot"]["slot_mean_f1"]
    results["evaluation_note"] = (
        "Same deterministic schema guard for both models. This guard was finalized after inspecting "
        "the raw outputs on this test set, so these guarded scores are exploratory."
    )
    (HERE / "pipeline_summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


def _syntax_valid(raw: str) -> bool:
    try:
        return isinstance(json.loads(raw), dict)
    except json.JSONDecodeError:
        return False


if __name__ == "__main__":
    main()
