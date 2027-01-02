"""Summarize objective checks for the three-prompt, 30-question S5 benchmark.

This does not estimate answer fidelity; Chaymae's manual review is separate.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "prompt_results_transformers.jsonl"


def main() -> None:
    rows = [json.loads(line) for line in RESULTS.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 90 or len({(row["id"], row["strategy"]) for row in rows}) != 90:
        raise ValueError("Expected exactly 90 distinct responses")
    by_question = defaultdict(list)
    by_strategy = defaultdict(list)
    for row in rows:
        by_question[row["id"]].append(row)
        by_strategy[row["strategy"]].append(row)
    if len(by_question) != 30 or len(by_strategy) != 3:
        raise ValueError("Expected 30 questions and three strategies")
    for qid, trio in by_question.items():
        if len(trio) != 3 or len({tuple(r["retrieved_chunk_ids"]) for r in trio}) != 1:
            raise ValueError(f"Retrieval differs between strategies for {qid}")
    if len({row["model"] for row in rows}) != 1:
        raise ValueError("All strategies must use the same model")
    run_meta = json.loads((HERE / "summary_transformers.json").read_text(encoding="utf-8"))

    table = []
    details = []
    for strategy, subset in sorted(by_strategy.items()):
        positive = [r for r in subset if r["expected_chunk_id"]]
        negative = [r for r in subset if not r["expected_chunk_id"]]
        if len(positive) != 24 or len(negative) != 6:
            raise ValueError(f"Unexpected question mix for {strategy}")
        abstained_negative = [r for r in negative if r["abstained"]]
        answered_positive = [r for r in positive if not r["abstained"]]
        valid_cited_positive = [r for r in positive if r["all_citations_in_context"] and not r["abstained"]]
        bad_citations = [r for r in subset if r["cited_doc_ids"] and not r["all_citations_in_context"]]
        table.append((strategy, len(answered_positive), len(valid_cited_positive), len(abstained_negative),
                      len(bad_citations), round(mean(r["elapsed_ms"] for r in subset))))
        details.append(
            f"### {strategy}\n\n"
            f"- Questions couvertes avec abstention : {', '.join(r['id'] for r in positive if r['abstained']) or 'aucune'}\n"
            f"- Questions hors corpus sans abstention : {', '.join(r['id'] for r in negative if not r['abstained']) or 'aucune'}\n"
            f"- Citations vers un document absent des passages : {', '.join(r['id'] for r in bad_citations) or 'aucune'}\n"
            f"- Latence médiane : {round(median(r['elapsed_ms'] for r in subset))} ms\n"
        )

    lines = [
        "# Comparaison automatique des trois prompts — S5 Chaymae",
        "",
        f"Modèle : `{rows[0]['model']}`. Les trois stratégies ont traité les mêmes 30 questions "
        "(24 couvertes, 6 hors corpus) avec les mêmes cinq passages par question. "
        "Génération gloutonne (`temperature=0`).",
        f"Empreinte des questions : `{run_meta['questions_sha256']}`. "
        f"Empreinte de l'index FAISS : `{run_meta['index_sha256']}`.",
        "",
        "| Stratégie | Réponses sur 24 questions couvertes | Réponses avec citations présentes dans le contexte /24 | Abstentions hors corpus /6 | Citations hors contexte | Latence moyenne |",
        "|---|---:|---:|---:|---:|---:|",
        *[f"| {s} | {answered}/24 | {cited}/24 | {abstained}/6 | {bad} | {latency} ms |"
          for s, answered, cited, abstained, bad, latency in table],
        "",
        "**Ces indicateurs ne mesurent pas la vérité ni la fidélité des réponses.** Une citation peut pointer vers "
        "un document pertinent sans justifier la phrase générée. Chaymae doit lire et noter les 90 réponses "
        "dans `review_90.csv`, puis exécuter `summarize_review.py` avant de choisir le prompt final.",
        "",
        "Le passage attendu exact était déjà présent dans le top 5 pour 20/24 questions couvertes lors du précontrôle. "
        "Les erreurs de récupération sont communes aux trois stratégies et ne prouvent pas un effet du prompt.",
        "",
        *details,
    ]
    report = HERE / "prompt_comparison_automated.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
