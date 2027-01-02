"""Create an attributed assistant draft of the frozen 20-answer RAG review."""

from __future__ import annotations

import csv
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# Relevance is judged against the full question, not merely related keywords.
# Fidelity is 0 for answers containing broken or dangling source fragments.
JUDGMENTS = {
    "M01": (1, 0, "Idée pertinente, mais début et fin de phrase coupés."),
    "M02": (1, 0, "Conseils généraux pertinents, mais troisième extrait coupé."),
    "M03": (1, 0, "Explique le rôle des passages, mais un extrait commence au milieu d'un mot."),
    "M04": (0, 1, "Ne dit pas de regarder à gauche et à droite ni d'attendre le feu ou l'arrêt des véhicules."),
    "M05": (1, 0, "Habitudes partiellement traitées; deux extraits finissent au milieu d'une phrase."),
    "M06": (0, 0, "Évoque nuit et pluie sans donner les gestes essentiels; un extrait est coupé."),
    "M07": (1, 1, "Usage temporaire pour dépasser ou changer de direction correctement expliqué."),
    "M08": (1, 1, "Tension entre usagers documentée; risque d'accident peu développé."),
    "M09": (0, 0, "N'énumère pas panne, malaise, accident ni véhicules d'intervention; un extrait coupé."),
    "M10": (1, 1, "Interdiction de contourner les bouchons indiquée; justification peu précise."),
    "M11": (1, 1, "Buée expliquée; gouttes sur les rétroviseurs absentes."),
    "M12": (0, 0, "Réponse hors cible et plusieurs extraits coupés."),
    "M13": (1, 1, "Faible visibilité et obstacles soudains bien reliés au risque."),
    "M14": (0, 1, "Feux antibrouillard indiqués, mais distance de sécurité non traitée."),
    "M15": (0, 0, "Deux extraits commencent au milieu d'un mot; choc et énergie cinétique mal expliqués."),
    "M16": (1, 0, "Impression de toute-puissance pertinente; un extrait commence au milieu d'un mot."),
    "M17": (1, 1, "Prévention smartphone clairement reprise du document."),
    "M18": (1, 1, "Fatigue liée aux accidents sur autoroute; deux phrases hors sujet."),
    "M19": (1, 1, "Freinage plus long des camions répond à la question."),
    "M20": (0, 1, "Ne précise pas que les pleins phares éblouissent le conducteur en face."),
}


def main() -> None:
    with (HERE / "review_20_chaymae.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    chunks = [json.loads(line) for line in (ROOT / "data/rag_index/chunks.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == len(JUDGMENTS) == 20
    output = []
    verified_lines = 0
    for row in rows:
        lines = [line[2:].rsplit(" [", 1) for line in row["answer_fr"].splitlines() if line.startswith("- ")]
        assert len(lines) == 3, row["id"]
        citation_correct = True
        for prose, citation_with_bracket in lines:
            citation = citation_with_bracket.removesuffix("]")
            matching_chunks = [
                chunk for chunk in chunks
                if f"{chunk['title']}, {chunk['organization']}, {chunk['publication_date']}, {chunk['page_or_section']}" == citation
            ]
            citation_correct &= any(prose in chunk["text"] for chunk in matching_chunks)
            verified_lines += int(any(prose in chunk["text"] for chunk in matching_chunks))
        relevant, faithful, note = JUDGMENTS[row["id"]]
        output.append({
            "id": row["id"],
            "question": row["question"],
            "answer_fr": row["answer_fr"],
            "pertinente_assistant_0_1": relevant,
            "fidele_assistant_0_1": faithful,
            "citation_correcte_assistant_0_1": int(citation_correct),
            "note_assistant": note,
        })
    target = HERE / "review_20_assistant.csv"
    with target.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print(f"Relevance: {sum(row['pertinente_assistant_0_1'] for row in output)}/20")
    print(f"Fidelity including text integrity: {sum(row['fidele_assistant_0_1'] for row in output)}/20")
    print(f"Verbatim citation lines: {verified_lines}/60")
    print(target)


if __name__ == "__main__":
    main()
