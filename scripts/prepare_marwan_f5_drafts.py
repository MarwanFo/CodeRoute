"""Prepare 175 synthetic F5 train/validation drafts for Marwan's S5 work.

These are machine-assisted candidates, not human-reviewed data. The 25 test
messages required by the rubric must be written and annotated by a person.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import SELECTED_CLASSES  # noqa: E402

OUT_DIR = PROJECT_ROOT / "data" / "finetune" / "marwan_drafts"

# The route and question are deliberately fixed per sign so that annotation
# labels remain consistent. Situations vary, but need human review for realism.
SIGN_CASES = [
    (1, "agglomeration", "approche d'une limitation à 30 en ville", "quelle vitesse dois-je respecter"),
    (2, "agglomeration", "approche d'une limitation à 50 en ville", "quelle vitesse dois-je respecter"),
    (5, "hors_agglomeration", "approche d'une limitation à 80 sur route", "quelle vitesse dois-je respecter"),
    (9, "hors_agglomeration", "approche d'une interdiction de dépasser", "puis-je dépasser un véhicule"),
    (13, "intersection", "approche d'un cédez-le-passage", "à qui dois-je céder la priorité"),
    (14, "intersection", "approche d'un stop", "dois-je marquer un arrêt complet"),
    (17, "intersection", "approche d'une entrée en sens interdit", "puis-je emprunter cette voie"),
    (25, "zone_travaux", "traversée d'une zone de travaux", "comment adapter ma conduite"),
    (27, "agglomeration", "approche d'un panneau de danger piétons", "comment protéger les piétons"),
    (40, "intersection", "approche d'un sens giratoire obligatoire", "comment m'engager dans le giratoire"),
]

CONTEXTS = [
    "il pleut et la chaussée est humide",
    "il fait nuit et la visibilité baisse",
    "le brouillard réduit ma visibilité",
    "la circulation est dense",
    "un cycliste roule devant moi",
    "un piéton attend près de la chaussée",
    "un véhicule me suit de près",
    "je conduis pour la première fois sur ce trajet",
    "un camion se trouve devant moi",
    "la route est glissante après une averse",
    "je dois tourner à droite peu après",
    "je dois tourner à gauche peu après",
    "un véhicule devant moi ralentit soudainement",
    "la chaussée se rétrécit",
    "je suis pressé par le temps",
    "un autre conducteur arrive rapidement derrière moi",
    "les marquages au sol sont peu visibles",
    "je vois plusieurs véhicules dans la voie voisine",
    "la lumière du soleil m'éblouit",
    "je transporte des passagers",
]

TEMPLATES = [
    "{route_phrase}. Je vois le panneau « {sign} » ; {context}. {question_cap} ?",
    "{route_phrase}. Le panneau « {sign} » apparaît. {context_cap}. {question_cap} ?",
    "{route_phrase}. {context_cap}. J'arrive devant « {sign} ». {question_cap} ?",
    "{route_phrase}. Face au panneau « {sign} », {context}. {question_cap} ?",
]

ROUTE_PHRASES = {
    "agglomeration": "Je roule en ville",
    "hors_agglomeration": "Je roule hors agglomération",
    "intersection": "J'approche d'une intersection",
    "zone_travaux": "Je traverse une zone de travaux",
}


def make_example(sign_id: int, route: str, situation: str, question: str, context_idx: int) -> dict:
    sign = SELECTED_CLASSES[sign_id]["label_fr"]
    context = CONTEXTS[context_idx]
    wording = TEMPLATES[(sign_id + context_idx) % len(TEMPLATES)].format(
        sign=sign, context=context, context_cap=context[0].upper() + context[1:],
        route_phrase=ROUTE_PHRASES[route],
        question=question, question_cap=question[0].upper() + question[1:],
    )
    return {
        "input": wording,
        "output": {
            "panneau": sign,
            "situation": f"{situation} ; {context}",
            "type_de_route": route,
            "question": f"Quand {context}, {question} face au panneau {sign.lower()} ?",
        },
    }


def main() -> None:
    train, val, test_seeds = [], [], []
    for sign_pos, (sign_id, route, situation, question) in enumerate(SIGN_CASES):
        examples = [make_example(sign_id, route, situation, question, i) for i in range(20)]
        train.extend(examples[:15])
        val_count = 2 if sign_pos < 5 else 3
        val.extend(examples[15:15 + val_count])
        test_seeds.extend(
            {"panneau": SELECTED_CLASSES[sign_id]["label_fr"], "contexte_suggere": CONTEXTS[i]}
            for i in range(15 + val_count, 20)
        )

    assert (len(train), len(val), len(test_seeds)) == (150, 25, 25)
    assert len({row["input"] for row in train + val}) == 175
    allowed_routes = {"agglomeration", "hors_agglomeration", "autoroute", "zone_travaux", "intersection", "inconnu", None}
    assert all(set(row["output"]) == {"panneau", "situation", "type_de_route", "question"}
               and row["output"]["type_de_route"] in allowed_routes for row in train + val)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train_draft.jsonl", train), ("val_draft.jsonl", val), ("test_topic_seeds.jsonl", test_seeds)):
        with (OUT_DIR / name).open("w", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("Wrote 150 training drafts, 25 validation drafts, and 25 unannotated test topic seeds")


if __name__ == "__main__":
    main()
