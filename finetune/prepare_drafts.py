"""Create Chaymae's 150 train + 25 validation F5 drafts and 25 test ideas.

The generated messages need human rewriting/review. The test examples required
by the project must be written and annotated manually; this script does not
claim to create them.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

# (sign name, explicit road setting, type_de_route, situation, core question)
SIGNS = [
    ("Limitation à 30 km/h", "Je roule en ville", "agglomeration", "approche d'une limite à 30", "quelle vitesse dois-je respecter"),
    ("Limitation à 50 km/h", "Je roule en ville", "agglomeration", "approche d'une limite à 50", "quelle vitesse dois-je respecter"),
    ("Limitation à 80 km/h", "Je roule hors agglomération", "hors_agglomeration", "approche d'une limite à 80", "quelle vitesse dois-je respecter"),
    ("Dépassement interdit", "Je roule hors agglomération", "hors_agglomeration", "approche d'une interdiction de dépasser", "puis-je dépasser maintenant"),
    ("Cédez le passage", "J'arrive à une intersection", "intersection", "approche d'un cédez-le-passage", "à qui dois-je laisser la priorité"),
    ("Stop", "J'arrive à une intersection", "intersection", "approche d'un stop", "dois-je m'arrêter complètement"),
    ("Sens interdit", "J'arrive à une intersection", "intersection", "entrée d'une voie en sens interdit", "puis-je entrer dans cette rue"),
    ("Travaux", "Je traverse une zone de travaux", "zone_travaux", "approche d'un chantier signalé", "comment adapter ma conduite"),
    ("Piétons (danger)", "Je roule en ville", "agglomeration", "approche d'un danger piétons", "comment anticiper les piétons"),
    ("Sens giratoire obligatoire", "J'arrive à une intersection", "intersection", "approche d'un giratoire", "comment m'engager dans le giratoire"),
]

CONTEXTS = [
    "un bus s'arrête devant moi",
    "une voiture arrive de la droite",
    "un vélo circule à proximité",
    "la chaussée est humide",
    "il fait sombre",
    "je suis derrière un poids lourd",
    "une personne attend au bord de la route",
    "le trafic ralentit brusquement",
    "je dois bientôt changer de direction",
    "les marquages sont difficiles à voir",
    "je roule avec un conducteur débutant",
    "un scooter me suit de près",
    "un véhicule est garé près du panneau",
    "une ambulance arrive derrière moi",
    "la circulation est très dense",
]

TEMPLATES = [
    "{road}. J'aperçois le panneau « {sign} » et {context}. {question_cap} ?",
    "{road}. {context_cap}. Il y a le panneau « {sign} ». {question_cap} ?",
    "{road}. Devant le panneau « {sign} », {context}. {question_cap} ?",
    "{road}. Je remarque « {sign} » ; {context}. {question_cap} ?",
    "{road}. {context_cap}. Le panneau « {sign} » apparaît ; {question} ?",
]

NO_SIGN_ROUTES = [
    ("Je roule en ville", "agglomeration"),
    ("Je roule hors agglomération", "hors_agglomeration"),
    ("Je suis sur l'autoroute", "autoroute"),
    ("Je traverse une zone de travaux", "zone_travaux"),
    ("J'arrive à une intersection", "intersection"),
]
NO_SIGN_SCENES = [
    "la voiture devant moi freine brusquement",
    "la visibilité est mauvaise à cause de la pluie",
    "un cycliste roule près de ma voie",
    "je cherche une place pour m'arrêter",
    "un autre conducteur me fait signe de passer",
]


def sign_example(sign_data: tuple, context_index: int, sign_index: int) -> dict:
    sign, road, route_type, situation, question = sign_data
    context = CONTEXTS[context_index]
    message = TEMPLATES[(sign_index + context_index) % len(TEMPLATES)].format(
        road=road, sign=sign, context=context, context_cap=context[0].upper() + context[1:],
        question=question, question_cap=question[0].upper() + question[1:],
    )
    return {
        "input": message,
        "output": {
            "panneau": sign,
            "situation": f"{situation} ; {context}",
            "type_de_route": route_type,
            "question": f"Quand {context}, {question} face au panneau {sign.lower()} ?",
        },
    }


def no_sign_example(route_index: int, scene_index: int) -> dict:
    road, route_type = NO_SIGN_ROUTES[route_index]
    scene = NO_SIGN_SCENES[scene_index]
    return {
        "input": f"{road}. Aucun panneau n'est visible ; {scene}. Que dois-je faire ?",
        "output": {
            "panneau": None,
            "situation": scene,
            "type_de_route": route_type,
            "question": f"Quelle conduite adopter si {scene} ?",
        },
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    train, val = [], []
    for sign_index, sign in enumerate(SIGNS):
        examples = [sign_example(sign, i, sign_index) for i in range(15)]
        train.extend(examples[:13])
        val.extend(examples[13:])
    no_sign = [no_sign_example(i, j) for i in range(5) for j in range(5)]
    train.extend(no_sign[:20])
    val.extend(no_sign[20:])

    test_ideas = [
        {"theme": sign[0], "contexte_a_ecrire_et_annoter_manuellement": CONTEXTS[(i + 3) % len(CONTEXTS)]}
        for i, sign in enumerate(SIGNS)
    ] + [
        {"theme": None if i % 3 == 0 else SIGNS[i % len(SIGNS)][0],
         "contexte_a_ecrire_et_annoter_manuellement": CONTEXTS[(i + 8) % len(CONTEXTS)]}
        for i in range(15)
    ]

    assert (len(train), len(val), len(test_ideas)) == (150, 25, 25)
    assert len({row["input"] for row in train + val}) == 175
    allowed = {"agglomeration", "hors_agglomeration", "autoroute", "zone_travaux", "intersection", "inconnu", None}
    assert all(set(row) == {"input", "output"} and set(row["output"]) == {"panneau", "situation", "type_de_route", "question"}
               and row["output"]["type_de_route"] in allowed for row in train + val)
    write_jsonl(HERE / "train_draft.jsonl", train)
    write_jsonl(HERE / "val_draft.jsonl", val)
    write_jsonl(HERE / "test_topic_seeds.jsonl", test_ideas)
    print("150 training drafts, 25 validation drafts, 25 unannotated test ideas")


if __name__ == "__main__":
    main()
