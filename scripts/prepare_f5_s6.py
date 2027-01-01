"""Assemble the 400-example F5 dataset for Marwan's S6 QLoRA experiment."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/finetune/s6"
ROUTES = {"agglomeration", "hors_agglomeration", "autoroute", "zone_travaux", "intersection", "inconnu"}

# AI-assisted test examples written separately from the existing train/val drafts.
# Tuple: input, panneau, situation, type_de_route, question.
MARWAN_TEST = [
    ("Devant une école, je remarque un panneau 30 alors qu'un vélo roule très près du trottoir. Que dois-je faire ?", "Limitation à 30 km/h", "école avec cycliste près du trottoir", "agglomeration", "Comment adapter sa vitesse après un panneau 30 près d'une école et d'un cycliste ?"),
    ("Le soleil me gêne dans une rue limitée à 30 km/h. Est-ce que je peux garder cette vitesse malgré la mauvaise visibilité ?", "Limitation à 30 km/h", "éblouissement solaire dans une rue limitée à 30", "agglomeration", "Comment adapter sa vitesse si le soleil gêne la visibilité dans une zone limitée à 30 km/h ?"),
    ("Une ambulance arrive derrière moi sur une avenue où un panneau 50 vient d'apparaître. Quelle conduite adopter ?", "Limitation à 50 km/h", "ambulance derrière le véhicule sur une avenue limitée à 50", "agglomeration", "Comment réagir à une ambulance sur une avenue limitée à 50 km/h ?"),
    ("Je passe le panneau de limitation à 50 km/h et un bus s'arrête brusquement devant moi. Dois-je ralentir davantage ?", "Limitation à 50 km/h", "bus qui s'arrête après une limitation à 50", "agglomeration", "Faut-il ralentir sous la limite de 50 km/h lorsqu'un bus s'arrête devant soi ?"),
    ("Sur une route nationale, je vois 80 km/h puis de la brume recouvre la chaussée. Quelle allure choisir ?", "Limitation à 80 km/h", "brume sur route nationale limitée à 80", "hors_agglomeration", "Comment adapter sa vitesse sous la brume après un panneau 80 km/h ?"),
    ("Il y a un panneau 80 sur la route de campagne, mais de fortes rafales déportent ma voiture. Comment rouler ?", "Limitation à 80 km/h", "rafales sur route de campagne limitée à 80", "hors_agglomeration", "Comment adapter sa vitesse après un panneau 80 en présence de fortes rafales ?"),
    ("À minuit, l'intersection est vide mais le panneau STOP est bien visible. Dois-je m'arrêter complètement ?", "Stop", "intersection vide de nuit avec STOP", "intersection", "L'arrêt complet reste-t-il obligatoire à un STOP lorsque la route est vide ?"),
    ("Un camion masque presque le STOP au bout de ma rue. Je l'aperçois à la dernière seconde : quelle réaction adopter ?", "Stop", "STOP masqué par un camion", "intersection", "Comment réagir à un STOP découvert tardivement derrière un camion ?"),
    ("J'arrive à un cédez le passage et un motocycliste circule sur la voie que je veux rejoindre. Qui passe en premier ?", "Cédez le passage", "motocycliste sur la voie prioritaire", "intersection", "Quelle priorité appliquer devant un cédez le passage avec un motocycliste sur la voie principale ?"),
    ("Une ligne de cédez le passage est peinte devant moi et le trafic arrive de gauche. Puis-je entrer sans attendre ?", "Cédez le passage", "trafic arrivant de gauche au cédez le passage", "intersection", "Dois-je laisser passer les véhicules qui arrivent à un cédez le passage ?"),
    ("Je livre un colis et la seule rue indiquée par mon GPS porte sens interdit. Ai-je le droit d'y entrer ?", "Sens interdit", "livraison proposée par GPS dans une rue en sens interdit", "intersection", "Une livraison autorise-t-elle l'entrée dans une rue en sens interdit ?"),
    ("Une pancarte sens interdit est à l'entrée d'une ruelle. Je ne vois aucune voiture : puis-je avancer quelques mètres ?", "Sens interdit", "entrée dans une ruelle en sens interdit apparemment vide", "intersection", "Peut-on entrer brièvement dans une ruelle signalée en sens interdit ?"),
    ("Le panneau travaux annonce une chaussée rétrécie et des cônes déplacent la circulation vers la gauche. Que faire ?", "Travaux", "chaussée rétrécie avec cônes de chantier", "zone_travaux", "Comment adapter sa conduite à une chaussée rétrécie par des travaux ?"),
    ("Près d'un chantier, des ouvriers traversent derrière une barrière et je vois travaux. Quelle vigilance adopter ?", "Travaux", "ouvriers proches de la chaussée dans une zone de chantier", "zone_travaux", "Quelle vigilance adopter près d'ouvriers après un panneau travaux ?"),
    ("Un tracteur roule lentement devant moi, mais le panneau dépassement interdit vient d'apparaître. Puis-je le doubler ?", "Dépassement interdit", "tracteur lent après une interdiction de dépasser", "hors_agglomeration", "Peut-on doubler un tracteur lent après un panneau dépassement interdit ?"),
    ("Sur une route sombre, je reconnais dépassement interdit avant un virage. Est-ce que l'absence de trafic change la règle ?", "Dépassement interdit", "virage sombre sans trafic visible sous interdiction de dépasser", "hors_agglomeration", "L'absence de trafic permet-elle de dépasser malgré le panneau d'interdiction ?"),
    ("Le panneau danger piétons est placé avant un arrêt de tram où plusieurs personnes attendent. Comment anticiper ?", "Piétons (danger)", "piétons près d'un arrêt de tram", "agglomeration", "Quelle vigilance adopter après un panneau de danger piétons près d'un arrêt de tram ?"),
    ("Je vois le triangle annonçant des piétons près d'un marché bondé. Dois-je changer ma manière de conduire ?", "Piétons (danger)", "marché bondé après panneau de danger piétons", "agglomeration", "Comment adapter sa conduite en présence de piétons près d'un marché ?"),
    ("Un panneau sens giratoire obligatoire précède un anneau très fréquenté. Comment m'y engager sans gêner les autres ?", "Sens giratoire obligatoire", "entrée d'un giratoire très fréquenté", "intersection", "Comment entrer dans un giratoire fréquenté après le panneau d'obligation ?"),
    ("Dans le giratoire obligatoire, ma sortie est la deuxième. Quand annoncer mon intention de quitter l'anneau ?", "Sens giratoire obligatoire", "préparation de la deuxième sortie du giratoire", "intersection", "Quand signaler sa sortie d'un giratoire obligatoire ?"),
    ("Ma voiture tombe en panne sur l'autoroute sans panneau à proximité. Où dois-je chercher une zone d'arrêt ?", None, "panne sur autoroute sans panneau visible", "autoroute", "Où s'arrêter lors d'une panne sur autoroute ?"),
    ("Deux voitures arrivent en même temps à une intersection sans feu ni panneau. Quelle priorité faut-il vérifier ?", None, "intersection non signalée avec arrivées simultanées", "intersection", "Comment déterminer la priorité à une intersection sans signalisation ?"),
    ("Je distingue une limitation à 40 km/h, mais je ne la trouve pas parmi les panneaux reconnus par CodeRoute. Que faire ?", "Limitation à 40 km/h", "panneau 40 hors des dix classes prises en charge", "inconnu", "L'application reconnaît-elle une limitation à 40 km/h ?"),
    ("Un panneau triangulaire est si usé que son pictogramme est illisible. Je ne connais pas cette route : peux-tu l'identifier ?", None, "panneau de danger illisible sur route inconnue", "inconnu", "Comment interpréter un panneau triangulaire dont le pictogramme est illisible ?"),
    ("Le panneau 80 km/h est clair, mais je ne sais pas si cette voie est une autoroute ou une route nationale. Quelle limite suivre ?", "Limitation à 80 km/h", "type de route incertain après limitation à 80", "inconnu", "Quelle vitesse suivre après un panneau 80 si le type de route est incertain ?"),
]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def normalized(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(char for char in text if not unicodedata.combining(char))
    return re.sub(r"\s+", " ", text).strip()


def check_rows(rows: list[dict], split: str) -> None:
    for index, row in enumerate(rows, 1):
        if set(row) != {"input", "output"} or not isinstance(row["input"], str) or not row["input"].strip():
            raise ValueError(f"{split} row {index}: invalid input")
        answer = row["output"]
        if set(answer) != {"panneau", "situation", "type_de_route", "question"}:
            raise ValueError(f"{split} row {index}: invalid output keys")
        if answer["panneau"] is not None and not isinstance(answer["panneau"], str):
            raise ValueError(f"{split} row {index}: invalid sign")
        if answer["type_de_route"] not in ROUTES or not answer["situation"].strip() or not answer["question"].strip():
            raise ValueError(f"{split} row {index}: invalid annotations")


def main() -> None:
    if len(MARWAN_TEST) != 25:
        raise ValueError("Marwan test must contain 25 examples")
    marwan_test = [
        {"input": input_text, "output": {"panneau": sign, "situation": situation, "type_de_route": route, "question": question}}
        for input_text, sign, situation, route, question in MARWAN_TEST
    ]
    splits = {
        "train": read_jsonl(ROOT / "data/finetune/marwan_drafts/train_draft.jsonl") + read_jsonl(ROOT / "finetune/train_draft.jsonl"),
        "val": read_jsonl(ROOT / "data/finetune/marwan_drafts/val_draft.jsonl") + read_jsonl(ROOT / "finetune/val_draft.jsonl"),
        "test": marwan_test + read_jsonl(OUT / "chaymae_test_25_ai_assisted.jsonl"),
    }
    expected = {"train": 300, "val": 50, "test": 50}
    all_inputs: dict[str, str] = {}
    for name, rows in splits.items():
        if len(rows) != expected[name]:
            raise ValueError(f"{name}: expected {expected[name]}, got {len(rows)}")
        check_rows(rows, name)
        for row in rows:
            key = normalized(row["input"])
            if key in all_inputs:
                raise ValueError(f"Duplicate input in {name} and {all_inputs[key]}: {row['input']}")
            all_inputs[key] = name
        write_jsonl(OUT / f"{name}.jsonl", rows)
    write_jsonl(ROOT / "data/finetune/marwan_drafts/test_25_ai_assisted.jsonl", marwan_test)
    summary = {
        "source": "AI-assisted S5 drafts plus 25 new AI-assisted Marwan test cases",
        "train": 300,
        "val": 50,
        "test": 50,
        "exact_duplicate_inputs": 0,
        "route_counts": {name: dict(Counter(row["output"]["type_de_route"] for row in rows)) for name, rows in splits.items()},
        "sign_counts": {name: dict(Counter(str(row["output"]["panneau"]) for row in rows)) for name, rows in splits.items()},
    }
    (OUT / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
