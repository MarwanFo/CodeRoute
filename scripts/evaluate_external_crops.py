"""Compare full-scene and manually cropped external sign classification.

The ROI manifest is a visual annotation of the target sign in each image, not
an automatic detector. Neither the annotations nor these test images are used
to train a model or calibrate confidence thresholds.

Run: python scripts/evaluate_external_crops.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_external_and_doubt import load_external_50
from src.config import SELECTED_CLASSES
from src.vision.explainability import predict_with_doubt
from src.vision.inference import SignClassifier

ROI_CSV = ROOT / "data" / "external_rois.csv"
CALIBRATION_JSON = ROOT / "reports" / "doubt_calibration.json"
OUTPUT_JSON = ROOT / "reports" / "external_crop_comparison.json"
OUTPUT_MD = ROOT / "reports" / "external_crop_comparison.md"


def load_verified_rois(items: list[dict], manifest_path: Path = ROI_CSV) -> dict[str, tuple[int, int, int, int]]:
    """Require exactly one valid, image-bound annotation for every test photo."""
    with manifest_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_path = {row["rel_path"]: row for row in rows}
    expected = {item["rel_path"] for item in items}
    if len(rows) != len(by_path) or set(by_path) != expected:
        raise ValueError("ROI manifest must contain each external image exactly once")

    rois: dict[str, tuple[int, int, int, int]] = {}
    for item in items:
        row = by_path[item["rel_path"]]
        path = item["abs_path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["image_sha256"]:
            raise ValueError(f"Image changed since ROI annotation: {item['rel_path']}")
        with Image.open(path) as image:
            width, height = image.size
        if (width, height) != (int(row["image_width"]), int(row["image_height"])):
            raise ValueError(f"Image dimensions changed: {item['rel_path']}")
        if int(row["gtsrb_id"]) != item["gtsrb_id"] or row["owner"] != item["owner"]:
            raise ValueError(f"ROI metadata disagrees with source inventory: {item['rel_path']}")
        box = tuple(int(row[key]) for key in ("roi_x1", "roi_y1", "roi_x2", "roi_y2"))
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Invalid ROI coordinates: {item['rel_path']}")
        rois[item["rel_path"]] = box
    return rois


def _scores(records: list[dict], prefix: str) -> dict:
    true = [record["label_idx"] for record in records]
    pred = [record[prefix + "_label_idx"] for record in records]
    return {
        "samples": len(records),
        "top1_accuracy": round(float(np.mean(np.equal(true, pred))), 4),
        "top3_accuracy": round(sum(record[prefix + "_top3"] for record in records) / len(records), 4),
        "macro_f1": round(float(f1_score(true, pred, average="macro", zero_division=0)), 4),
        "flagged_doubt": sum(record[prefix + "_doubt"] for record in records),
    }


def evaluate_model(
    model_type: str,
    items: list[dict],
    rois: dict[str, tuple[int, int, int, int]],
    checkpoint_path: Path | None = None,
) -> dict:
    classifier = SignClassifier(model_type=model_type, checkpoint_path=checkpoint_path)
    records: list[dict] = []
    for item in items:
        with Image.open(item["abs_path"]) as source:
            image = source.convert("RGB")
        crop = image.crop(rois[item["rel_path"]])
        record = {
            "rel_path": item["rel_path"],
            "owner": item["owner"],
            "origin": "Morocco" if any(word in item["location"].casefold() for word in ("morocco", "maroc")) else "fallback",
            "gtsrb_id": item["gtsrb_id"],
            "label_idx": item["label_idx"],
            "expected": SELECTED_CLASSES[item["gtsrb_id"]]["label_fr"],
            "roi": list(rois[item["rel_path"]]),
            "crop_width": crop.width,
            "crop_height": crop.height,
        }
        for name, candidate in (("raw", image), ("crop", crop)):
            predictions, doubt = predict_with_doubt(classifier, candidate, k=3, calibration_path=CALIBRATION_JSON)
            record[name + "_label_idx"] = predictions[0].label_idx
            record[name + "_prediction"] = predictions[0].label_fr
            record[name + "_score"] = round(predictions[0].score, 4)
            record[name + "_top3"] = any(pred.label_idx == item["label_idx"] for pred in predictions)
            record[name + "_doubt"] = doubt.is_doubt
        records.append(record)

    raw = _scores(records, "raw")
    cropped = _scores(records, "crop")
    by_class = {}
    for class_id in sorted({item["gtsrb_id"] for item in items}):
        subset = [record for record in records if record["gtsrb_id"] == class_id]
        by_class[str(class_id)] = {
            "label": SELECTED_CLASSES[class_id]["label_fr"],
            "raw_correct": sum(record["raw_label_idx"] == record["label_idx"] for record in subset),
            "crop_correct": sum(record["crop_label_idx"] == record["label_idx"] for record in subset),
            "samples": len(subset),
        }
    by_owner = {
        owner: {"raw": _scores([r for r in records if r["owner"] == owner], "raw"),
                "crop": _scores([r for r in records if r["owner"] == owner], "crop")}
        for owner in ("Marwan", "Chaymae")
    }
    by_origin = {
        origin: {"raw": _scores([r for r in records if r["origin"] == origin], "raw"),
                 "crop": _scores([r for r in records if r["origin"] == origin], "crop")}
        for origin in ("Morocco", "fallback")
    }
    transitions = Counter(
        (record["raw_label_idx"] == record["label_idx"], record["crop_label_idx"] == record["label_idx"])
        for record in records
    )
    return {
        "model_type": model_type,
        "raw": raw,
        "crop": cropped,
        "crop_errors_without_doubt": sum(
            record["crop_label_idx"] != record["label_idx"] and not record["crop_doubt"]
            for record in records
        ),
        "raw_wrong_crop_correct": transitions[(False, True)],
        "raw_correct_crop_wrong": transitions[(True, False)],
        "by_owner": by_owner,
        "by_origin": by_origin,
        "by_class": by_class,
        "details": records,
    }


def make_markdown(results: dict[str, dict]) -> str:
    lines = [
        "# Évaluation externe appariée : scène entière et panneau recadré",
        "",
        "Les mêmes 50 images et les mêmes poids sont évalués deux fois. Les cadres de `data/external_rois.csv` ont été annotés visuellement, avant l'inférence ; ils simulent le recadrage manuel demandé dans l'application. Ce protocole ne mesure pas une détection automatique de panneau.",
        "",
        "| Modèle | Top-1 brut | Top-1 recadré | Top-3 brut | Top-3 recadré | F1 macro brut | F1 macro recadré | Doutes brut / recadré |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, label in (("resnet18", "ResNet18"), ("cnn_scratch", "CNN from scratch")):
        result = results[name]
        raw, crop = result["raw"], result["crop"]
        lines.append(
            f"| {label} | {raw['top1_accuracy']:.1%} | {crop['top1_accuracy']:.1%} | "
            f"{raw['top3_accuracy']:.1%} | {crop['top3_accuracy']:.1%} | "
            f"{raw['macro_f1']:.4f} | {crop['macro_f1']:.4f} | "
            f"{raw['flagged_doubt']} / {crop['flagged_doubt']} |"
        )
    lines.extend(["", "## Résultat par classe (correctes / 5)", "", "| Classe | ResNet18 brut → recadré | CNN brut → recadré |", "|---|---:|---:|"])
    for class_id, row in results["resnet18"]["by_class"].items():
        other = results["cnn_scratch"]["by_class"][class_id]
        lines.append(f"| {row['label']} | {row['raw_correct']} → {row['crop_correct']} | {other['raw_correct']} → {other['crop_correct']} |")
    lines.extend(["", "## Sous-groupes", "", "| Groupe | Images | ResNet18 brut → recadré | CNN brut → recadré |", "|---|---:|---:|---:|"])
    groups = [("Marwan", "by_owner", "Marwan"), ("Chaymae", "by_owner", "Chaymae"),
              ("Photos marocaines documentées", "by_origin", "Morocco"), ("Photos de remplacement", "by_origin", "fallback")]
    for label, section, key in groups:
        res = results["resnet18"][section][key]
        cnn = results["cnn_scratch"][section][key]
        lines.append(f"| {label} | {res['raw']['samples']} | {res['raw']['top1_accuracy']:.1%} → {res['crop']['top1_accuracy']:.1%} | {cnn['raw']['top1_accuracy']:.1%} → {cnn['crop']['top1_accuracy']:.1%} |")
    lines.extend([
        "",
        "## Limites du protocole",
        "",
        "- Les 50 images mêlent photos prises au Maroc et photos étrangères sous licence libre ; elles ne constituent pas un test de 50 panneaux marocains.",
        "- L'annotation utilise la connaissance de la position du panneau. Aucune image de test n'a servi à entraîner les modèles ou à régler le seuil de doute.",
        "- Un recadrage peut améliorer la classification sans garantir que le score de confiance soit calibré sur des scènes réelles.",
        f"- Après recadrage, ResNet18 garde {results['resnet18']['crop_errors_without_doubt']} erreur(s) non signalée(s) par F4 ; le CNN en garde {results['cnn_scratch']['crop_errors_without_doubt']}. Le CNN échoue sur les 5 panneaux « Piétons (danger) » de ce jeu externe.",
        "- Les images et le manifeste ROI doivent être revus si les sources sont remplacées ; le script bloque une image dont le SHA-256 ou les dimensions ont changé.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    items = load_external_50()
    rois = load_verified_rois(items)
    results = {model: evaluate_model(model, items, rois) for model in ("resnet18", "cnn_scratch")}
    OUTPUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    OUTPUT_MD.write_text(make_markdown(results), encoding="utf-8")
    for model, result in results.items():
        print(f"{model}: raw={result['raw']['top1_accuracy']:.1%}, cropped={result['crop']['top1_accuracy']:.1%}")


if __name__ == "__main__":
    main()
