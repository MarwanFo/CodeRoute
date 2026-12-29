"""Evaluate the validation-selected pedestrian CNN candidate once on held-out sets.

Run only after finetune_cnn_pedestrians.py has selected a candidate. This script
does not train, tune, or overwrite the production CNN checkpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, recall_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_external_and_doubt import load_external_50
from scripts.evaluate_external_crops import evaluate_model, load_verified_rois
from src.config import GTSRB_ID_TO_IDX, SPLITS_DIR
from src.vision.dataset import GTSRBManifestDataset, build_transforms
from src.vision.inference import SignClassifier

BASELINE = ROOT / "models" / "cnn_scratch_best.pt"
CANDIDATE = ROOT / "models" / "cnn_scratch_pedestrian_candidate.pt"
OUTPUT = ROOT / "reports" / "cnn_pedestrian_candidate_eval.json"
PEDESTRIAN_IDX = GTSRB_ID_TO_IDX[27]


@torch.no_grad()
def gtsrb_test(checkpoint: Path) -> dict:
    classifier = SignClassifier("cnn_scratch", checkpoint_path=checkpoint)
    dataset = GTSRBManifestDataset(
        SPLITS_DIR / "test.csv", transform=build_transforms(classifier.image_size, is_train=False)
    )
    loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0)
    true, pred = [], []
    for images, labels in loader:
        logits = classifier.model(images.to(classifier.device))
        true.extend(labels.tolist())
        pred.extend(logits.argmax(dim=1).cpu().tolist())
    return {
        "samples": len(true),
        "accuracy": round(float(np.mean(np.equal(true, pred))), 4),
        "macro_f1": round(float(f1_score(true, pred, average="macro", zero_division=0)), 4),
        "pedestrian_recall": round(float(recall_score(true, pred, labels=[PEDESTRIAN_IDX], average="macro", zero_division=0)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crossing-examples", action="store_true", help="evaluate candidate trained with independent A13b photos")
    parser.add_argument("--distill-other-classes", action="store_true", help="evaluate candidate with preservation of other classes")
    args = parser.parse_args()
    if args.distill_other_classes and not args.crossing_examples:
        parser.error("--distill-other-classes requires --crossing-examples")
    suffix = "crossing_distilled" if args.distill_other_classes else "crossing" if args.crossing_examples else "pedestrian"
    candidate_path = ROOT / "models" / f"cnn_scratch_{suffix}_candidate.pt"
    output_path = ROOT / "reports" / f"cnn_{suffix}_candidate_eval.json"
    if not candidate_path.exists():
        raise FileNotFoundError("No validation-selected candidate; run finetune_cnn_pedestrians.py")
    items = load_external_50()
    rois = load_verified_rois(items)
    results = {}
    for name, checkpoint in (("baseline", BASELINE), ("candidate", candidate_path)):
        external = evaluate_model("cnn_scratch", items, rois, checkpoint_path=checkpoint)
        results[name] = {
            "checkpoint": str(checkpoint.relative_to(ROOT)),
            "gtsrb_test": gtsrb_test(checkpoint),
            "external_crop": external["crop"],
            "external_pedestrians_correct": external["by_class"]["27"]["crop_correct"],
            "external_crop_errors_without_doubt": external["crop_errors_without_doubt"],
            "external_by_class": external["by_class"],
        }
        print(name, results[name], flush=True)
    output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
