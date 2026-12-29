"""One targeted CNN fine-tuning experiment using GTSRB training images only.

The external 50-photo set is never loaded here. The original checkpoint is
preserved; a separate candidate is selected using the GTSRB validation split.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score, recall_score
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import GTSRB_ID_TO_IDX, SPLITS_DIR
from src.vision.dataset import GTSRBManifestDataset, IMAGENET_MEAN, IMAGENET_STD, build_transforms
from src.vision.inference import SignClassifier

SEED = 42
PEDESTRIAN_IDX = GTSRB_ID_TO_IDX[27]
BASELINE = ROOT / "models" / "cnn_scratch_best.pt"
CANDIDATE = ROOT / "models" / "cnn_scratch_pedestrian_candidate.pt"
REPORT = ROOT / "reports" / "cnn_pedestrian_finetune.json"
CROSSING_SOURCES = ROOT / "data" / "augmentation" / "pedestrian_crossing" / "sources.csv"
EPOCHS = 5
IMAGE_SIZE = 64


class TargetedTrainDataset(GTSRBManifestDataset):
    """Apply stronger but label-preserving augmentation to pedestrian signs."""

    def __init__(self) -> None:
        super().__init__(SPLITS_DIR / "train.csv", transform=None)
        self.standard_transform = build_transforms(IMAGE_SIZE, is_train=True)
        self.pedestrian_transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomPerspective(distortion_scale=0.18, p=0.4),
            transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.25, hue=0.04),
            transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.8, 1.15)),
            transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 1.2))], p=0.3),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def __getitem__(self, idx: int):
        image, label = super().__getitem__(idx)
        transform = self.pedestrian_transform if label == PEDESTRIAN_IDX else self.standard_transform
        return transform(image), label


class CrossingTrainDataset(Dataset):
    """Independent licensed A13b photos, kept outside both evaluation sets."""

    def __init__(self, transform) -> None:
        with CROSSING_SOURCES.open(encoding="utf-8", newline="") as stream:
            self.rows = list(csv.DictReader(stream))
        external_sources = (ROOT / "data" / "moroccan_signs" / "sources_chaymae.csv").read_text(encoding="utf-8")
        if len(self.rows) < 5:
            raise ValueError("Need at least five independent pedestrian-crossing photos")
        for row in self.rows:
            path = ROOT / row["rel_path"]
            if int(row["gtsrb_id"]) != 27 or not path.is_file():
                raise ValueError(f"Invalid supplemental example: {row['rel_path']}")
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["image_sha256"]:
                raise ValueError(f"Supplemental example changed: {row['rel_path']}")
            if row["source_page"] in external_sources:
                raise ValueError(f"Training source overlaps the external test: {row['source_page']}")
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        with Image.open(ROOT / self.rows[index]["rel_path"]) as image:
            return self.transform(image.convert("RGB")), PEDESTRIAN_IDX


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    labels, predictions = [], []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        logits = model(images)
        total_loss += criterion(logits, targets).item() * len(targets)
        labels.extend(targets.cpu().tolist())
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
    return {
        "samples": len(labels),
        "loss": round(total_loss / len(labels), 6),
        "accuracy": round(float(np.mean(np.equal(labels, predictions))), 6),
        "macro_f1": round(float(f1_score(labels, predictions, labels=list(range(10)), average="macro", zero_division=0)), 6),
        "pedestrian_recall": round(float(recall_score(labels, predictions, labels=[PEDESTRIAN_IDX], average="macro", zero_division=0)), 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crossing-examples", action="store_true", help="include independent A13b crossing photos")
    parser.add_argument("--distill-other-classes", action="store_true", help="preserve baseline outputs on non-pedestrian training images")
    args = parser.parse_args()
    if args.distill_other_classes and not args.crossing_examples:
        parser.error("--distill-other-classes requires --crossing-examples")
    suffix = "crossing_distilled" if args.distill_other_classes else "crossing" if args.crossing_examples else "pedestrian"
    candidate_path = ROOT / "models" / f"cnn_scratch_{suffix}_candidate.pt"
    report_path = ROOT / "reports" / f"cnn_{suffix}_finetune.json"
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classifier = SignClassifier("cnn_scratch", checkpoint_path=BASELINE, device=device)
    model = classifier.model
    teacher = SignClassifier("cnn_scratch", checkpoint_path=BASELINE, device=device).model if args.distill_other_classes else None
    train_ds = TargetedTrainDataset()
    extra_ds = CrossingTrainDataset(train_ds.pedestrian_transform) if args.crossing_examples else None
    combined_ds = ConcatDataset([train_ds, extra_ds]) if extra_ds else train_ds
    val_ds = GTSRBManifestDataset(SPLITS_DIR / "val.csv", transform=build_transforms(IMAGE_SIZE, is_train=False))
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")

    labels = train_ds.df["label_idx"].to_numpy(dtype=int)
    sample_weights = np.where(labels == PEDESTRIAN_IDX, 4.0, 1.0)
    if extra_ds:
        sample_weights = np.concatenate((sample_weights, np.full(len(extra_ds), 30.0)))
    sampler = WeightedRandomSampler(torch.from_numpy(sample_weights), num_samples=len(train_ds), replacement=True)
    train_loader = DataLoader(combined_ds, batch_size=64, sampler=sampler, num_workers=0, pin_memory=device.type == "cuda")
    criterion = nn.CrossEntropyLoss(label_smoothing=0.03)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-5, weight_decay=1e-4)
    baseline = evaluate(model, val_loader, device)
    best = None
    history = []
    start = time.perf_counter()
    print(f"baseline validation: {baseline}", flush=True)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            if teacher is not None:
                other = targets != PEDESTRIAN_IDX
                with torch.no_grad():
                    reference = teacher(images[other])
                temperature = 2.0
                preservation = F.kl_div(
                    F.log_softmax(logits[other] / temperature, dim=1),
                    F.softmax(reference / temperature, dim=1),
                    reduction="batchmean",
                ) * temperature**2
                loss = loss + 2.0 * preservation
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(targets)
        metrics = evaluate(model, val_loader, device)
        metrics.update(epoch=epoch, train_loss=round(running_loss / len(train_ds), 6))
        history.append(metrics)
        eligible = (metrics["macro_f1"] >= baseline["macro_f1"] - 0.002
                    and metrics["pedestrian_recall"] >= baseline["pedestrian_recall"])
        if eligible and (best is None or metrics["loss"] < best["loss"]):
            best = metrics
            torch.save({"model_state_dict": model.state_dict(), "image_size": IMAGE_SIZE,
                        "epoch": epoch, "val_f1": metrics["macro_f1"],
                        "experiment": suffix}, candidate_path)
        print(f"epoch {epoch}/{EPOCHS}: {metrics} eligible={eligible}", flush=True)

    result = {
        "source_checkpoint": str(BASELINE.relative_to(ROOT)),
        "candidate_checkpoint": str(candidate_path.relative_to(ROOT)) if best else None,
        "training_source": "data/splits/train.csv and independent CC BY-SA A13b photos" if extra_ds else "data/splits/train.csv only",
        "selection_source": "data/splits/val.csv only",
        "external_test_images_used_for_training": 0,
        "supplemental_crossing_photos": len(extra_ds) if extra_ds else 0,
        "pedestrian_idx": PEDESTRIAN_IDX,
        "pedestrian_train_count": int((labels == PEDESTRIAN_IDX).sum()),
        "pedestrian_oversampling_weight": 4,
        "distillation_non_pedestrian_weight": 2.0 if teacher is not None else 0.0,
        "seed": SEED,
        "duration_seconds": round(time.perf_counter() - start, 1),
        "baseline_val": baseline,
        "best_candidate_val": best,
        "history": history,
    }
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {report_path.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
