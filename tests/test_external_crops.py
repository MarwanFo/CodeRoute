"""Checks for the paired external-photo crop evaluation."""

from __future__ import annotations

import csv

import pytest
from PIL import Image

from scripts.evaluate_external_and_doubt import load_external_50
from scripts.evaluate_external_crops import ROI_CSV, load_verified_rois
from src.vision.inference import SignClassifier


def test_external_roi_manifest_matches_all_images():
    items = load_external_50()
    rois = load_verified_rois(items)
    assert len(items) == len(rois) == 50
    for item in items:
        with Image.open(item["abs_path"]) as image:
            x1, y1, x2, y2 = rois[item["rel_path"]]
            assert 0 <= x1 < x2 <= image.width
            assert 0 <= y1 < y2 <= image.height


def test_external_roi_manifest_rejects_stale_image_hash(tmp_path):
    items = load_external_50()
    with ROI_CSV.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        fields = reader.fieldnames
    rows[0]["image_sha256"] = "0" * 64
    manifest = tmp_path / "stale_rois.csv"
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="Image changed"):
        load_verified_rois(items, manifest)


def test_cropped_stop_prediction_uses_annotated_sign():
    items = load_external_50()
    rois = load_verified_rois(items)
    item = next(it for it in items if it["rel_path"].endswith("stop_01_agadir.jpg"))
    with Image.open(item["abs_path"]) as source:
        crop = source.convert("RGB").crop(rois[item["rel_path"]])
    assert SignClassifier(model_type="resnet18").predict_topk(crop, k=1)[0].gtsrb_id == 14
