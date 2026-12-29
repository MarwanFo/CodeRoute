"""Automated tests for Chaymae's Semaine 3 deliverables: F3 (Grad-CAM) & F4 (doubt detection)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from src.config import PROJECT_ROOT
from src.vision.explainability import compute_gradcam, overlay_gradcam, predict_with_doubt
from src.vision.inference import DEFAULT_CHECKPOINTS, SignClassifier


@pytest.mark.parametrize("model_type", ["resnet18", "cnn_scratch"])
def test_f3_gradcam_produces_valid_overlay(model_type: str):
    """F3: Grad-CAM must return a [0, 1] 2D heatmap and same-size RGB overlay."""
    if not DEFAULT_CHECKPOINTS[model_type].exists():
        pytest.skip(f"Checkpoint missing for {model_type}")

    clf = SignClassifier(model_type=model_type)
    img = Image.open(PROJECT_ROOT / "CodeRoute_Marwan/14_stop/stop_01_agadir.jpg").convert("RGB").resize((160, 160))
    hm, pred_idx, max_prob, energy = compute_gradcam(clf, img)

    assert hm.ndim == 2
    assert float(hm.min()) >= 0.0 and float(hm.max()) <= 1.0
    assert 0 <= pred_idx <= 9
    assert 0.0 <= max_prob <= 1.0

    overlay = overlay_gradcam(img, hm, alpha=0.45)
    assert isinstance(overlay, Image.Image)
    assert overlay.size == img.size and overlay.mode == "RGB"


def test_f4_doubt_calibration_and_hard_eval_meet_target():
    """F4: Calibration must come from val.csv and flag >= 14/20 hard images."""
    cal_path = PROJECT_ROOT / "reports" / "doubt_calibration.json"
    hard_path = PROJECT_ROOT / "reports" / "hard_images_eval_20.json"
    assert cal_path.exists() and hard_path.exists()

    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    assert cal["resnet18"]["calibration_split"] == "data/splits/val.csv"
    assert cal["cnn_scratch"]["calibration_split"] == "data/splits/val.csv"

    hard = json.loads(hard_path.read_text(encoding="utf-8"))
    assert hard["resnet18"]["total_images"] == 20
    assert hard["resnet18"]["flagged_doubt"] >= 14
    assert hard["cnn_scratch"]["flagged_doubt"] >= 14


def test_f4_flags_offtopic_and_blurry_images():
    """F4: Off-topic (cat) and severely blurred images must trigger doubt on ResNet18."""
    if not DEFAULT_CHECKPOINTS["resnet18"].exists():
        pytest.skip("ResNet18 checkpoint missing")

    clf = SignClassifier(model_type="resnet18")
    for rel in (
        "data/hard_images/marwan/hard_06_offtopic_cat_marrakech.jpg",
        "data/hard_images/marwan/hard_10_blurry_speed_sign.jpg",
    ):
        img = Image.open(PROJECT_ROOT / rel).convert("RGB")
        _, doubt = predict_with_doubt(clf, img, k=3)
        assert doubt.is_doubt is True, f"Expected doubt on {rel}, got prob={doubt.max_prob}, energy={doubt.energy}"
