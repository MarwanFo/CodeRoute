"""Automated tests for F1 (upload/crop validation), F2 (Top-3 prediction), and C3 comparison."""

from __future__ import annotations

import io
import json

import pytest
from PIL import Image

from src.config import GTSRB_CLASS_IDS, PROJECT_ROOT
from src.vision.inference import (
    DEFAULT_CHECKPOINTS,
    MAX_IMAGE_BYTES,
    ImageValidationError,
    SignClassifier,
    crop_image,
    validate_and_load_image,
)


def _make_image_bytes(fmt: str = "JPEG", size: tuple[int, int] = (128, 128)) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", size, color=(200, 30, 30))
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_f1_accepts_valid_jpg_and_png():
    """F1: Valid JPG and PNG under 10 MB must load as RGB PIL Images."""
    jpg_img = validate_and_load_image(_make_image_bytes("JPEG"), "stop.jpg")
    png_img = validate_and_load_image(_make_image_bytes("PNG"), "yield.png")
    assert jpg_img.mode == "RGB" and jpg_img.size == (128, 128)
    assert png_img.mode == "RGB" and png_img.size == (128, 128)


def test_f1_rejects_oversized_file():
    """F1: Files larger than 10 MB must raise a clear ImageValidationError."""
    oversized = b"\x00" * (MAX_IMAGE_BYTES + 1)
    with pytest.raises(ImageValidationError, match="10 Mo"):
        validate_and_load_image(oversized, "huge.jpg")


def test_f1_rejects_unsupported_extension_and_corrupted_bytes():
    """F1: Non-JPG/PNG extensions and corrupted image bytes must fail cleanly."""
    with pytest.raises(ImageValidationError, match="JPG et PNG"):
        validate_and_load_image(_make_image_bytes("GIF"), "anim.gif")

    with pytest.raises(ImageValidationError, match="corrompu|invalide"):
        validate_and_load_image(b"not-a-real-image", "broken.jpg")


def test_f1_crop_image_clamps_bounds():
    """F1: Cropping must return the requested region and clamp out-of-range coordinates."""
    img = Image.new("RGB", (200, 100), color=(0, 120, 255))
    cropped = crop_image(img, (-10, 10, 150, 250))
    assert cropped.size == (150, 90)


@pytest.mark.parametrize("model_type", ["cnn_scratch", "resnet18"])
def test_f2_top3_predictions_valid_on_trained_models(model_type: str):
    """F2: Both models must return 3 sorted predictions with valid class IDs and scores."""
    ckpt = DEFAULT_CHECKPOINTS[model_type]
    if not ckpt.exists():
        pytest.skip(f"Local checkpoint not present: {ckpt}")

    clf = SignClassifier(model_type=model_type)
    sample_stop = PROJECT_ROOT / "CodeRoute_Marwan" / "14_stop" / "stop_01_agadir.jpg"
    img = Image.open(sample_stop).convert("RGB")
    preds = clf.predict_topk(img, k=3)

    assert len(preds) == 3
    assert [p.rank for p in preds] == [1, 2, 3]
    assert preds[0].score >= preds[1].score >= preds[2].score
    assert all(0.0 <= p.score <= 1.0 for p in preds)
    assert sum(p.score for p in preds) <= 1.0001
    assert all(p.gtsrb_id in GTSRB_CLASS_IDS for p in preds)


def test_c3_model_comparison_report_exists_and_meets_targets():
    """C3: Model comparison report must exist and show both models above F1 targets."""
    comp_json = PROJECT_ROOT / "reports" / "model_comparison.json"
    comp_md = PROJECT_ROOT / "reports" / "model_comparison.md"
    assert comp_json.exists() and comp_md.exists()

    data = json.loads(comp_json.read_text(encoding="utf-8"))
    by_type = {entry["model_type"]: entry for entry in data}
    assert by_type["cnn_scratch"]["test_f1_macro"] >= 0.90
    assert by_type["resnet18"]["test_f1_macro"] >= 0.95
