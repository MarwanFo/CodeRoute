"""Checks that the optional red-sign crop is useful without claiming detection."""

from PIL import Image

from src.config import PROJECT_ROOT
from src.vision.crop_suggestion import suggest_red_sign_crop


def test_stop_suggestion_contains_sign_center():
    with Image.open(PROJECT_ROOT / "CodeRoute_Marwan/14_stop/stop_01_agadir.jpg") as source:
        image = source.convert("RGB")
    box = suggest_red_sign_crop(image)
    assert box is not None
    x1, y1, x2, y2 = box
    # Center of the visually checked Stop sign in this project photo.
    cx, cy = 1863, 752
    assert x1 <= cx <= x2 and y1 <= cy <= y2
    assert (x2 - x1) * (y2 - y1) < image.width * image.height


def test_no_red_region_has_no_suggestion():
    assert suggest_red_sign_crop(Image.new("RGB", (200, 150), (30, 120, 50))) is None
