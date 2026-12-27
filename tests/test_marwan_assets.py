"""Automated tests for Marwan's external sign photos, hard/OOD set, and Week 2 vision files."""

from __future__ import annotations

import json
import py_compile

import pandas as pd
from PIL import Image

from src.config import PROJECT_ROOT
from src.vision.dataset import GTSRBManifestDataset


def test_marwan_external_signs_complete_and_valid():
    """Verify Marwan has 25 external sign photos (5 per class), all valid and <= 10 MB (F1)."""
    base = PROJECT_ROOT / "CodeRoute_Marwan"
    df = pd.read_csv(base / "sources.csv")
    assert len(df) == 25, f"Expected 25 rows in sources.csv, got {len(df)}"

    counts = df["GTSRB ID"].value_counts().to_dict()
    for cid in (1, 13, 14, 17, 25):
        assert counts.get(cid) == 5, f"Class {cid} expected 5 photos, got {counts.get(cid)}"

    for row in df.to_dict(orient="records"):
        img_path = base / row["filename"]
        assert img_path.exists(), f"Missing image: {img_path}"
        assert img_path.stat().st_size <= 10 * 1024 * 1024, f"File > 10 MB: {img_path}"
        with Image.open(img_path) as im:
            im.verify()
        assert isinstance(row["license"], str) and len(row["license"].strip()) > 0
        assert isinstance(row["source page URL"], str) and row["source page URL"].startswith("http")


def test_marwan_hard_images_complete_and_valid():
    """Verify Marwan has 10 hard/OOD/blurry images for F4 doubt testing."""
    base = PROJECT_ROOT / "data" / "hard_images"
    df = pd.read_csv(base / "manifest_marwan.csv")
    assert len(df) == 10, f"Expected 10 hard images, got {len(df)}"
    assert {"unknown_sign", "off_topic", "blurry"}.issubset(set(df["category"].unique()))

    for row in df.to_dict(orient="records"):
        img_path = base / row["filename"]
        assert img_path.exists(), f"Missing hard image: {img_path}"
        assert img_path.stat().st_size <= 10 * 1024 * 1024
        with Image.open(img_path) as im:
            im.verify()


def test_week2_cnn_code_and_notebook_valid():
    """Verify CNN module compiles, dataset reads manifest, and Colab notebook is valid JSON."""
    py_compile.compile(str(PROJECT_ROOT / "src" / "vision" / "cnn_scratch.py"), doraise=True)
    py_compile.compile(str(PROJECT_ROOT / "src" / "vision" / "dataset.py"), doraise=True)

    nb = json.loads((PROJECT_ROOT / "notebooks" / "01_cnn_scratch_gtsrb.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8

    val_csv = PROJECT_ROOT / "data" / "splits" / "val.csv"
    if val_csv.exists():
        ds = GTSRBManifestDataset(val_csv, transform=None, use_roi_crop=True)
        img, label = ds[0]
        assert isinstance(img, Image.Image)
        assert 0 <= label <= 9
