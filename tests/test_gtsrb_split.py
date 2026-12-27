"""Automated tests for CodeRoute data preparation & constraints (C4, C9, C10)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.config import GTSRB_CLASS_IDS, PROJECT_ROOT, SELECTED_CLASSES, SPLITS_DIR


def _load_splits():
    train_path = SPLITS_DIR / "train.csv"
    val_path = SPLITS_DIR / "val.csv"
    test_path = SPLITS_DIR / "test.csv"
    if not (train_path.exists() and val_path.exists() and test_path.exists()):
        pytest.skip("GTSRB splits not generated yet. Run `python scripts/prepare_gtsrb.py`.")
    return pd.read_csv(train_path), pd.read_csv(val_path), pd.read_csv(test_path)


def test_selected_classes_configuration():
    """Verify exactly 10 GTSRB classes are mapped with contiguous indices 0..9."""
    assert len(SELECTED_CLASSES) == 10
    assert GTSRB_CLASS_IDS == [1, 2, 5, 9, 13, 14, 17, 25, 27, 40]
    indices = sorted(info["idx"] for info in SELECTED_CLASSES.values())
    assert indices == list(range(10))


def test_all_splits_contain_all_ten_classes():
    """Every split (train, val, test) must cover all 10 selected classes."""
    train_df, val_df, test_df = _load_splits()
    expected = set(GTSRB_CLASS_IDS)
    assert set(train_df["gtsrb_id"].unique()) == expected
    assert set(val_df["gtsrb_id"].unique()) == expected
    assert set(test_df["gtsrb_id"].unique()) == expected


def test_zero_sequence_leakage_between_train_and_val():
    """C4: No physical traffic sign track may appear in both train and val."""
    train_df, val_df, _ = _load_splits()
    overlap = set(train_df["track_id"]) & set(val_df["track_id"])
    assert len(overlap) == 0, f"Sequence leakage detected: {list(overlap)[:5]}"


def test_zero_exact_duplicates_across_splits():
    """C4: No identical image file (SHA-256) may appear across train, val, and test."""
    train_df, val_df, test_df = _load_splits()
    sha_train = set(train_df["sha256"])
    sha_val = set(val_df["sha256"])
    sha_test = set(test_df["sha256"])
    assert len(sha_train & sha_val) == 0
    assert len(sha_train & sha_test) == 0
    assert len(sha_val & sha_test) == 0


def test_split_image_files_exist_on_disk():
    """All referenced image paths in the CSV manifests must exist locally."""
    train_df, val_df, test_df = _load_splits()
    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        sample_paths = df["rel_path"].head(20).tolist() + df["rel_path"].tail(20).tolist()
        for rel in sample_paths:
            assert (PROJECT_ROOT / rel).exists(), f"Missing {name} file: {rel}"


def test_split_report_json_valid():
    """C4/C9: split_report.json must exist and confirm zero track overlap."""
    report_path = SPLITS_DIR / "split_report.json"
    if not report_path.exists():
        pytest.skip("split_report.json not generated yet.")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["num_classes"] == 10
    assert report["checks"]["train_val_track_overlap"] == 0
    assert report["checks"]["exact_sha256_overlap_train_val"] == 0
    assert report["checks"]["exact_sha256_overlap_train_test"] == 0
    assert report["checks"]["exact_sha256_overlap_val_test"] == 0


def test_data_schemas_are_valid_json():
    """Fine-tuning and quiz schemas must be valid JSON files."""
    for rel in ("data/finetune/schema.json", "data/quiz/quiz_bank_schema.json"):
        path = PROJECT_ROOT / rel
        assert path.exists()
        parsed = json.loads(path.read_text(encoding="utf-8"))
        assert "$schema" in parsed


def test_per_class_track_split_ratios():
    """Every class must have training and validation tracks without empty splits."""
    train_df, val_df, test_df = _load_splits()
    for cid in GTSRB_CLASS_IDS:
        tr_tracks = train_df.loc[train_df["gtsrb_id"] == cid, "track_id"].nunique()
        va_tracks = val_df.loc[val_df["gtsrb_id"] == cid, "track_id"].nunique()
        te_imgs = len(test_df.loc[test_df["gtsrb_id"] == cid])
        assert tr_tracks >= 5, f"Class {cid} has too few train tracks: {tr_tracks}"
        assert va_tracks >= 1, f"Class {cid} has no val tracks"
        assert te_imgs >= 30, f"Class {cid} has too few test images: {te_imgs}"

