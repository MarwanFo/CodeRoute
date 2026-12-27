"""Download GTSRB (10 selected classes) and create a sequence-grouped train/val/test split.

Satisfies:
- C4: Sequence-based splitting (all frames of the same physical traffic sign stay in the same split)
      + exact (SHA-256) and perceptual (dHash) duplicate checks.
- C9: Fixed random seed (RANDOM_SEED = 42) and reproducible CSV manifests.

Usage:
    python scripts/prepare_gtsrb.py
    python scripts/prepare_gtsrb.py --val-ratio 0.2 --seed 42
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm

# Allow running directly as `python scripts/prepare_gtsrb.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    GTSRB_CLASS_IDS,
    PROJECT_ROOT,
    RANDOM_SEED,
    RAW_DATA_DIR,
    SELECTED_CLASSES,
    SPLITS_DIR,
)

BASE_URL = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370"
ARCHIVES = {
    "train_images": f"{BASE_URL}/GTSRB_Final_Training_Images.zip",
    "test_images": f"{BASE_URL}/GTSRB_Final_Test_Images.zip",
    "test_gt": f"{BASE_URL}/GTSRB_Final_Test_GT.zip",
}


def download_file(url: str, dest: Path, chunk_size: int = 1024 * 256) -> Path:
    """Download a file with progress bar if it does not already exist."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] Already downloaded: {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest

    print(f"[download] {url} -> {dest}")
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        tmp_dest = dest.with_suffix(dest.suffix + ".part")
        with open(tmp_dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as pbar:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
        tmp_dest.replace(dest)
    return dest


def extract_selected_training(zip_path: Path | None, out_dir: Path) -> List[Dict]:
    """Extract only the 10 selected classes from GTSRB_Final_Training_Images.zip (if not already extracted)."""
    selected_folders = {f"{cid:05d}" for cid in GTSRB_CLASS_IDS}
    train_root = out_dir / "Final_Training" / "Images"
    train_root.mkdir(parents=True, exist_ok=True)

    already_extracted = all((train_root / f"{cid:05d}" / f"GT-{cid:05d}.csv").exists() for cid in GTSRB_CLASS_IDS)
    if not already_extracted:
        if zip_path is None or not zip_path.exists():
            raise FileNotFoundError(f"Training ZIP not found: {zip_path}")
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = [
                m for m in zf.namelist()
                if m.startswith("GTSRB/Final_Training/Images/")
                and len(m.split("/")) >= 5
                and m.split("/")[3] in selected_folders
                and not m.endswith("/")
            ]
            for member in tqdm(members, desc="Extracting train (10 classes)"):
                rel = Path(*Path(member).parts[1:])  # strip leading "GTSRB/"
                target = out_dir / rel
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member) as src, open(target, "wb") as dst:
                        dst.write(src.read())

    records: List[Dict] = []
    for cid in GTSRB_CLASS_IDS:
        class_dir = train_root / f"{cid:05d}"
        gt_csv = class_dir / f"GT-{cid:05d}.csv"
        df = pd.read_csv(gt_csv, sep=";")
        meta = SELECTED_CLASSES[cid]
        for row in df.to_dict(orient="records"):
            filename = row["Filename"]
            # Filename format: <track_id>_<frame_id>.ppm (e.g., 00000_00000.ppm)
            track_num = filename.split("_")[0]
            track_id = f"{cid:05d}_{track_num}"
            img_path = class_dir / filename
            records.append(
                {
                    "rel_path": img_path.relative_to(PROJECT_ROOT).as_posix(),
                    "gtsrb_id": cid,
                    "label_idx": meta["idx"],
                    "slug": meta["slug"],
                    "label_fr": meta["label_fr"],
                    "track_id": track_id,
                    "width": int(row["Width"]),
                    "height": int(row["Height"]),
                    "roi_x1": int(row["Roi.X1"]),
                    "roi_y1": int(row["Roi.Y1"]),
                    "roi_x2": int(row["Roi.X2"]),
                    "roi_y2": int(row["Roi.Y2"]),
                }
            )
    return records


def extract_selected_test(test_zip: Path | None, gt_zip: Path | None, out_dir: Path) -> List[Dict]:
    """Extract only the 10 selected classes from GTSRB_Final_Test_Images.zip (if not already extracted)."""
    test_root = out_dir / "Final_Test" / "Images"
    test_root.mkdir(parents=True, exist_ok=True)
    gt_path = out_dir / "Final_Test" / "GT-final_test.csv"

    if not gt_path.exists():
        if gt_zip is None or not gt_zip.exists():
            raise FileNotFoundError(f"Test GT ZIP not found: {gt_zip}")
        with zipfile.ZipFile(gt_zip, "r") as zf:
            for member in zf.namelist():
                if member.endswith("GT-final_test.csv"):
                    with zf.open(member) as src, open(gt_path, "wb") as dst:
                        dst.write(src.read())
                    break

    df = pd.read_csv(gt_path, sep=";")
    df = df[df["ClassId"].isin(GTSRB_CLASS_IDS)].copy()
    needed_files = set(df["Filename"].tolist())

    missing_files = {f for f in needed_files if not (test_root / f).exists()}
    if missing_files:
        if test_zip is None or not test_zip.exists():
            raise FileNotFoundError(f"Test images ZIP not found: {test_zip}")
        with zipfile.ZipFile(test_zip, "r") as zf:
            members = [
                m for m in zf.namelist()
                if m.startswith("GTSRB/Final_Test/Images/")
                and Path(m).name in missing_files
            ]
            for member in tqdm(members, desc="Extracting test (10 classes)"):
                target = test_root / Path(member).name
                if not target.exists():
                    with zf.open(member) as src, open(target, "wb") as dst:
                        dst.write(src.read())

    records: List[Dict] = []
    for row in df.to_dict(orient="records"):
        cid = int(row["ClassId"])
        meta = SELECTED_CLASSES[cid]
        img_path = test_root / row["Filename"]
        records.append(
            {
                "rel_path": img_path.relative_to(PROJECT_ROOT).as_posix(),
                "gtsrb_id": cid,
                "label_idx": meta["idx"],
                "slug": meta["slug"],
                "label_fr": meta["label_fr"],
                "track_id": f"official_test_{Path(row['Filename']).stem}",
                "width": int(row["Width"]),
                "height": int(row["Height"]),
                "roi_x1": int(row["Roi.X1"]),
                "roi_y1": int(row["Roi.Y1"]),
                "roi_x2": int(row["Roi.X2"]),
                "roi_y2": int(row["Roi.Y2"]),
            }
        )
    return records


def compute_hashes(df: pd.DataFrame) -> pd.DataFrame:
    """Compute exact SHA-256 and perceptual 64-bit dHash for duplicate detection."""
    sha_list: List[str] = []
    dhash_list: List[str] = []

    for rel_path in tqdm(df["rel_path"], desc="Computing SHA-256 & dHash"):
        full_path = PROJECT_ROOT / rel_path
        data = full_path.read_bytes()
        sha_list.append(hashlib.sha256(data).hexdigest())

        with Image.open(full_path) as img:
            gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
            pixels = list(gray.getdata())
            bits = 0
            for row_i in range(8):
                offset = row_i * 9
                for col_i in range(8):
                    bits = (bits << 1) | int(pixels[offset + col_i] > pixels[offset + col_i + 1])
            dhash_list.append(f"{bits:016x}")

    out = df.copy()
    out["sha256"] = sha_list
    out["dhash"] = dhash_list
    return out


def split_by_sequence(
    train_df: pd.DataFrame, val_ratio: float = 0.2, seed: int = RANDOM_SEED
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split training data into train/val strictly grouped by physical sign track_id."""
    train_parts: List[pd.DataFrame] = []
    val_parts: List[pd.DataFrame] = []

    for cid in GTSRB_CLASS_IDS:
        class_df = train_df[train_df["gtsrb_id"] == cid]
        tracks = sorted(class_df["track_id"].unique().tolist())
        rng = random.Random(seed + cid)
        rng.shuffle(tracks)

        n_val = max(1, round(len(tracks) * val_ratio))
        if n_val >= len(tracks):
            raise ValueError(f"Class {cid} has too few tracks ({len(tracks)}) for val_ratio={val_ratio}")

        val_tracks = set(tracks[:n_val])
        val_parts.append(class_df[class_df["track_id"].isin(val_tracks)])
        train_parts.append(class_df[~class_df["track_id"].isin(val_tracks)])

    tr = pd.concat(train_parts, ignore_index=True)
    va = pd.concat(val_parts, ignore_index=True)
    return tr, va


def verify_splits(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> Dict:
    """Verify zero sequence overlap and report exact/perceptual cross-split duplicates."""
    train_tracks = set(train_df["track_id"])
    val_tracks = set(val_df["track_id"])
    track_overlap = sorted(train_tracks & val_tracks)
    if track_overlap:
        raise RuntimeError(f"Sequence leakage detected! Overlapping tracks: {track_overlap[:5]}")

    sha_train = set(train_df["sha256"])
    sha_val = set(val_df["sha256"])
    sha_test = set(test_df["sha256"])

    dhash_train = set(train_df["dhash"])
    dhash_val = set(val_df["dhash"])
    dhash_test = set(test_df["dhash"])

    per_class = {}
    for cid in GTSRB_CLASS_IDS:
        meta = SELECTED_CLASSES[cid]
        tr_c = train_df[train_df["gtsrb_id"] == cid]
        va_c = val_df[val_df["gtsrb_id"] == cid]
        te_c = test_df[test_df["gtsrb_id"] == cid]
        per_class[meta["slug"]] = {
            "gtsrb_id": cid,
            "label_idx": meta["idx"],
            "label_fr": meta["label_fr"],
            "train_images": int(len(tr_c)),
            "train_tracks": int(tr_c["track_id"].nunique()),
            "val_images": int(len(va_c)),
            "val_tracks": int(va_c["track_id"].nunique()),
            "test_images": int(len(te_c)),
        }

    return {
        "seed": RANDOM_SEED,
        "num_classes": len(GTSRB_CLASS_IDS),
        "totals": {
            "train_images": int(len(train_df)),
            "train_tracks": int(train_df["track_id"].nunique()),
            "val_images": int(len(val_df)),
            "val_tracks": int(val_df["track_id"].nunique()),
            "test_images": int(len(test_df)),
        },
        "checks": {
            "train_val_track_overlap": len(track_overlap),
            "exact_sha256_overlap_train_val": len(sha_train & sha_val),
            "exact_sha256_overlap_train_test": len(sha_train & sha_test),
            "exact_sha256_overlap_val_test": len(sha_val & sha_test),
            "perceptual_dhash_overlap_train_val": len(dhash_train & dhash_val),
            "perceptual_dhash_overlap_train_test": len(dhash_train & dhash_test),
            "perceptual_dhash_overlap_val_test": len(dhash_val & dhash_test),
        },
        "per_class": per_class,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download GTSRB (10 classes) and create sequence splits.")
    parser.add_argument("--val-ratio", type=float, default=0.20, help="Fraction of tracks per class for validation.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed for deterministic track splitting.")
    parser.add_argument("--keep-zips", action="store_true", help="Keep raw downloaded ZIP archives after extraction.")
    args = parser.parse_args()

    gtsrb_raw = RAW_DATA_DIR / "gtsrb"
    zips_dir = gtsrb_raw / "zips"
    extracted_dir = gtsrb_raw / "extracted"

    train_ready = all(
        (extracted_dir / "Final_Training" / "Images" / f"{cid:05d}" / f"GT-{cid:05d}.csv").exists()
        for cid in GTSRB_CLASS_IDS
    )
    test_gt_ready = (extracted_dir / "Final_Test" / "GT-final_test.csv").exists()

    train_zip = None if train_ready else download_file(ARCHIVES["train_images"], zips_dir / "GTSRB_Final_Training_Images.zip")
    test_gt_zip = None if test_gt_ready else download_file(ARCHIVES["test_gt"], zips_dir / "GTSRB_Final_Test_GT.zip")
    test_zip = None
    if test_gt_ready:
        gt_df = pd.read_csv(extracted_dir / "Final_Test" / "GT-final_test.csv", sep=";")
        gt_df = gt_df[gt_df["ClassId"].isin(GTSRB_CLASS_IDS)]
        if any(not (extracted_dir / "Final_Test" / "Images" / fn).exists() for fn in gt_df["Filename"]):
            test_zip = download_file(ARCHIVES["test_images"], zips_dir / "GTSRB_Final_Test_Images.zip")
    else:
        test_zip = download_file(ARCHIVES["test_images"], zips_dir / "GTSRB_Final_Test_Images.zip")

    train_records = extract_selected_training(train_zip, extracted_dir)
    test_records = extract_selected_test(test_zip, test_gt_zip, extracted_dir)

    full_train_df = compute_hashes(pd.DataFrame(train_records))
    test_df = compute_hashes(pd.DataFrame(test_records))

    # Remove any entire training track that shares an exact SHA-256 frame with official Final_Test
    # (prevents physical-sign leakage present in raw GTSRB, e.g. track 00014_00023).
    test_hashes = set(test_df["sha256"])
    leaked_tracks = sorted(full_train_df.loc[full_train_df["sha256"].isin(test_hashes), "track_id"].unique().tolist())
    removed_images = 0
    if leaked_tracks:
        before = len(full_train_df)
        full_train_df = full_train_df[~full_train_df["track_id"].isin(leaked_tracks)].reset_index(drop=True)
        removed_images = before - len(full_train_df)
        print(f"[dedup] Removed {len(leaked_tracks)} leaked track(s) ({removed_images} frames) overlapping with Final_Test: {leaked_tracks}")

    train_df, val_df = split_by_sequence(full_train_df, val_ratio=args.val_ratio, seed=args.seed)
    report = verify_splits(train_df, val_df, test_df)
    report["seed"] = args.seed
    report["val_ratio"] = args.val_ratio
    report["removed_leaked_tracks"] = leaked_tracks
    report["removed_leaked_images"] = removed_images

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(SPLITS_DIR / "train.csv", index=False)
    val_df.to_csv(SPLITS_DIR / "val.csv", index=False)
    test_df.to_csv(SPLITS_DIR / "test.csv", index=False)
    (SPLITS_DIR / "split_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if not args.keep_zips:
        for z in (train_zip, test_zip, test_gt_zip):
            if z is not None and z.exists():
                z.unlink()

    print("\n=== GTSRB 10-Class Sequence Split Complete ===")
    print(json.dumps(report["totals"], indent=2))
    print("Checks:", json.dumps(report["checks"], indent=2))
    print(f"Manifests saved to: {SPLITS_DIR}")


if __name__ == "__main__":
    main()
