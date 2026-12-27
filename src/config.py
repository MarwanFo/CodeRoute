"""Shared constants and configuration for CodeRoute."""

from pathlib import Path

RANDOM_SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
SPLITS_DIR = DATA_DIR / "splits"
METADATA_DIR = DATA_DIR / "metadata"

# Official 10 GTSRB classes selected for CodeRoute
# Maps GTSRB ClassId -> (slug, French label, contiguous class index 0..9, owner)
SELECTED_CLASSES = {
    1:  {"slug": "01_speed_limit_30", "label_fr": "Limitation à 30 km/h",       "idx": 0, "owner": "Marwan"},
    2:  {"slug": "02_speed_limit_50", "label_fr": "Limitation à 50 km/h",       "idx": 1, "owner": "Chaymae"},
    5:  {"slug": "05_speed_limit_80", "label_fr": "Limitation à 80 km/h",       "idx": 2, "owner": "Chaymae"},
    9:  {"slug": "09_no_passing",     "label_fr": "Dépassement interdit",       "idx": 3, "owner": "Chaymae"},
    13: {"slug": "13_yield",          "label_fr": "Cédez le passage",           "idx": 4, "owner": "Marwan"},
    14: {"slug": "14_stop",           "label_fr": "Stop",                       "idx": 5, "owner": "Marwan"},
    17: {"slug": "17_no_entry",       "label_fr": "Sens interdit",              "idx": 6, "owner": "Marwan"},
    25: {"slug": "25_roadworks",      "label_fr": "Travaux",                    "idx": 7, "owner": "Marwan"},
    27: {"slug": "27_pedestrians",    "label_fr": "Piétons (danger)",           "idx": 8, "owner": "Chaymae"},
    40: {"slug": "40_roundabout",     "label_fr": "Sens giratoire obligatoire", "idx": 9, "owner": "Chaymae"},
}

GTSRB_CLASS_IDS = sorted(SELECTED_CLASSES.keys())
IDX_TO_GTSRB_ID = {info["idx"]: cid for cid, info in SELECTED_CLASSES.items()}
GTSRB_ID_TO_IDX = {cid: info["idx"] for cid, info in SELECTED_CLASSES.items()}
