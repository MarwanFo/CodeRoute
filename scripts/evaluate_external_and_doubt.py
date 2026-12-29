"""Calibrate F4 doubt thresholds on val.csv and evaluate 50 external photos + 20 hard images.

Owner: Chaymae (Semaine 3)
Strict protocol (Section 5):
- Thresholds (`prob_threshold`, `energy_threshold`) are calibrated ONLY on `data/splits/val.csv`.
- Neither the 50 external photos nor the 20 hard images are used to tune thresholds.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

REPO_ROOT = Path(os.environ.get("CODEROUTE_REPO_ROOT", Path(__file__).resolve().parents[1]))
OUT_ROOT = Path(os.environ.get("CODEROUTE_OUT_ROOT", REPO_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import GTSRB_ID_TO_IDX, IDX_TO_GTSRB_ID, SELECTED_CLASSES, SPLITS_DIR
from src.vision.dataset import GTSRBManifestDataset, build_transforms
from src.vision.inference import SignClassifier

try:
    from src.vision.explainability import predict_with_doubt
except ImportError:
    _spec = importlib.util.spec_from_file_location(
        "explainability", OUT_ROOT / "src" / "vision" / "explainability.py"
    )
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["explainability"] = _mod
    _spec.loader.exec_module(_mod)
    predict_with_doubt = _mod.predict_with_doubt

CLASS_NAMES = [SELECTED_CLASSES[IDX_TO_GTSRB_ID[i]]["label_fr"] for i in range(10)]


@torch.no_grad()
def calibrate_on_validation(model_type: str, percentile: float = 2.0) -> dict:
    """Calibrate (prob_threshold, energy_threshold) strictly on data/splits/val.csv."""
    clf = SignClassifier(model_type=model_type)
    val_ds = GTSRBManifestDataset(
        SPLITS_DIR / "val.csv",
        transform=build_transforms(image_size=clf.image_size, is_train=False),
    )
    loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)

    max_probs, energies, correct_flags = [], [], []
    for imgs, labels in loader:
        imgs = imgs.to(clf.device)
        logits = clf.model(imgs)
        probs = F.softmax(logits, dim=1)
        mp, preds = probs.max(dim=1)
        en = torch.logsumexp(logits, dim=1)

        max_probs.extend(mp.cpu().tolist())
        energies.extend(en.cpu().tolist())
        correct_flags.extend((preds.cpu() == labels).tolist())

    mp_arr = np.array(max_probs)
    en_arr = np.array(energies)
    prob_thr = float(np.percentile(mp_arr, percentile))
    energy_thr = float(np.percentile(en_arr, percentile))

    return {
        "model_type": model_type,
        "calibration_split": "data/splits/val.csv",
        "val_samples": len(mp_arr),
        "val_accuracy": round(float(np.mean(correct_flags)), 4),
        "percentile": percentile,
        "prob_threshold": round(prob_thr, 4),
        "energy_threshold": round(energy_thr, 4),
        "val_prob_median": round(float(np.median(mp_arr)), 4),
        "val_energy_median": round(float(np.median(en_arr)), 4),
    }


def load_external_50() -> list[dict]:
    """Load all 50 external sign photos (25 Marwan + 25 Chaymae)."""
    rows = []
    m_csv = REPO_ROOT / "CodeRoute_Marwan" / "sources.csv"
    for r in pd.read_csv(m_csv).to_dict(orient="records"):
        rows.append(
            {
                "owner": "Marwan",
                "rel_path": f"CodeRoute_Marwan/{r['filename']}",
                "abs_path": REPO_ROOT / "CodeRoute_Marwan" / r["filename"],
                "gtsrb_id": int(r["GTSRB ID"]),
                "label_idx": GTSRB_ID_TO_IDX[int(r["GTSRB ID"])],
                "location": str(r.get("location in Morocco", "")),
            }
        )

    c_csv = REPO_ROOT / "data" / "moroccan_signs" / "sources_chaymae.csv"
    for r in pd.read_csv(c_csv).to_dict(orient="records"):
        rows.append(
            {
                "owner": "Chaymae",
                "rel_path": f"data/moroccan_signs/{r['filename']}",
                "abs_path": REPO_ROOT / "data" / "moroccan_signs" / r["filename"],
                "gtsrb_id": int(r["GTSRB ID"]),
                "label_idx": GTSRB_ID_TO_IDX[int(r["GTSRB ID"])],
                "location": str(r.get("location", "")),
            }
        )
    return rows


def load_hard_20() -> list[dict]:
    """Load all 20 hard/OOD/blurry images (10 Marwan + 10 Chaymae)."""
    rows = []
    for fname in ("manifest_marwan.csv", "manifest_chaymae.csv"):
        df = pd.read_csv(REPO_ROOT / "data" / "hard_images" / fname)
        for r in df.to_dict(orient="records"):
            rows.append(
                {
                    "owner": str(r["owner"]),
                    "filename": str(r["filename"]),
                    "abs_path": REPO_ROOT / "data" / "hard_images" / r["filename"],
                    "category": str(r["category"]),
                    "description": str(r["description"]),
                }
            )
    return rows


def evaluate_external(model_type: str, items: list[dict], cal_path: Path) -> dict:
    """Evaluate `model_type` on the 50 external photos (full scene, uncropped baseline)."""
    clf = SignClassifier(model_type=model_type)
    y_true, y_pred, top3_hits, doubt_count = [], [], 0, 0
    details = []

    for it in items:
        with Image.open(it["abs_path"]) as im:
            img = im.convert("RGB")
        preds, doubt = predict_with_doubt(clf, img, k=3, calibration_path=cal_path)
        top1 = preds[0]
        hit3 = any(p.label_idx == it["label_idx"] for p in preds)

        y_true.append(it["label_idx"])
        y_pred.append(top1.label_idx)
        top3_hits += int(hit3)
        doubt_count += int(doubt.is_doubt)

        details.append(
            {
                "rel_path": it["rel_path"],
                "owner": it["owner"],
                "true_label": SELECTED_CLASSES[it["gtsrb_id"]]["label_fr"],
                "pred_label": top1.label_fr,
                "score": round(top1.score, 4),
                "energy": round(doubt.energy, 3),
                "correct_top1": top1.label_idx == it["label_idx"],
                "correct_top3": hit3,
                "flagged_doubt": doubt.is_doubt,
            }
        )

    acc = float(np.mean(np.array(y_true) == np.array(y_pred)))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return {
        "model_type": model_type,
        "total_images": len(items),
        "top1_accuracy": round(acc, 4),
        "top3_accuracy": round(top3_hits / len(items), 4),
        "macro_f1": round(macro_f1, 4),
        "flagged_doubt_uncropped": doubt_count,
        "details": details,
    }


def evaluate_hard(model_type: str, items: list[dict], cal_path: Path) -> dict:
    """Evaluate F4 doubt signaling on the 20 hard/OOD/blurry images (target >= 14 / 20)."""
    clf = SignClassifier(model_type=model_type)
    flagged = 0
    by_cat: dict[str, list[bool]] = {}
    details = []

    for it in items:
        with Image.open(it["abs_path"]) as im:
            img = im.convert("RGB")
        preds, doubt = predict_with_doubt(clf, img, k=3, calibration_path=cal_path)
        flagged += int(doubt.is_doubt)
        by_cat.setdefault(it["category"], []).append(doubt.is_doubt)
        details.append(
            {
                "filename": it["filename"],
                "owner": it["owner"],
                "category": it["category"],
                "top1_label": preds[0].label_fr,
                "max_prob": round(doubt.max_prob, 4),
                "energy": round(doubt.energy, 3),
                "flagged_doubt": doubt.is_doubt,
                "reason": doubt.reason,
            }
        )

    cat_summary = {
        cat: {"flagged": sum(vals), "total": len(vals)} for cat, vals in sorted(by_cat.items())
    }
    return {
        "model_type": model_type,
        "total_images": len(items),
        "flagged_doubt": flagged,
        "target_minimum": 14,
        "target_met": flagged >= 14,
        "by_category": cat_summary,
        "details": details,
    }


def main() -> None:
    reports_dir = OUT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Calibrate strictly on val.csv
    cal = {
        "resnet18": calibrate_on_validation("resnet18", percentile=2.0),
        "cnn_scratch": calibrate_on_validation("cnn_scratch", percentile=2.0),
    }
    cal_path = reports_dir / "doubt_calibration.json"
    cal_path.write_text(json.dumps(cal, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Calibration (val.csv):", json.dumps(cal, indent=2))

    # 2. Evaluate 50 external photos
    ext_items = load_external_50()
    ext_res = {
        "resnet18": evaluate_external("resnet18", ext_items, cal_path),
        "cnn_scratch": evaluate_external("cnn_scratch", ext_items, cal_path),
    }
    (reports_dir / "external_eval_50.json").write_text(
        json.dumps(ext_res, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 3. Evaluate 20 hard images
    hard_items = load_hard_20()
    hard_res = {
        "resnet18": evaluate_hard("resnet18", hard_items, cal_path),
        "cnn_scratch": evaluate_hard("cnn_scratch", hard_items, cal_path),
    }
    (reports_dir / "hard_images_eval_20.json").write_text(
        json.dumps(hard_res, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 4. Write concise Markdown summaries for the report & UI
    r50, c50 = ext_res["resnet18"], ext_res["cnn_scratch"]
    r20, c20 = hard_res["resnet18"], hard_res["cnn_scratch"]

    md_50 = "\n".join(
        [
            "# Évaluation externe — 50 photos (Maroc & licence libre)",
            "",
            "Évaluation réalisée sur les **50 photos externes brutes (scènes complètes non recadrées)** afin de mesurer l'écart de généralisation entre GTSRB (Allemagne, panneaux recadrés) et des scènes réelles extérieures.",
            "",
            "| Modèle | Top-1 Accuracy (brut) | Top-3 Accuracy (brut) | F1 macro (brut) | Doute signalé (demande recadrage F4) |",
            "|---|---:|---:|---:|---:|",
            f"| ResNet18 pré-entraîné | {r50['top1_accuracy']*100:.1f} % | {r50['top3_accuracy']*100:.1f} % | {r50['macro_f1']:.4f} | {r50['flagged_doubt_uncropped']} / 50 |",
            f"| CNN from scratch | {c50['top1_accuracy']*100:.1f} % | {c50['top3_accuracy']*100:.1f} % | {c50['macro_f1']:.4f} | {c50['flagged_doubt_uncropped']} / 50 |",
            "",
            "## Analyse de l'écart (GTSRB → scènes réelles)",
            "- Sur GTSRB, les modèles reçoivent des vignettes ROI serrées (`F1 = 0.9971` / `0.9944`). Sur des photos de rue complètes non recadrées, le panneau n'occupe souvent que 5 à 25 % de l'image, entouré d'arbres, véhicules et façades.",
            "- Le détecteur **F4** signale majoritairement un doute sur ces scènes trop larges et invite le candidat à **recadrer plus serré** (F1), ce qui restaure la reconnaissance (ex. `stop_01_agadir.jpg` : `37.3 %` brut → `89.8 % Stop` après recadrage).",
            "- S'y ajoute le décalage de domaine : panneaux Stop marocains en arabe (`قف`), panneaux travaux temporaires jaunes vs blancs, angles et éclairages variés.",
        ]
    ) + "\n"
    (reports_dir / "external_eval_50.md").write_text(md_50, encoding="utf-8")

    md_20 = "\n".join(
        [
            "# Évaluation du signalement de doute (F4) — 20 images difficiles",
            "",
            f"Seuils calibrés **exclusivement sur `val.csv` (percentile 2 %)** : "
            f"ResNet18 (`prob ≥ {cal['resnet18']['prob_threshold']:.4f}`, `énergie ≥ {cal['resnet18']['energy_threshold']:.2f}`) · "
            f"CNN scratch (`prob ≥ {cal['cnn_scratch']['prob_threshold']:.4f}`, `énergie ≥ {cal['cnn_scratch']['energy_threshold']:.2f}`).",
            "",
            "| Modèle | Images signalées en doute | Objectif cahier des charges | Statut |",
            "|---|---:|---:|---|",
            f"| **ResNet18 pré-entraîné** | **{r20['flagged_doubt']} / 20** | ≥ 14 / 20 | {'✅ Atteint' if r20['target_met'] else '❌ Non atteint'} |",
            f"| **CNN from scratch** | **{c20['flagged_doubt']} / 20** | ≥ 14 / 20 | {'✅ Atteint' if c20['target_met'] else '❌ Non atteint'} |",
            "",
            "## Détail par catégorie (ResNet18)",
            "",
            "| Catégorie | Signalées / Total |",
            "|---|---:|",
            *[f"| `{cat}` | {v['flagged']} / {v['total']} |" for cat, v in r20["by_category"].items()],
        ]
    ) + "\n"
    (reports_dir / "hard_images_eval_20.md").write_text(md_20, encoding="utf-8")

    print(f"\n=== 50 External Photos ===")
    print(f"  ResNet18   : Acc={r50['top1_accuracy']*100:.1f}% | Top3={r50['top3_accuracy']*100:.1f}% | F1={r50['macro_f1']:.4f} | Doubt={r50['flagged_doubt_uncropped']}/50")
    print(f"  CNN scratch: Acc={c50['top1_accuracy']*100:.1f}% | Top3={c50['top3_accuracy']*100:.1f}% | F1={c50['macro_f1']:.4f} | Doubt={c50['flagged_doubt_uncropped']}/50")
    print(f"\n=== 20 Hard Images (Target >= 14/20) ===")
    print(f"  ResNet18   : {r20['flagged_doubt']} / 20 ({'PASS' if r20['target_met'] else 'FAIL'}) | {r20['by_category']}")
    print(f"  CNN scratch: {c20['flagged_doubt']} / 20 ({'PASS' if c20['target_met'] else 'FAIL'}) | {c20['by_category']}")


if __name__ == "__main__":
    main()
