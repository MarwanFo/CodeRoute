"""F3 (Grad-CAM explainability) and F4 (calibrated doubt/OOD detection) for CodeRoute.

Owner: Chaymae (Semaine 3)
- Grad-CAM hooks the final convolutional block (`layer4[-1]` for ResNet18, `features[-1]` for TrafficSignCNN)
  and overlays a smooth heatmap on the analyzed sign crop (F3).
- Doubt detection combines Softmax confidence (`max_prob`) and Energy score (`logsumexp(logits)`),
  calibrated strictly on `data/splits/val.csv` — never on the test or hard-image sets (F4).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from src.config import PROJECT_ROOT
from src.vision.inference import SignClassifier, SignPrediction

DEFAULT_CALIBRATION_PATH = PROJECT_ROOT / "reports" / "doubt_calibration.json"


@dataclass(frozen=True)
class DoubtAssessment:
    """Result of F4 confidence/OOD doubt check."""

    is_doubt: bool
    max_prob: float
    energy: float  # logsumexp(logits) — higher means more in-distribution
    prob_threshold: float
    energy_threshold: float
    reason: str
    message_fr: str


def get_target_conv_layer(model: nn.Module, model_type: str) -> nn.Module:
    """Return the final convolutional layer/block for Grad-CAM."""
    if model_type == "resnet18":
        return model.layer4[-1]
    if model_type == "cnn_scratch":
        return model.features[-1]
    raise ValueError(f"Unsupported model_type for Grad-CAM: {model_type}")


def compute_gradcam(
    classifier: SignClassifier,
    image: Image.Image,
    target_class: Optional[int] = None,
) -> tuple[np.ndarray, int, float, float]:
    """Compute a normalized [0, 1] Grad-CAM heatmap for `image`.

    Returns:
        (heatmap_2d, predicted_class_idx, max_prob, energy_score)
    """
    model = classifier.model
    model.eval()
    target_layer = get_target_conv_layer(model, classifier.model_type)

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_module, _inp, output):
        activations.append(output.detach())

    def bwd_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)

    try:
        tensor = classifier.transform(image.convert("RGB")).unsqueeze(0).to(classifier.device)
        tensor.requires_grad_(True)

        model.zero_grad(set_to_none=True)
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0)
        energy = float(torch.logsumexp(logits, dim=1).item())

        pred_idx = int(probs.argmax().item())
        max_prob = float(probs[pred_idx].item())
        cls_idx = pred_idx if target_class is None else int(target_class)

        score = logits[0, cls_idx]
        score.backward()

        act = activations[0][0]   # (C, H, W)
        grad = gradients[0][0]    # (C, H, W)
        weights = grad.mean(dim=(1, 2), keepdim=True)  # Global average pooling
        cam = (weights * act).sum(dim=0)
        cam = F.relu(cam).cpu().numpy()

        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)
        return cam, pred_idx, max_prob, energy
    finally:
        h_fwd.remove()
        h_bwd.remove()


def overlay_gradcam(image: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Superimpose a jet/turbo Grad-CAM heatmap onto `image` (F3)."""
    base = image.convert("RGB")
    w, h = base.size

    hm_uint8 = np.uint8(np.clip(heatmap, 0.0, 1.0) * 255)
    hm_resized = np.asarray(
        Image.fromarray(hm_uint8).resize((w, h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0

    cmap = matplotlib.colormaps["turbo"]
    colored = (cmap(hm_resized)[..., :3] * 255.0).astype(np.float32)
    base_arr = np.asarray(base, dtype=np.float32)

    blended = np.clip((1.0 - alpha) * base_arr + alpha * colored, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def load_doubt_thresholds(
    model_type: str,
    calibration_path: str | Path = DEFAULT_CALIBRATION_PATH,
) -> tuple[float, float]:
    """Load validation-calibrated (prob_threshold, energy_threshold) for `model_type`."""
    path = Path(calibration_path)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if model_type in data:
            entry = data[model_type]
            return float(entry["prob_threshold"]), float(entry["energy_threshold"])
    # Safe conservative defaults if calibration file hasn't been generated yet
    return (0.88, 3.0)


@torch.no_grad()
def predict_with_doubt(
    classifier: SignClassifier,
    image: Image.Image,
    k: int = 3,
    calibration_path: str | Path = DEFAULT_CALIBRATION_PATH,
) -> tuple[list[SignPrediction], DoubtAssessment]:
    """Run F2 Top-k classification and F4 calibrated doubt check in one pass."""
    tensor = classifier.transform(image.convert("RGB")).unsqueeze(0).to(classifier.device)
    logits = classifier.model(tensor)
    probs = F.softmax(logits, dim=1).squeeze(0)
    energy = float(torch.logsumexp(logits, dim=1).item())

    preds = classifier.predict_topk(image, k=k)
    max_prob = preds[0].score

    prob_thr, energy_thr = load_doubt_thresholds(classifier.model_type, calibration_path=calibration_path)
    low_prob = max_prob < prob_thr
    low_energy = energy < energy_thr
    is_doubt = low_prob or low_energy

    if is_doubt:
        reasons = []
        if low_prob:
            reasons.append(f"confiance {max_prob * 100:.1f} % < seuil {prob_thr * 100:.1f} %")
        if low_energy:
            reasons.append(f"score d'énergie {energy:.2f} < seuil {energy_thr:.2f}")
        reason = " ; ".join(reasons)
        msg = (
            "Doute détecté : le modèle n'est pas suffisamment certain de cette image. "
            "Veuillez effectuer un cadrage plus serré sur le panneau ou vérifier qu'il "
            "fait partie des 10 panneaux pris en charge."
        )
    else:
        reason = "Confiance et énergie conformes à la distribution de validation."
        msg = "Prédiction fiable."

    return preds, DoubtAssessment(
        is_doubt=is_doubt,
        max_prob=max_prob,
        energy=energy,
        prob_threshold=prob_thr,
        energy_threshold=energy_thr,
        reason=reason,
        message_fr=msg,
    )
