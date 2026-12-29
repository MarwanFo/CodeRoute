"""F1 (image validation & cropping) and F2 (Top-3 traffic sign classification) for CodeRoute.

Owner: Marwan (Semaine 3)
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError

from src.config import IDX_TO_GTSRB_ID, PROJECT_ROOT, SELECTED_CLASSES
from src.vision.cnn_scratch import TrafficSignCNN
from src.vision.dataset import build_transforms
from src.vision.pretrained_model import build_pretrained_resnet18

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 Mo (F1)
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG"}

DEFAULT_CHECKPOINTS = {
    "resnet18": PROJECT_ROOT / "models" / "pretrained_resnet18_best.pt",
    "cnn_scratch": PROJECT_ROOT / "models" / "cnn_scratch_best.pt",
}


class ImageValidationError(ValueError):
    """Raised when an uploaded image violates F1 constraints (format, size, or integrity)."""


@dataclass(frozen=True)
class SignPrediction:
    """Single ranked traffic sign prediction (F2)."""

    rank: int
    label_idx: int
    gtsrb_id: int
    slug: str
    label_fr: str
    score: float  # probability in [0, 1]


def validate_and_load_image(file_bytes: bytes, filename: str) -> Image.Image:
    """Validate F1 rules (JPG/PNG, <= 10 Mo, readable image) and return an RGB PIL Image."""
    if not filename:
        raise ImageValidationError("Nom de fichier manquant. Veuillez charger une image JPG ou PNG.")

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            f"Format non supporté ({ext or 'inconnu'}). Seuls les fichiers JPG et PNG sont acceptés (F1)."
        )

    size_bytes = len(file_bytes)
    if size_bytes == 0:
        raise ImageValidationError("Le fichier est vide. Veuillez charger une image JPG ou PNG valide.")
    if size_bytes > MAX_IMAGE_BYTES:
        size_mb = size_bytes / (1024 * 1024)
        raise ImageValidationError(
            f"Fichier trop volumineux ({size_mb:.2f} Mo). La taille maximale autorisée est de 10 Mo (F1)."
        )

    try:
        img = Image.open(io.BytesIO(file_bytes))
        fmt = (img.format or "").upper()
        img.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageValidationError(
            "Impossible de lire cette image (fichier corrompu ou invalide). Veuillez choisir un JPG ou PNG valide."
        ) from exc

    if fmt not in ALLOWED_PIL_FORMATS:
        raise ImageValidationError(
            f"Contenu d'image non supporté ({fmt or 'inconnu'}). Seuls les formats JPG et PNG sont acceptés (F1)."
        )

    return img.convert("RGB")


def crop_image(image: Image.Image, box: Tuple[int, int, int, int]) -> Image.Image:
    """Crop an image safely using (x1, y1, x2, y2) pixel coordinates (F1)."""
    w, h = image.size
    x1, y1, x2, y2 = box
    x1 = max(0, min(int(x1), w - 1))
    y1 = max(0, min(int(y1), h - 1))
    x2 = max(x1 + 1, min(int(x2), w))
    y2 = max(y1 + 1, min(int(y2), h))
    return image.crop((x1, y1, x2, y2))


class SignClassifier:
    """Unified inference wrapper supporting both ResNet18 (pretrained) and TrafficSignCNN (from scratch)."""

    def __init__(
        self,
        model_type: str = "resnet18",
        checkpoint_path: str | Path | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        if model_type not in ("resnet18", "cnn_scratch"):
            raise ValueError(f"Unsupported model_type: {model_type}. Use 'resnet18' or 'cnn_scratch'.")

        self.model_type = model_type
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else DEFAULT_CHECKPOINTS[model_type]

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Poids introuvables pour '{model_type}' : {self.checkpoint_path}. "
                "Vérifiez que le fichier .pt est présent dans le dossier models/."
            )

        ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

        if model_type == "resnet18":
            self.image_size = int(ckpt.get("image_size", 128)) if isinstance(ckpt, dict) else 128
            self.model = build_pretrained_resnet18(num_classes=10, dropout=0.3, pretrained=False)
        else:
            self.image_size = int(ckpt.get("image_size", 64)) if isinstance(ckpt, dict) else 64
            self.model = TrafficSignCNN(num_classes=10, dropout=0.4)

        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        self.transform = build_transforms(image_size=self.image_size, is_train=False)

    @torch.no_grad()
    def predict_topk(self, image: Image.Image, k: int = 3) -> List[SignPrediction]:
        """Return the top-k predicted traffic signs sorted by descending probability (F2)."""
        k = max(1, min(int(k), 10))
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0)
        top_scores, top_indices = torch.topk(probs, k=k)

        predictions: List[SignPrediction] = []
        for rank, (score_t, idx_t) in enumerate(zip(top_scores.tolist(), top_indices.tolist()), start=1):
            gtsrb_id = IDX_TO_GTSRB_ID[idx_t]
            meta = SELECTED_CLASSES[gtsrb_id]
            predictions.append(
                SignPrediction(
                    rank=rank,
                    label_idx=idx_t,
                    gtsrb_id=gtsrb_id,
                    slug=meta["slug"],
                    label_fr=meta["label_fr"],
                    score=float(score_t),
                )
            )
        return predictions
