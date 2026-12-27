"""PyTorch Dataset and transforms for CodeRoute GTSRB 10-class splits."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import pandas as pd
from PIL import Image

from src.config import PROJECT_ROOT

try:
    import torch
    from torch.utils.data import Dataset
    from torchvision import transforms
except ImportError:  # pragma: no cover - allows importing metadata helpers without torch installed
    torch = None
    Dataset = object
    transforms = None


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(image_size: int = 64, is_train: bool = True):
    """Build standard train/eval transforms for traffic sign classification."""
    if transforms is None:
        raise ImportError("torchvision is required to build image transforms.")

    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.03),
                transforms.RandomAffine(degrees=12, translate=(0.08, 0.08), scale=(0.9, 1.1)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class GTSRBManifestDataset(Dataset):
    """Loads images from a CodeRoute CSV split manifest (`train.csv`, `val.csv`, `test.csv`)."""

    def __init__(
        self,
        manifest_path: str | Path,
        root_dir: str | Path = PROJECT_ROOT,
        transform: Optional[Callable] = None,
        use_roi_crop: bool = True,
        roi_margin: float = 0.05,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.root_dir = Path(root_dir)
        self.df = pd.read_csv(self.manifest_path)
        self.transform = transform
        self.use_roi_crop = use_roi_crop
        self.roi_margin = roi_margin

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self.root_dir / row["rel_path"]
        with Image.open(img_path) as img:
            img = img.convert("RGB")
            if self.use_roi_crop and {"roi_x1", "roi_y1", "roi_x2", "roi_y2"}.issubset(self.df.columns):
                w, h = img.size
                x1, y1 = int(row["roi_x1"]), int(row["roi_y1"])
                x2, y2 = int(row["roi_x2"]), int(row["roi_y2"])
                dx = int((x2 - x1) * self.roi_margin)
                dy = int((y2 - y1) * self.roi_margin)
                crop_box = (
                    max(0, x1 - dx),
                    max(0, y1 - dy),
                    min(w, x2 + dx),
                    min(h, y2 + dy),
                )
                if crop_box[2] > crop_box[0] and crop_box[3] > crop_box[1]:
                    img = img.crop(crop_box)

        if self.transform is not None:
            img = self.transform(img)

        label = int(row["label_idx"])
        return img, label
