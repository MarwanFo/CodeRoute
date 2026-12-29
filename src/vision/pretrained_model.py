"""Pretrained ResNet18 backbone in PyTorch for CodeRoute (Constraint C3 — target F1 macro >= 0.95).

Owner: Chaymae (Semaine 2)
Also exposes `get_gradcam_target_layer` for Semaine 3 Grad-CAM explainability (F3).
"""

from __future__ import annotations

import torch.nn as nn
from torchvision import models


def build_pretrained_resnet18(
    num_classes: int = 10,
    dropout: float = 0.3,
    pretrained: bool = True,
) -> nn.Module:
    """Build a ResNet18 model with ImageNet pretrained weights adapted to 10 traffic sign classes."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def get_gradcam_target_layer(model: nn.Module) -> nn.Module:
    """Return the final convolutional block used for Grad-CAM visualization (F3)."""
    return model.layer4[-1]


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
