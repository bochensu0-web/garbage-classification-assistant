"""Model construction helpers for garbage image classification."""

from __future__ import annotations

import logging

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

LOGGER = logging.getLogger(__name__)


def build_resnet18(num_classes: int, pretrained: bool = True) -> nn.Module:
    """Build ResNet18 and replace the classifier head."""

    weights = None
    if pretrained:
        try:
            weights = ResNet18_Weights.DEFAULT
        except Exception as exc:  # defensive for unusual torchvision installs
            LOGGER.warning("Could not load ResNet18 weight metadata: %s", exc)
            weights = None
    try:
        model = resnet18(weights=weights)
    except Exception as exc:
        if pretrained:
            LOGGER.warning("Could not load pretrained ResNet18 weights; using random init. Error: %s", exc)
            model = resnet18(weights=None)
        else:
            raise
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool, unfreeze_layer4: bool = False) -> None:
    """Freeze or unfreeze ResNet backbone parameters."""

    for name, parameter in model.named_parameters():
        if name.startswith("fc."):
            parameter.requires_grad = True
        elif trainable:
            parameter.requires_grad = True
        elif unfreeze_layer4 and name.startswith("layer4."):
            parameter.requires_grad = True
        else:
            parameter.requires_grad = False


def build_model(
    num_classes: int,
    pretrained: bool = True,
    freeze_backbone: bool = True,
    unfreeze_layer4: bool = False,
) -> nn.Module:
    """Build ResNet18 with requested trainability settings."""

    model = build_resnet18(num_classes=num_classes, pretrained=pretrained)
    set_backbone_trainable(model, trainable=not freeze_backbone, unfreeze_layer4=unfreeze_layer4)
    return model


def load_model_from_checkpoint(checkpoint: dict, device: torch.device) -> nn.Module:
    """Rebuild a model from a training checkpoint."""

    class_names = checkpoint["class_names"]
    model = build_resnet18(num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model

