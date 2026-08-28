"""Shared utilities for vision training, evaluation, and inference."""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

CLASS_ORDER = ["recyclable", "hazardous", "kitchen", "other"]
DEFAULT_DISPLAY_NAMES = {
    "recyclable": "可回收物",
    "hazardous": "有害垃圾",
    "kitchen": "厨余垃圾",
    "other": "其他垃圾",
}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
NORMALIZATION = {"mean": IMAGENET_MEAN, "std": IMAGENET_STD}


class VisionConfigError(RuntimeError):
    """Raised when vision configuration is invalid."""


def setup_logging() -> None:
    """Configure concise console logging."""

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")


def load_json(path: Path) -> dict[str, Any]:
    """Load a UTF-8 JSON file."""

    if not path.exists():
        raise VisionConfigError(f"JSON file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(data: dict[str, Any], path: Path) -> None:
    """Save a UTF-8 JSON file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_class_info(mapping_path: Path) -> tuple[list[str], dict[str, str]]:
    """Load fixed class order and display names from class mapping config."""

    data = load_json(mapping_path)
    class_names = data.get("class_order", CLASS_ORDER)
    if class_names != CLASS_ORDER:
        raise VisionConfigError(f"class_order must be exactly {CLASS_ORDER}, got {class_names}")
    display_names = DEFAULT_DISPLAY_NAMES | data.get("display_names", {})
    return class_names, display_names


def set_random_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve a training device without failing when CUDA is unavailable."""

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        logging.warning("CUDA was requested but is unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def load_train_config(path: Path) -> dict[str, Any]:
    """Load training config with conservative CPU-friendly defaults."""

    config = {
        "random_seed": 42,
        "image_size": 224,
        "batch_size": 8,
        "epochs": 10,
        "learning_rate": 0.0003,
        "fine_tune_learning_rate": 0.0001,
        "weight_decay": 0.0001,
        "num_workers": 0,
        "pretrained": True,
        "freeze_backbone": True,
        "unfreeze_layer4": False,
        "freeze_backbone_epochs": 2,
        "early_stopping_patience": 0,
        "scheduler": "step",
        "scheduler_step_size": 5,
        "scheduler_gamma": 0.5,
        "label_smoothing": 0.0,
        "use_class_weights": True,
    }
    if path.exists():
        config.update(load_json(path))
    if "seed" in config:
        config["random_seed"] = config["seed"]
    return config


def relative_path(path: Path) -> str:
    """Return path relative to cwd when possible."""

    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)
