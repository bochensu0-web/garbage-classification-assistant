"""Stable prediction interface for frontend integration."""

from __future__ import annotations

import argparse
import json
import threading
from io import BytesIO
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from PIL.Image import DecompressionBombError
from torchvision import transforms

from vision.model import load_model_from_checkpoint
from vision.utils import resolve_device

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "vision" / "checkpoints" / "best_model.pt"
LOW_CONFIDENCE_THRESHOLD = 0.60
MEDIUM_CONFIDENCE_THRESHOLD = 0.80

# 限制可解码图片的像素规模，防止解压炸弹（decompression bomb）。
Image.MAX_IMAGE_PIXELS = 40_000_000


def confidence_level(confidence: float) -> str:
    """Return a canonical low/medium/high level shared by frontend and LLM."""
    if confidence < LOW_CONFIDENCE_THRESHOLD:
        return "low"
    if confidence < MEDIUM_CONFIDENCE_THRESHOLD:
        return "medium"
    return "high"


class PredictionError(RuntimeError):
    """Base error for prediction failures."""


class CheckpointError(PredictionError):
    """Raised when a checkpoint is missing or invalid."""


class ImageInputError(PredictionError):
    """Raised when an input image cannot be read."""


_MODEL_CACHE: dict[str, "GarbagePredictor"] = {}
_MODEL_CACHE_LOCK = threading.Lock()


def _checkpoint_cache_key(path: Path) -> str:
    """Return a cache key that changes when the checkpoint file changes."""

    resolved = path.resolve()
    try:
        stat = resolved.stat()
        return f"{resolved}::{stat.st_size}::{stat.st_mtime_ns}"
    except OSError:
        return str(resolved)


class GarbagePredictor:
    """Loaded model and preprocessing pipeline for repeated predictions."""

    def __init__(self, checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH) -> None:
        """Load model, metadata, and preprocessing from checkpoint."""

        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise CheckpointError(f"Checkpoint not found: {self.checkpoint_path}")

        self.device = resolve_device("cpu")
        self.checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        self.class_names = self._read_class_names(self.checkpoint)
        self.display_names = self._read_display_names(self.checkpoint)
        self.image_size = self._read_image_size(self.checkpoint)
        self.normalization = self._read_normalization(self.checkpoint)
        self.model_version = f"{self.checkpoint.get('model_name', 'resnet18')}-v1"
        self.model = load_model_from_checkpoint(self.checkpoint, self.device)
        self.model.eval()
        self.transform = self._build_transform()

    @staticmethod
    def _read_class_names(checkpoint: dict[str, Any]) -> list[str]:
        """Validate class names stored in checkpoint."""

        class_names = checkpoint.get("class_names")
        if not isinstance(class_names, list) or len(class_names) != 4:
            raise CheckpointError("Checkpoint must contain exactly four class_names.")
        if not all(isinstance(item, str) and item for item in class_names):
            raise CheckpointError("Checkpoint class_names must be non-empty strings.")
        return class_names

    @staticmethod
    def _read_display_names(checkpoint: dict[str, Any]) -> dict[str, str]:
        """Read display names from checkpoint."""

        display_names = checkpoint.get("display_names")
        if not isinstance(display_names, dict):
            raise CheckpointError("Checkpoint must contain display_names.")
        missing = [name for name in checkpoint["class_names"] if name not in display_names]
        if missing:
            raise CheckpointError(f"Checkpoint display_names missing classes: {missing}")
        return {str(key): str(value) for key, value in display_names.items()}

    @staticmethod
    def _read_image_size(checkpoint: dict[str, Any]) -> int:
        """Read image size from checkpoint."""

        image_size = checkpoint.get("image_size")
        if not isinstance(image_size, int) or image_size <= 0:
            raise CheckpointError("Checkpoint must contain a positive integer image_size.")
        return image_size

    @staticmethod
    def _read_normalization(checkpoint: dict[str, Any]) -> dict[str, list[float]]:
        """Read normalization values from checkpoint."""

        normalization = checkpoint.get("normalization")
        if not isinstance(normalization, dict):
            raise CheckpointError("Checkpoint must contain normalization metadata.")
        mean = normalization.get("mean")
        std = normalization.get("std")
        if not isinstance(mean, list) or not isinstance(std, list) or len(mean) != 3 or len(std) != 3:
            raise CheckpointError("Checkpoint normalization must contain mean/std lists of length 3.")
        return {"mean": [float(value) for value in mean], "std": [float(value) for value in std]}

    def _build_transform(self) -> transforms.Compose:
        """Build validation preprocessing from checkpoint metadata."""

        return transforms.Compose(
            [
                transforms.Resize(self.image_size + 32),
                transforms.CenterCrop(self.image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=self.normalization["mean"], std=self.normalization["std"]),
            ]
        )

    def _load_image(self, image: str | Path | bytes | bytearray | Image.Image | Any) -> Image.Image:
        """Load image input as RGB PIL image."""

        if isinstance(image, (str, Path)):
            path = Path(image)
            if not path.exists():
                raise ImageInputError(f"Image file not found: {path}")
            if not path.is_file():
                raise ImageInputError(f"Image path is not a file: {path}")
            try:
                with Image.open(path) as pil_image:
                    return ImageOps.exif_transpose(pil_image).convert("RGB")
            except (OSError, UnidentifiedImageError, DecompressionBombError) as exc:
                raise ImageInputError(f"File is not a readable image: {path}") from exc

        if isinstance(image, (bytes, bytearray)):
            if not image:
                raise ImageInputError("Image bytes are empty.")
            try:
                with Image.open(BytesIO(image)) as pil_image:
                    return ImageOps.exif_transpose(pil_image).convert("RGB")
            except (OSError, UnidentifiedImageError, DecompressionBombError) as exc:
                raise ImageInputError("Bytes input is not a readable image.") from exc

        if isinstance(image, Image.Image):
            return ImageOps.exif_transpose(image).convert("RGB")

        if hasattr(image, "read") and callable(image.read):
            try:
                content = image.read()
            except OSError as exc:
                raise ImageInputError("Could not read the uploaded image file.") from exc
            if not isinstance(content, (bytes, bytearray)) or not content:
                raise ImageInputError("Uploaded image file is empty or does not provide bytes.")
            return self._load_image(content)

        raise ImageInputError(f"Unsupported image input type: {type(image).__name__}")

    def predict(self, image: str | Path | bytes | bytearray | Image.Image | Any, top_k: int = 4, enable_tta: bool = True) -> dict[str, Any]:
        """Predict garbage class for an image."""

        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        pil_image = self._load_image(image)
        tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits = self.model(tensor)
            if enable_tta:
                logits = (logits + self.model(torch.flip(tensor, dims=[3]))) / 2.0
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu()

        top_k = min(top_k, len(self.class_names))
        confidences, indices = torch.topk(probs, k=top_k)
        top_items = []
        for confidence, index in zip(confidences.tolist(), indices.tolist()):
            category = self.class_names[int(index)]
            top_items.append(
                {
                    "category": category,
                    "category_zh": self.display_names[category],
                    "confidence": round(float(confidence), 4),
                }
            )

        best = top_items[0]
        result: dict[str, Any] = {
            "category": best["category"],
            "category_zh": best["category_zh"],
            "confidence": best["confidence"],
            "confidence_level": confidence_level(best["confidence"]),
            "top_k": top_items,
            "model_version": self.model_version,
        }
        if best["confidence"] < LOW_CONFIDENCE_THRESHOLD:
            result["warning"] = "识别结果置信度较低，建议重新拍摄或人工确认"
        return result


def get_predictor(checkpoint_path: Path | str | None = None) -> GarbagePredictor:
    """Return a cached predictor for the checkpoint."""

    path = Path(checkpoint_path) if checkpoint_path is not None else DEFAULT_CHECKPOINT_PATH
    key = _checkpoint_cache_key(path)
    with _MODEL_CACHE_LOCK:
        predictor = _MODEL_CACHE.get(key)
        if predictor is None:
            predictor = GarbagePredictor(path)
            _MODEL_CACHE[key] = predictor
        return predictor


def predict_image(
    image: str | Path | bytes | bytearray | Image.Image | Any,
    checkpoint_path: Path | str | None = None,
    top_k: int = 4,
    enable_tta: bool = True,
) -> dict[str, Any]:
    """Public prediction function for frontend use."""

    predictor = get_predictor(checkpoint_path)
    return predictor.predict(image, top_k=top_k, enable_tta=enable_tta)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path, help="Path to an image file.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--top-k", type=int, default=4)
    return parser.parse_args()


def main() -> int:
    """CLI entry point."""

    args = parse_args()
    result = predict_image(args.image, checkpoint_path=args.checkpoint, top_k=args.top_k)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
