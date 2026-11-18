"""Cached, evidence-based readiness checks for the vision inference service."""

from __future__ import annotations

from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "vision" / "checkpoints" / "best_model.pt"
CLASS_ORDER = ["recyclable", "hazardous", "kitchen", "other"]
_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}


def _fingerprint(path: Path) -> tuple[str, int, int]:
    stat = path.stat()
    return (str(path.resolve()), stat.st_size, stat.st_mtime_ns)


def _failure(code: str, message: str, checkpoint: Path) -> dict[str, Any]:
    return {
        "ready": False,
        "mode": "error",
        "error": code,
        "message": message,
        "checkpoint": str(checkpoint),
    }


def _validate_checkpoint(checkpoint: dict[str, Any]) -> None:
    required = ("model_state_dict", "class_names", "image_size", "normalization")
    missing = [name for name in required if name not in checkpoint]
    if missing:
        raise ValueError(f"checkpoint missing required fields: {', '.join(missing)}")
    if checkpoint["class_names"] != CLASS_ORDER:
        raise ValueError(f"checkpoint class_names must be {CLASS_ORDER}")
    if not isinstance(checkpoint["model_state_dict"], dict) or not checkpoint["model_state_dict"]:
        raise ValueError("checkpoint model_state_dict is empty or invalid")
    if not isinstance(checkpoint["image_size"], int) or checkpoint["image_size"] <= 0:
        raise ValueError("checkpoint image_size must be a positive integer")
    normalization = checkpoint["normalization"]
    if not isinstance(normalization, dict) or not all(
        isinstance(normalization.get(key), list) and len(normalization[key]) == 3 for key in ("mean", "std")
    ):
        raise ValueError("checkpoint normalization must contain mean/std lists of length 3")


def _probe(checkpoint_path: Path) -> dict[str, Any]:
    if not checkpoint_path.is_file():
        return _failure("CHECKPOINT_NOT_FOUND", "视觉模型权重文件不存在。", checkpoint_path)

    try:
        import torch
        import torchvision  # noqa: F401 - import is itself a compatibility check
        from PIL import Image
    except ImportError as exc:
        return _failure("DEPENDENCY_MISSING", str(exc), checkpoint_path)

    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, dict):
            raise ValueError("checkpoint root must be a dictionary")
        _validate_checkpoint(checkpoint)
    except Exception as exc:
        return _failure("CHECKPOINT_INVALID", str(exc), checkpoint_path)

    try:
        from vision.predict import get_predictor

        predictor = get_predictor(checkpoint_path)
    except Exception as exc:
        return _failure("MODEL_LOAD_FAILED", str(exc), checkpoint_path)

    try:
        result = predictor.predict(Image.new("RGB", (8, 8), color=(128, 128, 128)))
        required = ("category", "category_zh", "confidence", "top_k", "model_version")
        missing = [name for name in required if name not in result]
        if missing:
            raise ValueError(f"predictor result missing fields: {', '.join(missing)}")
    except Exception as exc:
        return _failure("INFERENCE_FAILED", str(exc), checkpoint_path)

    return {
        "ready": True,
        "mode": "vision",
        "model_version": str(result["model_version"]),
        "device": str(predictor.device),
        "checkpoint": str(checkpoint_path),
    }


def get_vision_health(checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH) -> dict[str, Any]:
    """Return cached readiness evidence, invalidating it when the file changes."""

    checkpoint = Path(checkpoint_path)
    if not checkpoint.is_file():
        return _failure("CHECKPOINT_NOT_FOUND", "视觉模型权重文件不存在。", checkpoint)
    key = _fingerprint(checkpoint)
    cached = _CACHE.get(key)
    if cached is not None:
        return dict(cached)
    _CACHE.clear()
    result = _probe(checkpoint)
    _CACHE[key] = dict(result)
    return result


def clear_vision_health_cache() -> None:
    """Clear cached probe results for tests and controlled reloads."""

    _CACHE.clear()


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: print readiness evidence JSON and exit 0 only if ready."""

    import argparse
    import json

    parser = argparse.ArgumentParser(description="Verify vision checkpoint readiness.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
        help="Path to best_model.pt checkpoint.",
    )
    args = parser.parse_args(argv)
    report = get_vision_health(args.checkpoint)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report.get("ready") else 1


if __name__ == "__main__":
    raise SystemExit(main())
