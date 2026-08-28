"""Tests for public image prediction interface."""

from __future__ import annotations

import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import torch
from PIL import Image

from vision.model import build_model
from vision.predict import CheckpointError, ImageInputError, GarbagePredictor, predict_image
from vision.train import save_checkpoint
from vision.utils import CLASS_ORDER, DEFAULT_DISPLAY_NAMES


def create_test_image(path: Path | None = None) -> Image.Image:
    """Create a small RGB test image and optionally save it."""

    image = Image.new("RGB", (32, 32), (120, 80, 40))
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)
    return image


def create_checkpoint(path: Path) -> None:
    """Create a minimal valid checkpoint for prediction tests."""

    model = build_model(num_classes=4, pretrained=False, freeze_backbone=True)
    save_checkpoint(
        path=path,
        model=model,
        epoch=1,
        val_accuracy=0.0,
        class_names=CLASS_ORDER,
        display_names=DEFAULT_DISPLAY_NAMES,
        image_size=64,
        config={"test": True},
    )


class PredictTests(unittest.TestCase):
    """Prediction interface tests."""

    def test_path_input(self) -> None:
        """Prediction supports image paths."""

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "model.pt"
            image_path = root / "image.jpg"
            create_checkpoint(checkpoint)
            create_test_image(image_path)

            result = predict_image(image_path, checkpoint_path=checkpoint, top_k=2)

        self.assertIn(result["category"], CLASS_ORDER)
        self.assertEqual(len(result["top_k"]), 2)

    def test_bytes_input(self) -> None:
        """Prediction supports encoded image bytes."""

        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "model.pt"
            create_checkpoint(checkpoint)
            buffer = BytesIO()
            create_test_image().save(buffer, format="PNG")

            result = predict_image(buffer.getvalue(), checkpoint_path=checkpoint)

        self.assertIn("category_zh", result)
        self.assertIsInstance(json.dumps(result, ensure_ascii=False), str)

    def test_file_object_input(self) -> None:
        """Prediction supports file-like upload objects returning bytes."""

        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "model.pt"
            create_checkpoint(checkpoint)
            upload = BytesIO()
            create_test_image().save(upload, format="PNG")
            upload.seek(0)

            result = predict_image(upload, checkpoint_path=checkpoint)

        self.assertIn(result["category"], CLASS_ORDER)

    def test_pil_input(self) -> None:
        """Prediction supports PIL images."""

        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "model.pt"
            create_checkpoint(checkpoint)

            result = predict_image(create_test_image(), checkpoint_path=checkpoint)

        self.assertIn(result["category"], CLASS_ORDER)

    def test_bad_image_path_raises(self) -> None:
        """Missing image path raises a clear input error."""

        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "model.pt"
            create_checkpoint(checkpoint)

            with self.assertRaises(ImageInputError):
                predict_image(Path(tmp) / "missing.jpg", checkpoint_path=checkpoint)

    def test_bad_file_raises(self) -> None:
        """Non-image files raise a clear input error."""

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "model.pt"
            bad_file = root / "bad.txt"
            create_checkpoint(checkpoint)
            bad_file.write_text("not an image", encoding="utf-8")

            with self.assertRaises(ImageInputError):
                predict_image(bad_file, checkpoint_path=checkpoint)

    def test_return_fields_and_confidence_range(self) -> None:
        """Prediction output fields are JSON-safe and confidence is [0, 1]."""

        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "model.pt"
            create_checkpoint(checkpoint)

            result = predict_image(create_test_image(), checkpoint_path=checkpoint, top_k=4)

        self.assertEqual(set(["category", "category_zh", "confidence"]).issubset(result), True)
        self.assertGreaterEqual(result["confidence"], 0.0)
        self.assertLessEqual(result["confidence"], 1.0)
        self.assertEqual(len(result["top_k"]), 4)
        json.dumps(result, ensure_ascii=False)

    def test_invalid_checkpoint_raises(self) -> None:
        """Missing checkpoint raises a clear checkpoint error."""

        with self.assertRaises(CheckpointError):
            GarbagePredictor(Path("not_found.pt"))


if __name__ == "__main__":
    unittest.main()
