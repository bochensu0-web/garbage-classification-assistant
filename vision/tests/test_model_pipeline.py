"""Tests for model construction and checkpoint metadata."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from vision.dataset import GarbageImageDataset, limit_dataset
from vision.model import build_model, load_model_from_checkpoint
from vision.train import save_checkpoint
from vision.utils import CLASS_ORDER, NORMALIZATION, load_class_info


class ModelPipelineTests(unittest.TestCase):
    """Minimal tests for class order, model output, and checkpoints."""

    def test_class_order_from_mapping(self) -> None:
        """Class order is loaded from mapping config."""

        class_names, display_names = load_class_info(Path("vision/configs/class_mapping.json"))

        self.assertEqual(class_names, CLASS_ORDER)
        self.assertEqual(display_names["recyclable"], "可回收物")

    def test_model_output_shape(self) -> None:
        """ResNet18 classifier head outputs four logits."""

        model = build_model(num_classes=4, pretrained=False, freeze_backbone=True)
        model.eval()
        with torch.inference_mode():
            output = model(torch.zeros(1, 3, 224, 224))

        self.assertEqual(tuple(output.shape), (1, 4))
        self.assertTrue(all(not parameter.requires_grad for name, parameter in model.named_parameters() if not name.startswith("fc.")))
        self.assertTrue(all(parameter.requires_grad for name, parameter in model.named_parameters() if name.startswith("fc.")))

    def test_checkpoint_roundtrip(self) -> None:
        """Checkpoint contains metadata and can rebuild a model."""

        model = build_model(num_classes=4, pretrained=False, freeze_backbone=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pt"
            save_checkpoint(
                path=path,
                model=model,
                epoch=1,
                val_accuracy=0.25,
                class_names=CLASS_ORDER,
                display_names={"recyclable": "可回收物"},
                image_size=224,
                config={"epochs": 1},
            )
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            loaded = load_model_from_checkpoint(checkpoint, torch.device("cpu"))

        self.assertEqual(checkpoint["class_names"], CLASS_ORDER)
        self.assertEqual(checkpoint["normalization"], NORMALIZATION)
        self.assertEqual(checkpoint["model_name"], "resnet18")
        self.assertEqual(loaded.fc.out_features, 4)

    def test_limited_dataset_is_class_balanced(self) -> None:
        """Smoke-test subsets include samples from every class when possible."""

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for class_name in CLASS_ORDER:
                for index in range(4):
                    class_dir = root / class_name
                    class_dir.mkdir(parents=True, exist_ok=True)
                    image_path = class_dir / f"{index}.jpg"
                    from PIL import Image

                    Image.new("RGB", (8, 8), (index * 20, 100, 120)).save(image_path)

            dataset = GarbageImageDataset(root, CLASS_ORDER)
            limited = limit_dataset(dataset, 8)
            labels = [int(limited[index][1]) for index in range(len(limited))]

        self.assertEqual(len(limited), 8)
        self.assertEqual({labels.count(index) for index in range(4)}, {2})


if __name__ == "__main__":
    unittest.main()
