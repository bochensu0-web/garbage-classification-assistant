"""Regression tests for the final dataset audit."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from vision.scripts.audit_dataset import audit_dataset
from vision.utils import CLASS_ORDER


class AuditDatasetTests(unittest.TestCase):
    """Verify the audit completes and reports training suitability."""

    def test_non_empty_clean_dataset_is_suitable_for_training(self) -> None:
        """A valid three-way split must not fail while computing the minimum count."""

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "processed"
            report_dir = root / "reports"
            for split_index, split in enumerate(("train", "val", "test")):
                for class_index, class_name in enumerate(CLASS_ORDER):
                    image_path = data_dir / split / class_name / "sample.jpg"
                    image_path.parent.mkdir(parents=True, exist_ok=True)
                    color = (30 + split_index * 60, 40 + class_index * 40, 80)
                    Image.new("RGB", (16, 16), color).save(image_path)

            report = audit_dataset(data_dir, report_dir, seed=42, sample_count=1)

            class_report_exists = (report_dir / "class_distribution.json").exists()
            duplicate_report_exists = (report_dir / "duplicate_images.json").exists()

        self.assertTrue(report["dataset_suitable_for_training"])
        self.assertFalse(report["has_empty_class"])
        self.assertEqual(report["cross_split_duplicate_group_count"], 0)
        self.assertEqual(report["split_totals"], {"train": 4, "val": 4, "test": 4})
        self.assertTrue(class_report_exists)
        self.assertTrue(duplicate_report_exists)


if __name__ == "__main__":
    unittest.main()
