"""Tests for the dataset preparation script."""

from __future__ import annotations

import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from PIL import Image

from vision.scripts.prepare_dataset import (
    CLASS_ORDER,
    DatasetPreparationError,
    build_split_plan,
    load_class_mapping,
    prepare_dataset,
    scan_raw_dataset,
)


def write_image(path: Path, color: tuple[int, int, int] = (120, 80, 40)) -> None:
    """Create a tiny valid JPEG image."""

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color).save(path)


class PrepareDatasetTests(unittest.TestCase):
    """Minimal checks for config parsing and deterministic splitting."""

    def test_load_class_mapping(self) -> None:
        """Configuration parser reads source mapping and class order."""

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "class_mapping.json"
            path.write_text(
                json.dumps(
                    {
                        "class_order": CLASS_ORDER,
                        "source_mapping": {"raw_a": "recyclable", "raw_b": "hazardous"},
                        "display_names": {"recyclable": "可回收物"},
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            mapping = load_class_mapping(path)

        self.assertEqual(mapping.class_order, CLASS_ORDER)
        self.assertEqual(mapping.source_mapping["raw_a"], "recyclable")
        self.assertEqual(mapping.display_names["recyclable"], "可回收物")

    def test_unknown_directory_raises(self) -> None:
        """Unmapped raw directories fail instead of being guessed."""

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw"
            mapping_path = root / "class_mapping.json"
            report_dir = root / "reports"
            processed_dir = root / "processed"
            (raw_dir / "recyclable").mkdir(parents=True)
            (raw_dir / "unknown").mkdir(parents=True)
            mapping_path.write_text(
                json.dumps(
                    {
                        "class_order": CLASS_ORDER,
                        "source_mapping": {"recyclable": "recyclable"},
                    }
                ),
                encoding="utf-8",
            )
            args = Namespace(
                raw_dir=raw_dir,
                processed_dir=processed_dir,
                mapping=mapping_path,
                report_dir=report_dir,
                seed=42,
                val_ratio=0.2,
                force=False,
                dry_run=True,
            )

            with self.assertRaises(DatasetPreparationError):
                prepare_dataset(args)

    def test_seeded_split_is_reproducible(self) -> None:
        """Fixed random seed produces stable train/val assignments."""

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw"
            mapping_path = root / "class_mapping.json"
            mapping_path.write_text(
                json.dumps(
                    {
                        "class_order": CLASS_ORDER,
                        "source_mapping": {code: code for code in CLASS_ORDER},
                    }
                ),
                encoding="utf-8",
            )
            for code in CLASS_ORDER:
                for index in range(10):
                    write_image(raw_dir / code / f"{index}.jpg", color=(index * 20, 80, 40))

            mapping = load_class_mapping(mapping_path)
            scan = scan_raw_dataset(raw_dir, mapping)
            plan_a = build_split_plan(scan["records_by_class"], seed=42, val_ratio=0.2)
            plan_b = build_split_plan(scan["records_by_class"], seed=42, val_ratio=0.2)

            val_a = {
                code: [record.source_path.name for record in plan_a.val[code]]
                for code in CLASS_ORDER
            }
            val_b = {
                code: [record.source_path.name for record in plan_b.val[code]]
                for code in CLASS_ORDER
            }

        self.assertEqual(val_a, val_b)
        self.assertTrue(all(len(paths) == 2 for paths in val_a.values()))

    def test_exact_duplicates_stay_in_one_split(self) -> None:
        """Exact duplicate files are never assigned across train and validation."""

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw"
            mapping_path = root / "class_mapping.json"
            mapping_path.write_text(
                json.dumps(
                    {
                        "class_order": CLASS_ORDER,
                        "source_mapping": {code: code for code in CLASS_ORDER},
                    }
                ),
                encoding="utf-8",
            )
            for code in CLASS_ORDER:
                for index in range(5):
                    write_image(raw_dir / code / f"{index}.jpg", color=(index * 30, 80, 40))
            duplicate_source = raw_dir / "hazardous" / "0.jpg"
            (raw_dir / "hazardous" / "duplicate.jpg").write_bytes(duplicate_source.read_bytes())

            mapping = load_class_mapping(mapping_path)
            scan = scan_raw_dataset(raw_dir, mapping)
            plan = build_split_plan(scan["records_by_class"], seed=42, val_ratio=0.2)
            train_paths = {record.source_path.name for record in plan.train["hazardous"]}
            val_paths = {record.source_path.name for record in plan.val["hazardous"]}

        self.assertFalse({"0.jpg", "duplicate.jpg"} <= train_paths and {"0.jpg", "duplicate.jpg"} <= val_paths)
        self.assertTrue({"0.jpg", "duplicate.jpg"} <= train_paths or {"0.jpg", "duplicate.jpg"} <= val_paths)


if __name__ == "__main__":
    unittest.main()
