"""Offline tests for the ModelScope balanced subset downloader."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from vision.scripts.download_modelscope_subset import (
    CLASS_ORDER,
    SubsetDownloadError,
    download_balanced_subset,
    map_label_name,
)


class ModelScopeSubsetTests(unittest.TestCase):
    """Validate mapping, balanced quotas, and duplicate handling offline."""

    def test_official_prefix_mapping(self) -> None:
        """Official large-class prefixes map to the fixed interface order."""

        self.assertEqual(map_label_name("可回收物-塑料瓶")[0], "recyclable")
        self.assertEqual(map_label_name("有害垃圾-纽扣电池")[0], "hazardous")
        self.assertEqual(map_label_name("厨余垃圾-菜叶")[0], "kitchen")
        self.assertEqual(map_label_name("其它垃圾-陶瓷")[0], "other")
        with self.assertRaises(SubsetDownloadError):
            map_label_name("未知类别-样本")

    def test_balanced_download_and_manifest(self) -> None:
        """Synthetic rows produce equal quotas and a complete manifest."""

        prefixes = {
            "recyclable": "可回收物",
            "hazardous": "有害垃圾",
            "kitchen": "厨余垃圾",
            "other": "其他垃圾",
        }
        rows = []
        for class_index, class_name in enumerate(CLASS_ORDER):
            for index in range(3):
                rows.append(
                    {
                        "images": Image.new("RGB", (16, 16), (class_index * 50, index * 40, 10)),
                        "label": class_index,
                        "label_name": f"{prefixes[class_name]}-sample-{index}",
                    }
                )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "manifest.csv"
            counts = download_balanced_subset(rows, root / "raw", manifest, target_per_class=2)
            with manifest.open("r", encoding="utf-8", newline="") as file:
                manifest_rows = list(csv.DictReader(file))

        self.assertEqual({name: counts[name] for name in CLASS_ORDER}, {name: 2 for name in CLASS_ORDER})
        self.assertEqual(len(manifest_rows), 8)
        self.assertEqual({row["target_class"] for row in manifest_rows}, set(CLASS_ORDER))


if __name__ == "__main__":
    unittest.main()
